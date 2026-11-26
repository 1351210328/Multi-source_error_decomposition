"""Controlled, untrained, development-only comparison on balanced multi-load support panels."""
import argparse,copy,hashlib,importlib.util,json,random,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/'experiments/v001'),str(ROOT/'experiments/v002_support_study'),str(ROOT/'production/v017_formalio'),str(ROOT/'production')]
from cohort import stratified
from fast_scene import load_scene
from virtual_metrics import score
from support_design import SupportPanel
from model import SceneModel

def importfile(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def original(net):
    current=sys.modules['physical_model']
    try:
        sys.modules['physical_model']=importfile('v009_physical',HERE.parent/'v009'/'physical_model.py')
        old=importfile('v009_original',HERE.parent/'v009'/'model.py').SceneModel()
    finally:sys.modules['physical_model']=current
    old.load_state_dict({k:v for k,v in net.state_dict().items() if k in old.state_dict()})
    return old.eval()

def cell(task,net,old):
    inp=task['inputs']; vals={};res={}
    for name,m in [('v009',old),('v011',net)]:
        with torch.no_grad():
            p=m(inp,return_diagnostics=True);s=score(task,p,include_completion=False)
        vals[name]=dict(payload_mm=s['sources']['payload']['error_position_rmse_mm'],payload_deg=s['sources']['payload']['error_rotvec_rmse_deg'],
                        source_mm={k:v['error_position_rmse_mm'] for k,v in s['sources'].items()},
                        total_mm=float(np.sqrt(np.mean(np.sum((p['total'][:,:3].numpy()-np.array([q['total_position_mean_mm'] for q in task['targets']['query']]))**2,1)))))
        loads=inp['load_groups'];errs=[]
        for g,c in p['completion']['load_groups'].items():
            if loads[g]['mass_kg']['observed_mask']:
                assert abs(float(c['mass_kg']['estimate'])-float(loads[g]['mass_kg']['value']))<1e-4
            else:
                gt=task['targets']['completion']['load_groups'][g]['mass_kg']['value']
                errs.append(abs(float(c['mass_kg']['estimate'])-gt)/inp['scene']['robot_nominal']['rated_payload_kg'])
        vals[name]['hidden_mass_mae_rated_fraction']=float(np.mean(errs)) if errs else None
        res[name]=p
    diag=res['v011']['diagnostics']
    vals.update(active=diag['paired_load_active'],paired_poses=diag['paired_pose_count'],nullity=diag.get('paired_mass_nullity'),rank=diag.get('paired_profiled_mass_rank'),max_output_difference=float((res['v011']['parts']-res['v009']['parts']).abs().max()))
    return vals,res['v011']
def invariance(task,net,p):
    a=copy.deepcopy(task['inputs']);a['support']=list(reversed(a['support']));a['load_groups']=dict(reversed(list(a['load_groups'].items())))
    b=copy.deepcopy(task['inputs']);extra=copy.deepcopy(b['query'][-1]); extra['load_group']='held_out_only_new_token';b['load_groups'][extra['load_group']]={'mass_kg':{'value':None,'observed_mask':0},'com_flange_mm':{'value':None,'observed_mask':0}};b['query'].append(extra)
    with torch.no_grad():
        perm=(net(a)['parts']-p['parts']).abs().max().item();addition=(net(b)['parts'][:-1]-p['parts']).abs().max().item()
    assert perm<.0001 and addition<.0001, (perm,addition)
    o=net(task['inputs']); loss=(o['parts'][:,2,:3]-o['parts'].new_tensor([r['contributions']['payload']['position_mean_mm'] for r in task['targets']['query']])).square().mean();loss.backward()
    grads={k:float(v.grad) for k,v in net.paired_load.named_parameters()}
    assert all(np.isfinite(list(grads.values())))
    net.zero_grad(set_to_none=True)
    return dict(support_reordering_max_abs=perm,query_addition_max_abs=addition,payload_loss_gradient=grads)
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--scenes',type=int,default=6);cli.add_argument('--output',type=Path,required=True);cli.add_argument('--cohort',type=Path,default=ROOT/'manifests/strict_stage1.json');cli.add_argument('--seed',type=int,default=41);args=cli.parse_args()
    torch.set_num_threads(2);torch.manual_seed(8831)
    net=SceneModel().eval();old=original(net)
    cm=json.loads(args.cohort.read_text());ids=stratified(cm['entries'],'development',args.scenes,20261118)
    assert cm['collision_audited'] and all(cm['entries'][k]['split']=='development' for k in ids)
    rows=[];check=None
    for sid in ids:
        scene=load_scene(sid,frame='scene',root=Path(cm['physical_root'])); panel=SupportPanel(scene,args.seed,16)
        for pairing,mode in [(1,'hidden'),(2,'hidden'),(2,'known_mass'),(2,'known_joints'),(2,'both'),(2,'all_masses')]:
            task,audit=panel.make(64,pairing,'hidden' if mode=='all_masses' else mode)
            if mode=='all_masses':
                for t in task['inputs']['load_groups']:
                    v=task['targets']['completion']['load_groups'][t]['mass_kg']['value'];task['inputs']['load_groups'][t]['mass_kg']={'observed_mask':1,'value':v}
            metrics,o=cell(task,net,old)
            if pairing==1 or mode=='all_masses':assert metrics['max_output_difference']==0,metrics
            if check is None and pairing==2 and mode=='hidden':check=invariance(task,net,o)
            rows.append(dict(scene=sid,robot=cm['entries'][sid]['model'],poses=64//pairing,mode=mode,**metrics))
    summary={}
    for k in sorted({(i['poses'],i['mode']) for i in rows}):
        sample=[i for i in rows if (i['poses'],i['mode'])==k];summary[str(k)]={name:{s:float(np.mean([z[name][s] for z in sample])) for s in ('payload_mm','payload_deg','total_mm')} for name in ('v009','v011')}
    out=dict(scope='No training or optimizer steps; same random initialization for shared parameters. Strict virtual DEVELOPMENT scene tasks only. Scene-level means, not final performance.',split='development',cohort_sha256=hashlib.sha256(args.cohort.read_bytes()).hexdigest(),torch=torch.__version__,python=sys.executable,checks=check,summary=summary,rows=rows)
    if args.output.exists():raise FileExistsError(args.output)
    args.output.write_text(json.dumps(out,indent=1)+'\n');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
