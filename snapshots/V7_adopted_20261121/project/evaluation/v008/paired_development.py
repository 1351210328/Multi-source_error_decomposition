"""Preregistered matched-support scene-frame comparison using only strict development installations."""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/v002_support_study')]
from support_design import SupportPanel
from audit.training_partitions import verify_completed
SOURCES=('installation','joint','payload','unknown')
MODES=((1,'hidden'),(2,'hidden'),(2,'known_mass'),(2,'known_joints'),(2,'both'),(2,'all_masses'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def audit_status(inputs,label,output):
    rr=[];groups=inputs['load_groups']
    for t,fields in groups.items():
        entry=output['completion']['load_groups'][t]['mass_kg'];truth=label['load_groups'][t]['mass_kg']['value'];status=entry['status']
        if isinstance(status,list):status=status[0]
        if fields['mass_kg']['observed_mask']:
            if status!='observed' or abs(float(entry['estimate'])-fields['mass_kg']['value'])>1e-4:raise ValueError('Mass anchor changed')
        elif status=='unresolved' and entry['completed_value'] is not None:raise ValueError('Unresolved mass presented as measured')
        rr.append({'group':t,'status':status,'known':bool(fields['mass_kg']['observed_mask']),'ground_truth_kg':truth,'working_estimate_kg':float(entry['estimate']),'reference_kg':inputs['scene']['robot_nominal']['rated_payload_kg']})
    return rr
def perturbations(inputs,model,base):
    a=copy.deepcopy(inputs);a['query']=[a['query'][0]]
    b=copy.deepcopy(a)
    # Realistic separate pose, separate group, and provided mass and COM. It shares NO token with the tracked query.
    ex=copy.deepcopy(inputs['query'][-1]);ex['load_group']='independent_eval_group'
    b['load_groups'][ex['load_group']]={'mass_kg':{'value':1.123,'observed_mask':1},'com_flange_mm':{'value':[7.,-9.,30.],'observed_mask':1}}
    b['query'].append(ex)
    c=copy.deepcopy(inputs);c['support']=list(reversed(c['support']));c['load_groups']=dict(reversed(list(c['load_groups'].items())))
    ga=next(x['load_group'] for x in inputs['support'] if not inputs['load_groups'][x['load_group']]['mass_kg']['observed_mask'])
    shared=copy.deepcopy(a);shared['query'][0]['load_group']=ga
    prev=model(shared)
    shared['load_groups'][ga]['mass_kg']={'value':1.123,'observed_mask':1}
    post=model(shared)
    assert post['completion']['load_groups'][ga]['mass_kg']['status']=='observed'
    e1=(model(a)['parts'][0]-model(b)['parts'][0]).abs().max().item();e2=(model(c)['parts']-base['parts']).abs().max().item()
    if not np.isfinite([e1,e2]).all():raise ValueError('Nonfinite invariance check')
    return dict(unrelated_query_max_abs=e1,unrelated_query_pass_at_3e_5=e1<=3e-5,support_permutation_max_abs=e2,support_permutation_pass_at_2e_4=e2<=2e-4,shared_load_change_max_abs=(post['parts']-prev['parts']).abs().max().item(),shared_load_kg_after=float(post['completion']['load_groups'][ga]['mass_kg']['estimate']))
def execute(run,dest,cap):
    path=ROOT/'runs'/run;proof=verify_completed(path);dest.mkdir(parents=True)
    sys.path.insert(0,str(path/'code'))
    from model import SceneModel
    from cohort import stratified
    from fast_scene import load_scene
    from virtual_metrics import score
    bundle=torch.load(path/'best.pt',weights_only=True,map_location='cpu');model=SceneModel(**bundle['model_kwargs']);model.load_state_dict(bundle['state_dict']);model.eval();torch.set_num_threads(2)
    manifest_path=ROOT/'experiments/scale_plan_v1/strict_growth_1200/physical_cohort.json';m=json.loads(manifest_path.read_bytes());ids=stratified(m['entries'],'development',cap,20261118)
    if not m['collision_audited'] or any(m['entries'][sid]['split']!='development' for sid in ids):raise RuntimeError('Non-strict development data')
    record={'model':run,'proof':proof,'cohort_sha256':digest(manifest_path),'code_sha256':digest(__file__),'model_weights_sha256':digest(path/'best.pt'),'checkpoint_selection':json.loads((path/'selected.json').read_text()),'scene_ids':ids,'seeds':[17,41],'support_records':64,'queries':32,'interpreter':sys.executable,'torch':torch.__version__,'worksheet':'scene','learned_pair_parameters':{k:float(v) for k,v in model.named_parameters() if k.startswith('paired_load.')}}
    (dest/'config.json').write_text(json.dumps(record,indent=1)+'\n')
    rows=[];checks=None
    with torch.no_grad():
        for sid in ids:
            scene=load_scene(sid,frame='scene',root=Path(m['physical_root']))
            for seed in (17,41):
                panel=SupportPanel(scene,seed,32)
                for pairing,mode in MODES:
                    task,audit=panel.make(64,pairing,'hidden' if mode=='all_masses' else mode)
                    if mode=='all_masses':
                        for g in task['inputs']['load_groups']:
                            label=task['targets']['completion']['load_groups'][g]['mass_kg'];task['inputs']['load_groups'][g]['mass_kg']={'observed_mask':1,'value':label['value']};label['loss_mask']=0
                    public=task['inputs'];out=model(public,return_diagnostics=True);metrics=score(task,out,strict=True)
                    d=out['diagnostics'];mass=audit_status(public,task['targets']['completion'],out)
                    rows.append({'scene':sid,'model':m['entries'][sid]['model'],'seed':seed,'poses':64//pairing,'mode':mode,'support_sha256':audit['support_sha256'],'query_sha256':audit['query_sha256'],'scores':metrics,'working_mass_estimates':mass,'mass_data_rank':d.get('paired_profiled_mass_rank'),'mass_data_nullity':d.get('paired_mass_nullity'),'num_hidden_masses':d.get('paired_hidden_mass_groups'),'joint_full_local_rank':d['physical_local_rank'],'ambiguity':'An unanchored projected mass null direction makes absolute mass unresolved even if the prior can produce a numerical estimate.' if d.get('paired_mass_nullity',0)>0 else None})
                    if checks is None and pairing==2 and mode=='hidden':checks=perturbations(public,model,out)
    (dest/'checks.json').write_text(json.dumps(checks,indent=1)+'\n')
    (dest/'metrics.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    (dest/'finished.json').write_text(json.dumps({'episodes':len(rows),'scene_count':len(ids),'seeds':2,'metrics_sha256':digest(dest/'metrics.jsonl')})+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--scenes',type=int,default=12);a=p.parse_args();execute(a.run,a.output,a.scenes)
