"""Native virtual development and separate perturbations of the reported TCP reference."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from model import SceneModel,nominal_reference
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.append(str(ROOT/'runs/strict1_v006_joint_s41/code'))
from cohort import stratified
from fast_scene import load_scene
from losses import parts_delta

def alter(task, follow):
    """A deterministic 2 mm grid for the reported target; preserve original.
    follow=1 gives a change of comparison origin with measured TCP unchanged.
    follow=0 translates measured and command positions equally, preserving errors.
    The command-reference shift is defined in the scene frame for this experiment.
    """
    out=deepcopy(task)
    rows=out['inputs']['support']+out['inputs']['query']
    ns=len(out['inputs']['support'])
    for i,row in enumerate(rows):
        pt=np.array(row['target_pose']['position_mm']);rounded=np.round(pt/2.)*2
        shift=(pt-rounded)*follow
        row['target_pose']['position_mm']=rounded.tolist()
        if i<ns:
            row['total_position_error_mm']=(np.array(row['total_position_error_mm'])+shift).tolist()
        else:
            y=out['targets']['query'][i-ns]
            for key in ('total_position_mean_mm','total_position_observed_mm'):
                y[key]=(np.array(y[key])+shift).tolist()
            u=y['contributions']['unknown']
            u['position_mean_mm']=(np.array(u['position_mean_mm'])+shift).tolist()
    out['metadata']['reference_experiment']=dict(ideal_grid_mm=2,reference_weight=follow,scope='analytic development ablation')
    return out

def main():
    torch.set_num_threads(2)
    path=ROOT/'evaluation/v006/runs/landmark_strict1_v006_joint_s41_at_first_check/best.pt'
    ck=torch.load(path,weights_only=True,map_location='cpu')
    m=SceneModel(**ck.get('model_kwargs',{})).eval()
    m.load_state_dict(ck.get('state_dict',ck))
    manifest=ROOT/'manifests/strict_stage1.json'; cohort=json.loads(manifest.read_text())
    names=stratified(cohort['entries'],'development',8,20261118)
    records=[]
    for name in names:
        frames=('scene','actual_base')
        for frame in frames:
            s=load_scene(name,frame=frame,root=Path(cohort['physical_root']))
            t=s.sample_task(n_support=64,n_query=12,seed=12209,episode=0,profile='position_only',missing_rate=.5)
            variants=[('native',t)]
            if frame=='scene':
                variants+= [('reference_only',alter(t,1)),('command_followed',alter(t,0))]
            for label,task in variants:
                rows=task['targets']['query']
                labels=torch.tensor([[r['contributions'][k]['position_mean_mm'] for k in ('installation','joint','payload','unknown')] for r in rows])
                y=torch.tensor([r['total_position_mean_mm'] for r in rows])
                assert (labels.sum(1)-y).abs().max()<5e-5
                inp=task['inputs']
                with torch.no_grad():
                    g=nominal_reference(inp,m.log_noise.double())
                    m.direct.mode='off'
                    old=m(inp)
                    m.direct.mode='adaptive'
                    new=m(inp)
                    a=m.direct(inp)
                    z,o=m.direct.endpoints(inp,g)
                    old_err,_=parts_delta(task,old);new_err,_=parts_delta(task,new)
                    def errors(delta):
                        error=delta[:,:,:3]
                        return error.square().sum(-1).mean(0).sqrt().tolist()
                    records.append(dict(sid=name,frame=frame,variant=label,
                        robot=cohort['entries'][name]['model'],support_rms=g[:64].square().sum(-1).mean().sqrt().item(),
                        alpha=a['reference_weight'],direct0=(z[64:]-y).abs().mean().item(),direct1=(o[64:]-y).abs().mean().item(),
                        direct_adaptive=(a['residual_mm'][64:]-y).abs().mean().item(),
                        ensemble0=(old['total'][:,:3]-y).abs().mean().item(),ensemble_adaptive=(new['total'][:,:3]-y).abs().mean().item(),
                        part0=errors(old_err),part_adaptive=errors(new_err),
                        source_difference=(new['parts']-old['parts']).abs().amax((0,2)).tolist()))
        print(name,flush=True)
    for v in ('native','reference_only','command_followed'):
        rs=[r for r in records if r['variant']==v]
        print(v,{k:float(np.mean([r[k] for r in rs])) for k in ('alpha','support_rms','direct0','direct1','direct_adaptive','ensemble0','ensemble_adaptive')},flush=True)
    (HERE/'reference_virtual.json').write_text(json.dumps({'weights_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'cohort_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'rows':records,'python':sys.executable},indent=2)+'\n')

if __name__=='__main__':main()

