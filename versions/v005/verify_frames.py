"""Standalone production-frame, partial-completion, and zero-support diagnostics."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import torch
from model import SceneModel
from completion import completion_record
from geometry import quat_rot
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'production'))
from task_frame_adapter import adapt_task


def main():
    torch.set_num_threads(1)
    torch.manual_seed(12)
    sample=json.loads(next((ROOT/'sources').rglob('example_position_only.json')).read_text())
    m=SceneModel()
    u=copy.deepcopy(sample['inputs'])
    u['support']=[]
    zero=m(u,return_diagnostics=True)
    assert torch.isfinite(zero['total']).all()
    assert zero['diagnostics']['physical_local_rank']==0
    stored=completion_record({'value':[.2,None,None],'observed_mask':[1,0,0]},
            torch.tensor([9.,.1,.4]), [False,True,False])
    assert stored['status']==['observed','imputed','unresolved']
    assert abs(float(stored['completed_value'][0])-.2)<1e-7 and stored['completed_value'][2] is None
    # Select completed native sidecars from a bounded number of distinct models.
    spec=importlib.util.spec_from_file_location('physical_episodes',ROOT/'versions/v004/episodes.py')
    ep=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ep)
    manifest=ep.inventory()
    seen={}
    for path in sorted((ROOT/'production/base_views_v2').glob('*.json')):
        entry=manifest[path.stem]
        if entry['split']=='train':
            seen.setdefault(entry['model'],path.stem)
        if len(seen)==6:break
    dataset=ep.Episodes(manifest,'train')
    errors=[]
    for name,fid in seen.items():
        task=dataset.task(fid,831,8,8,0,'full')
        task=adapt_task(task,'actual_base')
        y=task['targets']['query']
        u=task['inputs']
        out=m(u,return_diagnostics=True)
        assert torch.isfinite(out['parts']).all()
        loss=out['parts'].square().mean()
        m.zero_grad()
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        data=torch.tensor([[v['contributions'][k]['position_mean_mm']+v['contributions'][k]['orientation_rotvec_deg'] for k in ('installation','joint','payload','unknown')] for v in y],dtype=torch.float64)
        pred=out['parts'].detach().double()
        coord=u['scene']['coordinate_system']['installation_parameter_reference']
        rm=quat_rot(torch.tensor(coord['nominal_base_orientation_wxyz'],dtype=torch.float64))
        delta=quat_rot(torch.tensor(u['scene']['installation_rotation_wxyz']['value'],dtype=torch.float64))
        D=rm.T @ delta @ rm
        def remove_frame_interaction(v):
            # phi_U=(I+D)u/2, phi_B=phi_B^physical+(I-D)u/2
            mean=torch.linalg.solve((torch.eye(3,dtype=D.dtype)+D)/2,v[:,3,:3].T).T
            novel=v.clone()
            novel[:,0,:3]-=(mean-mean@D.T)/2
            return novel[:,:3]
        delta=remove_frame_interaction(pred)-remove_frame_interaction(data)
        p=float(delta[:,:,:3].abs().max())
        a=float(delta[:,:,3:].abs().max())
        assert p<.01 and a<.001,(name,p,a)
        errors.append(dict(model=name,scene=fid,position_mm=p,orientation_deg=a))
    assert len(errors)==6
    print(json.dumps({'python':sys.executable,'torch':str(torch.__version__),'tested':errors,'zero_support':zero['diagnostics'],'partial_null':stored['status']},indent=2))

if __name__=='__main__':main()

