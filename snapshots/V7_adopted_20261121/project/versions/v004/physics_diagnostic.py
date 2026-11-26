"""Local physical attribution fidelity and observability on the exported full episodes."""
from pathlib import Path
import copy
import json
import torch
from model import SceneModel

def main():
    torch.set_num_threads(1)
    torch.manual_seed(18)
    root=Path(__file__).resolve().parents[2]
    path=next(root.glob('sources/**/example_position_only.json')).parent
    outputs={}
    for nonlin in [False,True]:
        net=SceneModel(nonlinear=nonlin)
        records=[]
        for file in sorted(path.glob('*.jsonl')):
            for ln in file.read_text().splitlines():
                task=json.loads(ln)
                if task['metadata']['profile']!='full':continue
                model=task['inputs']['scene']['robot_nominal']
                descriptors=json.loads(next(root.glob('sources/**/robot_models.json')).read_text())[model['robot_model']]
                for k in ('joint_axes_at_zero','joint_origins_at_zero_mm'):
                    model[k]=descriptors[k]
                with torch.no_grad():pred=net(task['inputs'])
                truth=torch.tensor([[[*t['contributions'][src]['position_mean_mm'],*t['contributions'][src]['orientation_rotvec_deg']] for src in ['installation','joint','payload']] for t in task['targets']['query']])
                diff=pred['parts'][:,:3]-truth
                records.append({'scene':task['metadata']['scene_id'],'max_component_mm':diff[:,:,:3].abs().max().item(),'max_component_deg':diff[:,:,3:].abs().max().item()})
        outputs['nonlinear' if nonlin else 'linear']=records
    print(json.dumps(outputs,indent=2))
if __name__=='__main__':main()

