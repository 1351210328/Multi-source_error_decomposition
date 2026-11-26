"""Compare two independent total hypotheses and their group cross-fit on DEVELOPMENT only."""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from model import SceneModel
from physical_model import SceneModel as PhysicalModel
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.append(str(ROOT/'evaluation/v003'))
from real_data import SEEDS,ROBOTS,read_records,frozen_manifest,task_input,metrics
from env_check import environment

def main():
    torch.set_num_threads(2)
    checkpoint=ROOT/'runs/v005_joint_genshin_seed71/best.pt'
    initial=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=SceneModel(**initial.get('model_kwargs',{})).eval()
    missing=model.load_state_dict(initial.get('state_dict',initial),strict=False)
    assert not missing.unexpected_keys and all(k=='log_evidence_temperature' or k.startswith('direct.') for k in missing.missing_keys)
    records=read_records()
    splits=frozen_manifest()
    rows=[]
    with torch.no_grad():
        for robot in ROBOTS:
            support_spec=splits[robot]['support_order']
            ids=splits[robot]['partitions']['development']
            truth=np.array([records[robot][i]['y'] for i in ids])
            for seed in SEEDS:
                support=support_spec[str(seed)][:64]
                task=task_input(robot,support,ids,records[robot])
                out=model(task,return_diagnostics=True)
                physical=PhysicalModel.forward(model,task)['total'][:,:3].numpy()
                direct=model.direct(task)['residual_mm'][len(support):].numpy()
                pred=out['total'][:,:3].numpy()
                rows.append(dict(robot=robot,seed=seed,n=64,query=len(ids),
                      physical=metrics(truth,physical)['macro_mae'],direct=metrics(truth,direct)['macro_mae'],
                      crossfit=metrics(truth,pred)['macro_mae'],diagnostics=out['diagnostics']))
            print(robot,{key:float(np.mean([r[key] for r in rows if r['robot']==robot])) for key in ('physical','direct','crossfit')},flush=True)
    result={'scored':'development only','runtime':environment(),'run':'v005_joint_genshin_seed71','checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'rows':rows}
    target=HERE/'development_evidence.json'
    target.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()

