"""Paired 64-record development-only ablation of deterministic reference shifts."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from model import SceneModel,nominal_reference
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.append(str(ROOT/'evaluation/v003'))
from real_data import SEEDS, ROBOTS,read_records,frozen_manifest,task_input,metrics
from env_check import environment

def main():
    torch.set_num_threads(2)
    path=ROOT/'evaluation/v006/runs/landmark_strict1_v006_joint_s41_at_first_check/best.pt'
    ck=torch.load(path,weights_only=True,map_location='cpu')
    m=SceneModel(**ck.get('model_kwargs',{})).eval()
    m.load_state_dict(ck.get('state_dict',ck))
    records=read_records();splits=frozen_manifest();rows=[]
    with torch.no_grad():
        for code in ROBOTS:
            selected=splits[code]['partitions']['development']; data=records[code]
            y=np.array([data[k]['y'] for k in selected])
            for seed in SEEDS:
                sup=splits[code]['support_order'][str(seed)][:64]
                inp=task_input(code,sup,selected,data)
                g=nominal_reference(inp,m.log_noise.double())
                a=m.direct(inp)
                z,o=m.direct.endpoints(inp,g)
                alpha=a['reference_weight']
                m.direct.mode='off'
                original=m(inp)['total'][:,:3]
                m.direct.mode='adaptive'
                new=m(inp)
                direct1=metrics(y,o[64:].numpy())['macro_mae']
                direct0=metrics(y,z[64:].numpy())['macro_mae']
                rows.append(dict(robot=code,seed=seed,query=len(selected),budget=64,
                    direct0=direct0,direct1=direct1,direct_adaptive=metrics(y,a['residual_mm'][64:].numpy())['macro_mae'],
                    prior_ensemble=metrics(y,original.numpy())['macro_mae'],new_ensemble=metrics(y,new['total'][:,:3].numpy())['macro_mae'],
                    alpha=alpha,support_g_mm=float(g[:64].square().sum(-1).mean().sqrt()),
                    oof_contrast_mm=a.get('oof_contrast_mae_mm'),query_g_mm=float(g[64:].square().sum(-1).mean().sqrt())))
            print(code,{k:np.mean([r[k] for r in rows if r['robot']==code]) for k in ('direct0','direct1','direct_adaptive','prior_ensemble','new_ensemble','alpha','support_g_mm','query_g_mm')},flush=True)
    obj={'split':'development','runtime':environment(),'source_weights_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':rows}
    (HERE/'reference_development.json').write_text(json.dumps(obj,indent=2)+'\n')

if __name__=='__main__':main()

