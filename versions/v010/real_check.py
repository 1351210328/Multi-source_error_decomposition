"""Frozen position-only development forward comparison, no real label enters inference."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch,numpy as np
from model import SceneModel
ROOT=Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT/'evaluation/v003'))
from real_data import read_records,frozen_manifest,task_input,metrics,SEEDS,ROBOTS
from env_check import environment

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,default=ROOT/'runs/strict1_v008_pose_kernel_s41/best.pt')
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('real_development.json'))
    args=p.parse_args()
    torch.set_num_threads(2)
    records=read_records();m=frozen_manifest();ck=torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    model=SceneModel(**ck['model_kwargs']).eval();model.load_state_dict(ck['state_dict'])
    results=[]
    with torch.no_grad():
        for code in ROBOTS:
            ids=m[code]['partitions']['development'];y=np.array([records[code][i]['y'] for i in ids])
            for seed in SEEDS:
                sup=m[code]['support_order'][str(seed)][:64]
                t=task_input(code,sup,ids,records[code])
                model.residual_mode='old';old=model(t)
                model.residual_mode='risk';new=model(t)
                assert torch.equal(old['parts'],new['parts']) and torch.equal(old['total'],new['total'])
                results.append(dict(robot=code,seed=seed,macro_mae=metrics(y,new['total'][:,:3].numpy())['macro_mae'],
                                    max_delta_all_parts=(old['parts']-new['parts']).abs().max().item()))
            print(code,np.mean([r['macro_mae'] for r in results if r['robot']==code]),flush=True)
    args.out.write_text(json.dumps({'split':'development','environment':environment(),'sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),'rows':results},indent=2)+'\n')
if __name__=='__main__':main()

