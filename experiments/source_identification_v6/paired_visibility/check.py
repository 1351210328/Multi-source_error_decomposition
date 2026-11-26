"""Matched optional-input experiment on fixed commands, support rows and query labels."""
import json,hashlib,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path.insert(0,str(R))
from inference.predict import load_model_class
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world,BUDGETS
from experiments.world_sources_v4.data.world_data import inventory,scene_ids
C=R/'experiments/fixed_tolerance_v5/model/constrained'
T=json.loads((R/'experiments/fixed_tolerance_v5/threshold/locked_thresholds.json').read_bytes())['position_threshold_mm']
def init():
    global model
    torch.set_num_threads(1);s=torch.load(C/'best.pt',map_location='cpu',weights_only=True);model=load_model_class(C/'code')(**s['model_kwargs']);model.load_state_dict(s['state_dict']);model.eval()
def score(sid):
    scene=open_world(sid,'development');agg=np.zeros((6,4,8));n=np.zeros(6)
    for j,b in enumerate(BUDGETS):
        hidden=episodes(scene,b,715203,profile='position_only',layout='paired')
        full=episodes(scene,b,715203,profile='full',layout='paired')
        for ep,visible in zip(hidden,full):
            assert np.array_equal(ep.support_rows,visible.support_rows) and np.array_equal(ep.query_rows,visible.query_rows)
            a=ep.context()['inputs'];f=visible.context()['inputs']
            assert all(row['actual_orientation_wxyz']['observed_mask']==0 for row in a['support'])
            assert np.all(f['scene']['installation_translation_mm']['observed_mask'])
            alternatives=[]
            for idx in range(4):
                public=dict(a,scene=dict(a['scene']))
                if idx&1:public['scene']['installation_translation_mm']=f['scene']['installation_translation_mm']
                if idx&2:
                    public['support']=[dict(old,actual_orientation_wxyz=new['actual_orientation_wxyz']) for old,new in zip(a['support'],f['support'])]
                    assert all(np.all(r['actual_orientation_wxyz']['observed_mask']) for r in public['support'])
                alternatives.append((public,model.condition(public)))
            for st in range(0,len(ep.query_rows),384):
                ix=ep.query_rows[st:st+384];q=ep.task(ix)['inputs']['query'];y=ep.numeric(ix)[1]
                for i,(pub,cache) in enumerate(alternatives):
                    result=model(dict(pub,query=q),support_cache=cache)
                    err=result['parts'].double().numpy()[:,:,:3]-y['source_position_mean_mm']
                    hit=np.abs(err)<=T;joint=hit.all(1)
                    et=result['total'].double().numpy()[:,:3]-y['total_position_mean_mm']
                    agg[j,i]+=np.r_[hit.mean(2).sum(0),joint.mean(1).sum(),joint.all(1).sum(),np.linalg.norm(et,axis=1).sum(),np.abs(err[:,0]*err[:,3]).mean(1).sum()]
                n[j]+=len(ix)
    assert np.all(n==scene.n_rows)
    return agg,n,scene.model
def run(sid):
    with torch.inference_mode():return score(sid)
def main():
    inv=inventory();first={}
    for sid in sorted(scene_ids('development'),key=lambda s:hashlib.sha256(('715203'+s).encode()).hexdigest()):first.setdefault(inv[sid]['robot_model'],sid)
    with ProcessPoolExecutor(22,initializer=init) as ex:results=list(ex.map(run,first.values()))
    agg=sum(v[0] for v in results);n=sum(v[1] for v in results);z=agg/n[:,None,None]
    out=dict(fields=['no optional inputs','measured mount translation','support measured orientation','both'],values=['installation hit','joint hit','load hit','unknown hit','four sources same axis','four sources all XYZ','mean total vector residual mm','mean absolute product installation/unknown residual mm2'],all=z.mean(0).tolist(),by_budget=z.tolist(),model_equal=np.mean([a/n2[:,None,None] for a,n2,_ in results],axis=(0,1)).tolist(),budgets=BUDGETS,unique_rows=int(n[0]),scenes=len(first),models=sorted(first),scene_ids=list(first.values()),seed=715203)
    (H/'results.json').write_text(json.dumps(out,indent=2))
    print(out['unique_rows'],np.round(z.mean(0)[:,4:7],6).tolist(),flush=True)
if __name__=='__main__':main()

