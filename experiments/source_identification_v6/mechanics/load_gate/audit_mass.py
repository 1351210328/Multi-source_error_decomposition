"""Fixed solver audit. Private load labels are opened exclusively after conditioning, for scoring only."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent));import collect as c
from experiments.world_sources_v4.model.collect import schedule
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes,BUDGETS

def score(s):
    _,sid,n,pr,l=s;scene=open_world(sid,'development');sums=np.zeros((3,4));ng=0
    for ep in episodes(scene,n,21573,pr,l):
        pub=ep.context()['inputs']
        with torch.inference_mode():cache=c.NET.condition(pub)['mechanical']
        # Ground truth appears for the first time here, after the fit to available public measurements.
        y=ep.task(ep.query_rows[:1])['targets']['completion']['load_groups']
        info=cache['info'];names=info['names'];rating=float(pub['scene']['robot_nominal']['rated_payload_kg'])
        truth=np.array([y[t]['mass_kg']['value'] for t in names]);ng+=len(truth)
        for i,key in enumerate(('theta','first','second')):
            vec=info['theta'] if key=='theta' else cache[key];e=vec[18:].double().numpy()-truth/rating
            sums[i]+=[np.abs(e).sum(),np.square(e).sum(),np.abs(e*rating).sum(),np.square(e*rating).sum()]
    return n,ng,sums

def main():
    jobs=[(role,sid,n,pr,layout) for role,sid,_,pr,layout in schedule('development') if pr=='load_hidden' for n in BUDGETS]
    agg={n:[0,np.zeros((3,4))] for n in BUDGETS}
    with ProcessPoolExecutor(26,initializer=c.init) as ex:
        for n,k,vals in ex.map(score,jobs):
            agg[n][0]+=k;agg[n][1]+=vals
    out={}
    for n,(k,a) in agg.items():
        v=a/k;v[:,[1,3]]=np.sqrt(v[:,[1,3]]);out[str(n)]={'number_of_load_appearances':k,'per_method':v.tolist()}
    c.atomic(HERE/'hidden_mass_diagnostic.json',{'sources':['neural_prior','mechanics_w4','mechanics_w40'],'units':['MAE_fraction_rated','RMSE_fraction_rated','MAE_kg','RMSE_kg'],
      'development_installations':len(jobs)//6,'description':'Assigned load_hidden installations in the same development plan. Score all five anonymous mass tokens after each of two complementary support fits. No fitting on development labels and no use of this diagnostic for selecting the release.','by_budget':out})
if __name__=='__main__':main()
