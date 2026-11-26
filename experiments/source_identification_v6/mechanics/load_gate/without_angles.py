"""Locked development ablation: remove measured (not commanded) support orientations from load-hidden scenes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent));import collect as c
from experiments.world_sources_v4.model.collect import schedule
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world,BUDGETS
from inference.predict import FrozenScenePredictor

def hide(pub):
    return dict(pub,support=[dict(row,actual_orientation_wxyz={'observed_mask':0,'value':None}) for row in pub['support']])
def init():
    global NET
    torch.set_num_threads(1);NET=FrozenScenePredictor(HERE/'best.pt').model
def score(spec):
    role,sid,n,pr,layout=spec;sc=open_world(sid,'development');total=np.zeros((2,4));mass=np.zeros((2,2));cnt=0;groups=0;okrows=0
    with torch.inference_mode():
        for ep in episodes(sc,n,21573,pr,layout):
            ctx=hide(ep.context()['inputs']);cache=NET.condition(ctx);post=cache['mechanical'];info=post['info']
            target=ep.task(ep.query_rows[:1])['targets']['completion']['load_groups'];rating=ctx['scene']['robot_nominal']['rated_payload_kg']
            y=np.array([target[t]['mass_kg']['value']/rating for t in info['names']]);groups+=len(y)
            for j,z in enumerate((info['theta'],post['second'])):
                dm=z[18:].numpy()-y;mass[j]+=np.array([np.abs(dm).sum(),np.square(dm).sum()])
            for k in range(0,len(ep.query_rows),512):
                ids=ep.query_rows[k:k+512];pub=hide(ep.task(ids)['inputs']);true=ep.numeric(ids)[1]['source_position_mean_mm']
                o,bank,b=NET.physical_trial(pub,cache);g=NET.mechanical_gains[b,:,None,:];d=(bank*g).sum(-1);d=torch.cat((d,-d.sum(1,keepdim=True)),1)
                for j,v in enumerate((o['parts'][:,:,:3],o['parts'][:,:,:3]+d)):
                    e=v.double().numpy()-true;h=np.abs(e)<=.1580035493562464
                    total[j]+=[h.all(1).sum(),h[:,2].sum(),h[:,3].sum(),np.square(e[:,2]).sum()]
                cnt+=len(ids)
    return n,cnt,groups,total,mass
def main():
    jobs=[(role,sid,n,pr,layout) for role,sid,_,pr,layout in schedule('development') if pr=='load_hidden' for n in BUDGETS]
    acc={n:[0,0,np.zeros((2,4)),np.zeros((2,2))] for n in BUDGETS}
    with ProcessPoolExecutor(35,initializer=init) as ex:
        for n,r,g,t,m in ex.map(score,jobs):
            acc[n][0]+=r;acc[n][1]+=g;acc[n][2]+=t;acc[n][3]+=m
    out={}
    for n,(r,g,t,m) in acc.items():
        t[:,:3]/=3*r;t[:,3]=np.sqrt(t[:,3]/r);m[:,0]/=g;m[:,1]=np.sqrt(m[:,1]/g)
        out[str(n)]={'queries':r,'group_fits':g,'source_metrics':t.tolist(),'hidden_mass_errors':m.tolist()}
    c.atomic(HERE/'without_angles.json',{'held_fixed':'same 69 assigned load-hidden development installations, nominal commanded pose, same raw rows and nested support sets; force all measured support orientations missing for BOTH incumbent and frozen candidate','weights':c.digest(HERE/'best.pt'),'methods':['v5','new_load_gate'],'source_metrics':['four-source joint axis hit','payload axis hit','unknown axis hit','payload vector RMS mm'],'mass_metrics':['mass MAE / rated load','mass RMSE / rated load'],'by_budget':out})
if __name__=='__main__':main()
