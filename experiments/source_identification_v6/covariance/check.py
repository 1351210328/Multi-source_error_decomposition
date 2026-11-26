"""Paired development experiment with a separately identified complete-observation diagnostic."""
from concurrent.futures import ProcessPoolExecutor
import json,hashlib,sys,os
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.model.collect import schedule
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes,BUDGETS
from inference.predict import load_model_class

V5=ROOT/'experiments/fixed_tolerance_v5'
BASE=V5/'model/constrained'
LIMIT=json.loads((V5/'threshold/locked_thresholds.json').read_bytes())['position_threshold_mm']
def init():
    global old,new,query_support
    torch.set_num_threads(1)
    ck=torch.load(BASE/'best.pt',map_location='cpu',weights_only=True)
    def get(p):
        m=load_model_class(p)(**ck['model_kwargs']);m.load_state_dict(ck['state_dict']);return m.eval()
    old=get(BASE/'code');new=get(HERE/'code')
    query_support=new.features.__globals__['query_support']

def complete(pub):
    def observed(k):return bool(np.all(k['observed_mask']))
    scene=pub['scene']
    return all(observed(scene[k]) for k in ('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm')) and all(observed(f[k]) for f in pub['load_groups'].values() for k in ('mass_kg','com_flange_mm'))

def one(spec):
    role,sid,_,profile,layout=spec;dst=HERE/'stats'/(sid+'.npz')
    if dst.exists():return
    scene=open_world(sid,expected_split=role)
    hits=np.zeros((6,3,4,3),np.int64);joint=np.zeros((6,3,3),np.int64);whole=np.zeros((6,3),np.int64)
    total_abs=np.zeros((6,3));tot_sse=total_abs.copy();sse=np.zeros((6,3,4));n=np.zeros(6,np.int64);full=np.zeros(6,np.int64)
    with torch.inference_mode():
        for i,b in enumerate(BUDGETS):
            for ep in episodes(scene,b,21573,profile=profile,layout=layout):
                pu=ep.context()['inputs'];c0=old.condition(pu);c1=new.condition(pu);valid=complete(pu)
                for st in range(0,len(ep.query_rows),512):
                    ix=ep.query_rows[st:st+512];pub=ep.task(ix)['inputs'];y=ep.numeric(ix)[1]
                    v0=old(pub,support_cache=c0);v1=new(pub,support_cache=c1)
                    if not torch.equal(v0['total'],v1['total']):raise ValueError('frozen total changed')
                    a0=v0['parts'][:,:,:3].double().numpy();a1=v1['parts'][:,:,:3].double().numpy()
                    if valid:
                        _,_,u,_=query_support(pub,c1['posterior'],v1['parts'].double())
                        a2=a0.copy();a2[:,3]=u[:,:3].numpy();full[i]+=len(ix)
                    else:a2=a0
                    n[i]+=len(ix)
                    for j,parts in enumerate((a0,a1,a2)):
                        err=parts-y['source_position_mean_mm'];ok=np.abs(err)<=LIMIT
                        total=(v0['total'][:,:3].double().numpy() if j!=2 or not valid else parts.sum(1))
                        e=total-y['total_position_mean_mm']
                        hits[i,j]+=ok.sum(0);joint[i,j]+=ok.all(1).sum(0);whole[i,j]+=ok.all((1,2)).sum()
                        total_abs[i,j]+=np.linalg.norm(e,axis=1).sum();tot_sse[i,j]+=np.square(e).sum();sse[i,j]+=np.square(err).sum((0,2))
            if n[i]!=scene.n_rows:raise ValueError('query coverage')
    tmp=dst.with_suffix('.part.npz');np.savez_compressed(tmp,hits=hits,joint=joint,whole=whole,sse=sse,total_abs=total_abs,tot_sse=tot_sse,n=n,full=full,profile=profile);tmp.replace(dst)

def main():
    specs=schedule('development');(HERE/'stats').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=32,initializer=init) as pool:
        for k,_ in enumerate(pool.map(one,specs),1):
            if k%50==0:print(k,flush=True)
    data=[]
    for _,s,*_ in specs:
        with np.load(HERE/'stats'/(s+'.npz')) as v:data.append({k:v[k] for k in v})
    def summarize(sub):
        n=sum(d['n'].sum() for d in sub);o={}
        for k in ('hits','joint','whole','total_abs','tot_sse','sse'):
            z=sum(d[k].sum(0) for d in sub)/n
            o[k]=(np.sqrt(z) if k in ('sse','tot_sse') else z).tolist()
        o['queries']=int(n);return o
    report=dict(methods=['frozen v5','frozen total with learned source kernel','direct empirical unknown prediction when all mechanical inputs observed, v5 elsewhere'],limit=LIMIT,all=summarize(data),complete_only=summarize([d for d in data if (d['full']==d['n']).all()]),budgets=list(BUDGETS),per_budget={str(b):summarize([{k:(v[i:i+1] if v.ndim and v.shape[0]==6 else v) for k,v in d.items()} for d in data]) for i,b in enumerate(BUDGETS)})
    (HERE/'development.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('done',report['all']['total_abs'],report['all']['whole'],flush=True)
if __name__=='__main__':main()

