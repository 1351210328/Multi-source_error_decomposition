"""Aggregate per-source and total paired differences, with physical installation as sampling unit."""
import argparse,csv,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
NAMES=['clean_components_full_s29','clean_e5_linear_mechanism_s29','clean_e5_no_set_context_s29']
PARTS=('installation','joint','payload','unknown')

def select(r):
    m={'total_pos_mm':r['position_vector_rmse_mm'],'total_rot_deg':r['orientation_geodesic_rmse_deg'],'cancellation_mm':r['cancelling_position_error_mm']}
    for name in PARTS:
        f=r['sources'][name];m[name+'_mm']=f['error_position_rmse_mm'];m[name+'_deg']=f['error_rotvec_rmse_deg']
    return m

def load(n):
    path=ROOT/'experiments/results'/(n+'_development')/'results.jsonl';out={}
    for l in path.open():
        r=json.loads(l);key=(r['scene'],r['seed'],r['frame'],r['profile'],r['budget'])
        if key in out:raise ValueError('Duplicate evaluation task')
        out[key]=(r['model'],select(r))
    return out

def main():
    models=[load(n) for n in NAMES]
    if not(len(models[0])==960 and all(a.keys()==models[0].keys() for a in models[1:])):raise ValueError('Not all 960 tasks are paired')
    conditions=[('all','all',0)]+sorted({k[2:] for k in models[0]})
    fields=list(next(iter(models[0].values()))[1])
    rng=np.random.default_rng(20261119)
    table=[]
    for frame,prof,budget in conditions:
        keys=[k for k in models[0] if frame=='all' or k[2:]==(frame,prof,budget)]
        robots=sorted({models[0][k][0] for k in keys})
        installations=sorted({k[0] for k in keys})
        robot={k[0]:models[0][k][0] for k in keys}
        # Keep model macro weighting for point estimates. Stratification isn't possible
        # when a model has just one installation. Bootstrap by the independent
        # installation clusters within this panel for a descriptive robustness range.
        idx=rng.integers(0,len(installations),size=(4000,len(installations)))
        vals=np.zeros((3,len(installations),len(fields)))
        for b,ds in enumerate(models):
            for si,sc in enumerate(installations):
                vals[b,si]=np.mean([[ds[k][1][f] for f in fields] for k in keys if k[0]==sc],axis=0)
        weights=np.array([1/(len(robots)*sum(robot[s]==robot[sc] for s in installations)) for sc in installations])
        for which in (1,2):
            delta=vals[which]-vals[0]
            boots=delta[idx];bw=weights[idx];means=(boots*bw[:,:,None]).sum(1)/bw.sum(1)[:,None]
            lo,hi=np.quantile(means,[.025,.975],axis=0)
            for j,f in enumerate(fields):
                table.append(dict(frame=frame,profile=prof,budget=budget,arm=NAMES[which],metric=f,task_pairs=len(keys),models=len(robots),
                    full=float(weights@vals[0,:,j]),ablated=float(weights@vals[which,:,j]),diff=float(weights@delta[:,j]),ci_low=lo[j],ci_high=hi[j],
                    larger_error_scenes=int((delta[:,j]>0).sum())))
    with (HERE/'paired_effects.csv').open('w',newline='') as s:
        w=csv.DictWriter(s,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
if __name__=='__main__':main()

