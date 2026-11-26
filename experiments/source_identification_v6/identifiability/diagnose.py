"""Stratify frozen source errors by actual public masks and nominal query orientation."""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
from witness import HERE,ROOT,DATA,T
from experiments.world_sources_v4.data.world_data import scene_ids

CACHE=ROOT/'experiments/fixed_tolerance_v5/model/cache/development'
BUDGETS=(8,16,32,64,128,256)
SOURCES=('installation','joint','payload','unknown')

def summary(e):
    n=len(e);ab=np.abs(e);hit=ab<=T
    ig=e[:,0].ravel();u=e[:,3].ravel();j=e[:,1].ravel()
    two=np.r_[[(np.abs(v)>T).sum() for v in (ig,j,u)]]
    def pair(a,b):
        both=(abs(a)>T)&(abs(b)>T)
        return [int(both.sum()),int((a[both]*b[both]<0).sum()),a.sum(),b.sum(),a@a,b@b,a@b]
    return np.r_[n,np.square(e).sum(axis=(0,2)),hit.sum(axis=(0,2)),hit.all(1).sum(0),hit.all((1,2)).sum(),pair(ig,u),pair(ig,j)]

def one(sid):
    cfg=json.loads((DATA/'scenes'/(sid+'.json')).read_bytes())
    rb=cfg['robot_model'];model=json.loads((DATA/'nominal_native'/(rb+'.json')).read_bytes())
    rnom=R.from_quat(cfg['nominal_base_quaternion_wxyz'],scalar_first=True)*R.from_quat(model['nominal_tcp_at_zero_wxyz'],scalar_first=True)
    with np.load(DATA/'fast_cache'/(sid+'.npz'),allow_pickle=False) as z:
        names=z['fields'].tolist();fc=z['values']
        q=fc[:,[names.index('tcp_quaternion_ideal_'+a) for a in 'wxyz']]
        poses=np.unique(fc[:,[names.index('joint_angle_ideal_'+str(a)+'_deg') for a in range(1,7)]],axis=0)
        command_hash=hashlib.sha256(poses.astype('<f8').tobytes()).hexdigest()
        angle=np.rad2deg((R.from_quat(q,scalar_first=True)*rnom.inv()).magnitude())
    sums=defaultdict(lambda:0.)
    for b in BUDGETS:
        with np.load(CACHE/(sid+'_'+str(b)+'.npz'),allow_pickle=False) as z:
            e=(z['err'][:,:,:3]+z['delta4'][:,:,:3]).astype('d').copy(order='C');ctx=z['ctx'];ix=z['row']
            if not np.array_equal(np.sort(ix),np.arange(len(ix))):raise ValueError("Incomplete")
            def acc(k,sel):
                if np.any(sel):sums[k]+=summary(e[sel])
            acc('all',np.ones(len(ix),dtype=bool));acc('budget/'+str(b),np.ones(len(ix),dtype=bool))
            for k,v in [('install_translation',ctx[:,4]),('install_rotation',ctx[:,5]),('joint_offset',ctx[:,6]),
                        ('support_orientation',ctx[:,1]),('query_load_mass',ctx[:,8]),('query_load_com',ctx[:,9])]:
                for label,sel in [('absent',v<1e-6),('partial',(v>=1e-6)&(v<=1-1e-6)),('complete',v>1-1e-6)]:acc(k+'/'+label,sel)
            for label,sel in [('zero_known',(ctx[:,8]>.999)&(ctx[:,10]<1e-6)),('loaded_known',(ctx[:,8]>.999)&(ctx[:,10]>1e-6)),('unobserved',ctx[:,8]<1e-6)]:acc('query_payload/'+label,sel)
            for label,sel in [('both_absent',(ctx[:,4]<1e-6)&(ctx[:,6]<1e-6)),('both_complete',(ctx[:,4]>.999)&(ctx[:,6]>.999)),('install_only',(ctx[:,4]>.999)&(ctx[:,6]<1e-6)),('joint_only',(ctx[:,4]<1e-6)&(ctx[:,6]>.999))]:acc('translation_joint/'+label,sel)
            a=angle[ix]
            for lo in (0,45,90,135):acc('nominal_q0_orientation_deg/'+str(lo)+'-'+str(lo+45),(a>=lo)&((a<=180+1e-6) if lo==135 else a<lo+45))
    return sid,rb,command_hash,dict(sums)

def summarize(x):
    n=int(x[0]);res={'rows':n}
    for i,k in enumerate(SOURCES):
        res[k+'_vector_rmse_mm']=float(np.sqrt(x[1+i]/n));res[k+'_hit_fraction']=x[5+i]/(3*n)
    res.update(axis_joint_fraction=float(x[9:12].sum()/(3*n)),all12_fraction=float(x[12]/n))
    for i,label in ((13,'install_unknown'),(20,'install_joint')):
        count,negative,sa,sb,saa,sbb,sab=x[i:i+7];m=3*n
        d=(saa-sa*sa/m)*(sbb-sb*sb/m)
        res[label+'_joint_miss_axes']=int(count);res[label+'_opposite_sign_on_joint_misses']=float(negative/count) if count else None
        res[label+'_pearson_signed_axes']=float((sab-sa*sb/m)/np.sqrt(d)) if d>0 else None
    return res

def main():
    ids=scene_ids('development');data=defaultdict(lambda:0.);scenes=defaultdict(int);full=defaultdict(list)
    with ProcessPoolExecutor(max_workers=22) as ex:
        for sid,model,h,rows in ex.map(one,ids):
            full[model,h].append(sid)
            for k,x in rows.items():data[k]+=x;scenes[k]+=1
    stats={k:dict(installations=scenes[k],**summarize(v)) for k,v in sorted(data.items())}
    assert stats['all']['rows']==5194110 and stats['all']['installations']==433
    with (HERE/'development_conditions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,['condition',*stats['all']]);w.writeheader()
        for k,v in stats.items():w.writerow(dict(condition=k,**v))
    out=dict(source='v4 checkpoint 2542e643 on the public-input frozen development paired features',cache_sha256=hashlib.sha256((CACHE.parent.parent/'features_complete.json').read_bytes()).hexdigest(),
             fixed_position_threshold_mm=T,physical_records=865685,robot_models=len(set(k[0] for k in full)),same_model_identical_complete_command_grid_pairs=sum(len(v)*(len(v)-1)//2 for v in full.values()),
             abs_position_vector_rmse='sqrt(mean(||prediction_source-true_source||2^2))',axis_joint='mean of four sources all correct on each individual world axis',
             nominal_q0='world rotation angle of nominal target compared to recorded robot model kinematic zero reference; not an assumed starting record',
             data=stats)
    (HERE/'development_conditions.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print("complete",len(stats),"groups",len(ids),"development installations",flush=True)
if __name__=='__main__':main()

