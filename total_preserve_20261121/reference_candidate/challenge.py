"""Preregistered reference-bias challenge. No changes to mechanical parameters or actual joint state."""
import csv,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from . import release
from rebuild_v7_20261121.training.bridge import make_scene,subsets,episode,stable,BUDGETS
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
H=Path(__file__).resolve().parent;G=H.parent/'local_native'
PROFILES=('position_only','scene_hidden','mixed','full','orientation_hidden','load_hidden')
REGIMES=('command_only','common_mode')
def read(p):return json.loads(p.read_bytes())
def init():
    global net
    torch.set_num_threads(1);net=released()

def make_bias(p,reach,sid):
    # A fixed world-coordinate scale/shear in the recorded commanded TCP, plus
    # a smooth world-position nonlinearity. No rigid mounting rotation.
    rng=np.random.default_rng(stable('independent-world-reference-study-v1',sid))
    M=rng.normal(size=(3,3));M=(M+M.T)/2;M/=np.linalg.norm(M)
    A=rng.normal(size=(3,3));A/=np.linalg.norm(A)
    phase=rng.uniform(-np.pi,np.pi,size=3)
    normalized=p/reach
    bias=normalized@M+.18*np.sin(normalized@A*3.+phase)
    # Chosen acquisition scale expresses the spatial variation, rather than the arbitrary world origin.
    bias-=bias.mean(0);desired=rng.uniform(.25,1.5)
    return bias*desired/max(np.sqrt(np.square(bias).sum(1).mean()),1e-12)
def one(rec):
    sid=rec['scene_id'];folder=H/'cases';file=folder/(sid+'.npz')
    if file.exists():return sid
    meta=read(G/'scenes'/(sid+'.json'));robot=read(G/'models'/(rec['model']+'.json'))
    with np.load(G/'arrays'/(sid+'.npz')) as z:a={k:z[k] for k in z.files}
    delta=make_bias(a['target_position_mm'],robot['reach_reference_mm'],sid);pose=a['row_pose'];mass=a['row_mass']
    sz=(len(REGIMES),len(PROFILES),len(BUDGETS),2)
    sse=np.zeros((*sz,4,6));abs_=np.zeros_like(sse);hits=np.zeros_like(sse,dtype=np.int64)
    tot_sse=np.zeros((*sz,2));tot_axis=np.zeros((*sz,6));n=np.zeros(sz[:-1],np.int64);active=np.zeros_like(n)
    for ri,regime in enumerate(REGIMES):
        x=dict(a);x['target_position_mm']=a['target_position_mm']+delta
        if regime=='command_only':
            x['source_position_mm']=a['source_position_mm'].copy();x['source_position_mm'][:,:,3]-=delta[:,None]
        else:
            x['observed_position_mm']=a['observed_position_mm']+delta[pose]
        # Nominal flange and nominal joint geometry still refer to the independent physical CAD channel.
        x['nominal_flange_position_mm']=a['nominal_flange_position_mm'];x['nominal_flange_quat_wxyz']=a['nominal_flange_quat_wxyz']
        sc=make_scene(x,meta,robot)
        with torch.inference_mode():
            for bi,b in enumerate(BUDGETS):
                fs=subsets(sc,b,stable(sid,'local-native-evaluation'))
                for pi,profile in enumerate(PROFILES):
                    ix=(ri,pi,bi)
                    for f,(s,q) in enumerate(fs):
                        pub,true=episode(sc,s,q,profile,stable(sid,'refbias',b,f,profile))
                        before=predict(net,pub);after,d=release.apply(net,pub,before)
                        active[ix]+=int(torch.any(d));n[ix]+=len(q)
                        raw=sc['observation'][q]
                        for mi,o in enumerate((before,after)):
                            err=(o['parts']-true).numpy();ee=o['total'].numpy()-raw
                            hits[ix+(mi,)]+=(np.abs(err)<=np.array([.158004]*3+[.0035938768489664867]*3)).sum(0)
                            sse[ix+(mi,)]+=np.square(err).sum(0);abs_[ix+(mi,)]+=np.abs(err).sum(0)
                            tot_axis[ix+(mi,)]+=np.abs(ee).sum(0);tot_sse[ix+(mi,)]+=np.square(ee.reshape(-1,2,3)).sum((0,2))
    tmp=file.with_suffix('.tmp.npz');np.savez_compressed(tmp,hits=hits,sse=sse,abs=abs_,tot_sse=tot_sse,tot_axis=tot_axis,n=n,active=active,bias_rms=np.sqrt((delta**2).sum(1).mean()));tmp.replace(file)
    return sid
def aggregate(spec):
    out=[]
    for role in ('development','test'):
        docs=[r for r in spec if r['role']==role]
        vals={}
        for r in docs:
            with np.load(H/'cases'/(r['scene_id']+'.npz')) as z:
                for k in ('hits','sse','abs','tot_sse','tot_axis','n','active'):
                    if k not in vals:vals[k]=z[k].copy()
                    else:vals[k]+=z[k]
        for ri,reg in enumerate(REGIMES):
            for pi,profile in [('all',None),*enumerate(PROFILES)]:
                sel=np.arange(len(PROFILES)) if pi=='all' else [pi]
                for bi,b in [('all',None),*enumerate(BUDGETS)]:
                    bs=np.arange(len(BUDGETS)) if bi=='all' else [bi]
                    def take(k):return vals[k][ri,sel][:,bs].sum((0,1))
                    n=int(take('n'));hit=take('hits')/n;ma=take('abs')/n;rms=np.sqrt(take('sse')/n);t=take('tot_sse')/n
                    for mi,model in enumerate(('baseline','reference')):
                        out.append(dict(role=role,regime=reg,profile=profile or 'all',budget=b or 'all',version=model,n=n,active_folds=int(take('active')),folds=len(docs)*len(sel)*len(bs)*2,total_xyz_mae=float(take('tot_axis')[mi,:3].sum()/(3*n)),total_xyz_rms=float(np.sqrt(t[mi,0])),pooled_xyz_hit=float(hit[mi,:,:3].mean()),source_hits=hit[mi].tolist(),source_mae=ma[mi].tolist(),source_rms=rms[mi].tolist()))
    (H/'challenge_scores.json').write_text(json.dumps(out)+'\n')
    with (H/'challenge_summary.csv').open('w',newline='') as f:
        fields=['role','regime','profile','budget','version','n','active_folds','folds','total_xyz_mae','total_xyz_rms','pooled_xyz_hit','unknown_xyz_hit','unknown_xyz_mae','unknown_xyz_vector_rms']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in out:
            w.writerow({**{k:r[k] for k in fields if k in r},'unknown_xyz_hit':np.mean(r['source_hits'][3][:3]),'unknown_xyz_mae':np.mean(r['source_mae'][3][:3]),'unknown_xyz_vector_rms':np.linalg.norm(r['source_rms'][3][:3])})
if __name__=='__main__':
    (H/'cases').mkdir(exist_ok=True)
    spec=list(map(json.loads,(G/'plan.jsonl').read_text().splitlines()))
    for role in ('development','test'):
        with ProcessPoolExecutor(12,initializer=init) as pool:
            list(pool.map(one,[r for r in spec if r['role']==role]))
        print(role,'complete',flush=True)
    aggregate(spec)

