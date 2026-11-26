"""Evaluate the sealed field and visibility gate against v5 on the independent standard calibration split."""
import hashlib,json,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from evaluate import H,ROOT,V5,TFILE,score,sha,episodes,open_world,BUDGETS
from generic_gate import support_context,proposal,replace_position
OUT=Path(__file__).resolve().parent
from experiments.world_sources_v4.model.collect import schedule
from inference.predict import FrozenScenePredictor
BASE=ROOT/'experiments/fixed_tolerance_v5/bounds/calibration_candidate'
SEED=325483
GATE=['all','triggered','fallback']
def init():
    global MODEL
    torch.set_num_threads(1)
    MODEL=FrozenScenePredictor(V5).model.eval()
def cached_score(r,source):
    norm=np.linalg.norm(r.reshape(-1,2,3),axis=2)
    threshold=json.loads(TFILE.read_bytes());t=np.repeat([threshold['position_threshold_mm'],threshold['orientation_threshold_deg']],3)
    hit=source<=t;same=hit.all(1)
    return np.r_[len(r),norm.sum(0),(norm**2).sum(0),hit[:,3,:].sum(0),same.sum(0),
                 same.reshape(-1,2,3).all(2).sum(0),hit[:,3,:].reshape(-1,2,3).all(2).sum(0)]
def run(spec):
    role,fid,_,profile,layout=spec
    if role!='calibration':raise ValueError(role)
    dst=OUT/'calibration'/('scenes')/(fid+'.npz')
    if dst.exists():return
    p=BASE/'scenes'/dst.name
    with np.load(p,allow_pickle=False) as z:r=z['residual'];source=z['source_abs'];folds=list(z['fold_digests'])
    sc=open_world(fid,'calibration')
    out=np.zeros((6,3,2,21));ds=[];worst=0.
    for k,b in enumerate(BUDGETS):
        seen=np.zeros(sc.n_rows,np.uint8)
        for ep in episodes(sc,b,SEED,profile=profile,layout=layout):
            ds.append(ep.plan_digest);ix=ep.query_rows;seen[ix]+=1;pub=ep.context()['inputs']
            ctx=support_context(pub)
            if ctx is None:
                base=cached_score(r[k,ix],source[k,ix]);out[k,0]+=base;out[k,2]+=base
                continue
            allpub=ep.task(ix)['inputs'];ok,guess=proposal(allpub,ctx)
            if (~ok).any():
                base=cached_score(r[k,ix[~ok]],source[k,ix[~ok]]);out[k,0]+=base;out[k,2]+=base
            if not ok.any():continue
            ords=np.flatnonzero(ok)
            with torch.inference_mode():
                cache=MODEL.condition(pub)
                for off in range(0,len(ords),384):
                    sub=ords[off:off+384];j=ix[sub];actual=MODEL(ep.task(j)['inputs'],support_cache=cache)
                    oldt,oldp=actual['total'].double().numpy(),actual['parts'].double().numpy()
                    tr=ep.numeric(j)[1];mean=np.column_stack((tr['total_position_mean_mm'],tr['total_orientation_rotvec_deg']))
                    truth=np.concatenate((tr['source_position_mean_mm'],tr['source_orientation_rotvec_deg']),axis=-1)
                    if not np.array_equal(oldt-mean,r[k,j]) or not np.allclose(np.abs(oldp-truth),source[k,j],atol=2e-6,rtol=1e-7):
                        raise ValueError('Baseline differs on identical physical rows')
                    t,parts=replace_position(oldt,oldp,np.ones(len(j),bool),guess[off:off+len(j)])
                    if not np.array_equal(t[:,3:],oldt[:,3:]) or not np.array_equal(parts[:,:3,:],oldp[:,:3,:]) or not np.array_equal(parts[:,:,3:],oldp[:,:,3:]):
                        raise ValueError('Output changed outside the eligible unknown and total position')
                    worst=max(worst,float(np.abs(parts.sum(1)-t).max()))
                    pair=np.stack([cached_score(r[k,j],source[k,j]),score(t,parts,mean,truth)])
                    out[k,0]+=pair;out[k,1]+=pair
        if not np.all(seen==1) or not np.all(out[k,0,:,0]==sc.n_rows):raise ValueError('row coverage differs')
    if ds!=folds or worst>5e-5:raise ValueError('frozen fold or source closure mismatch')
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as fp:np.savez(fp,stats=out,model=sc.model,profile=profile,layout=layout,worst=worst)
    os.replace(tmp,dst)
def main():
    specs=schedule('calibration');out=OUT/'calibration';(out/'scenes').mkdir(parents=True,exist_ok=True)
    assert len(specs)==427
    import generic_gate
    reg={'scope':'independent synthetic standard calibration, no selection','BUDGETS':list(BUDGETS),'seed':SEED,'active':'if all four scene mechanical fields, all support masses/COMs, and an individual query mass/COM are observed',
         'fallback':'frozen v5 on incomplete inputs or a zero positive-scale proxy; no model name used by the new field','new_weight_selection':False,
         'files':{f.name:sha(f) for f in [OUT/'gp.py',OUT/'train_prior.py',OUT/'continuous_priors.json',OUT/'design.json',H/'predict_field.py',OUT/'generic_gate.py',Path(__file__),V5,TFILE,BASE/'complete.json']},
         'schedule':specs}
    p=out/'protocol.json';blob=json.dumps(reg,indent=2)+'\n'
    if p.exists() and p.read_text()!=blob:raise ValueError('Calibration protocol changed')
    p.write_text(blob)
    with ProcessPoolExecutor(22,initializer=init) as pool:
        for n,_ in enumerate(pool.map(run,specs),1):
            if n%30==0:print(n,flush=True)
    (out/'complete.json').write_text(json.dumps({'scene_count':len(specs),'images':[sha(out/'scenes'/(s[1]+'.npz')) for s in specs],'protocol_sha256':sha(p)},indent=2)+'\n')
if __name__=='__main__':main()
