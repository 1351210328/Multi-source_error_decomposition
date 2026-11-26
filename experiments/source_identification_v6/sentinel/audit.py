"""Independent all-development check. Targets enter only the evaluator."""
import hashlib,json,os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes,scene_ids
from inference.predict import FrozenScenePredictor
from mechanics import predict
WEIGHTS=ROOT/'experiments/fixed_tolerance_v5/model/constrained/best.pt'
DIGEST='02acdc65f2ae4159c344d990e52c87d4f4898c6578dbff0eb64cedb6af67043a'
SOURCES=['installation','joint','payload','unknown']
BUDGET=32
SEED=21573
TFILE=ROOT/'experiments/fixed_tolerance_v5/threshold/locked_thresholds.json'
TD=json.loads(TFILE.read_bytes()); T=np.repeat([TD['position_threshold_mm'],TD['orientation_threshold_deg']],3)
METHODS=['physical_closed_against_frozen_total','v5_current']
EXTRA=['frozen_total_residual','physical_known_error_sum','v5_known_error_sum','analytic_minus_v5_by_source_sum','pure_install_minus_joint_Shapley_target','unknown_truth']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init():
 global MODEL
 torch.set_num_threads(1)
 if digest(WEIGHTS)!=DIGEST:raise ValueError('v5 frozen checkpoint changed')
 MODEL=FrozenScenePredictor(WEIGHTS).model.eval()
def run(fid):
 dst=HERE/'scenes'/(fid+'.npz')
 if dst.exists():return
 sc=open_world(fid,expected_split='development')
 n=0;sse=np.zeros((2,4,6));mx=np.zeros_like(sse); mechanism_diff_sse=np.zeros((3,6));extra=np.zeros((len(EXTRA),6));cross=np.zeros((2,6))
 er_sum=np.zeros((3,6));total_sum=np.zeros(6);exact=np.zeros((2,4,6),dtype=np.int64)
 hard=np.zeros((2,6),dtype=np.int64);joint=np.zeros((2,2),dtype=np.int64);cap=np.zeros(2,dtype=np.int64);eq=0;coverage=np.zeros(sc.n_rows,np.uint8)
 with torch.inference_mode():
  for ep in episodes(sc,BUDGET,SEED,profile='full',layout='spread'):
   ctx=MODEL.condition(ep.context()['inputs'])
   for start in range(0,len(ep.query_rows),256):
    ix=ep.query_rows[start:start+256];pub=ep.task(ix)['inputs']
    known,isolated,eps=predict(pub)
    out=MODEL(pub,support_cache=ctx);net=out['parts'].double().numpy();tot=out['total'].double().numpy()
    supervision=ep.numeric(ix)[1]
    truth=np.concatenate((supervision['source_position_mean_mm'],supervision['source_orientation_rotvec_deg']),axis=-1)
    y=np.column_stack((supervision['total_position_mean_mm'],supervision['total_orientation_rotvec_deg']))
    te=tot-y; pu=tot-known.sum(1)
    predictions=np.stack((np.concatenate((known,pu[:,None]),axis=1),net))
    error=predictions-truth;se=error[:,:,:3].sum(2)
    sse+=(error**2).sum(1);mx=np.maximum(mx,np.abs(error).max(1))
    for k in range(2):
     if not np.allclose(te-se[k],error[k,:,3],atol=3e-5,rtol=1e-8):raise ValueError('Closure identity failed')
    # covariance of residuals of U vs frozen total, separately for independent and current estimates
    cross+=(error[:,:,3]*te).sum(1)
    er_sum[:2]+=error[:,:,3].sum(1);total_sum+=te.sum(0)
    raw=[te,se[0],se[1],known.sum(1)-net[:,:3].sum(1),isolated-truth[:,0],truth[:,3]]
    extra+=np.square(raw).sum(1);mechanism_diff_sse+=np.square(known-net[:,:3]).sum(0)
    hits=np.abs(error)<=T
    exact+=hits.sum(1);same=hits.all(2);hard+=same.sum(1)
    joint+=same.reshape(2,len(ix),2,3).all(3).sum(1);cap+=(np.abs(te)<=4*T).reshape(len(ix),2,3).all(2).sum(0)
    coverage[ix]+=1;n+=len(ix);eq=max(eq,eps)
 if n!=sc.n_rows or not (coverage==1).all():raise ValueError('Coverage failed')
 tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:
  np.savez(f,n=n,sse=sse,max_abs=mx,extra=extra,cross=cross,unknown_sum=er_sum[:2],total_sum=total_sum,
           mechanism_diff_sse=mechanism_diff_sse,individual_hits=exact,same_axis=hard,joint12=joint,upper=cap,eq=eq,model=sc.model)
 os.replace(tmp,dst)
def main():
 ids=list(scene_ids('development'))
 if len(ids)!=433:raise ValueError('Invalid dev cohort')
 (HERE/'scenes').mkdir(exist_ok=True)
 protocol={'code_hashes':{p.name:digest(p) for p in (Path(__file__),HERE/'mechanics.py')},'v5_checkpoint_sha256':DIGEST,
     'threshold_sha256':digest(TFILE),'physical_ids':ids,'domain':'standard world development','support':BUDGET,'partition_seed':SEED,
     'layout':'spread','profile':'full','use':'mechanism check; no fitting, no calibration/test/real observations'}
 (HERE/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 with ProcessPoolExecutor(max_workers=20,initializer=init) as pool:
  for i,_ in enumerate(pool.map(run,ids),1):
   if i%40==0:print(i,flush=True)
 store={}
 for fid in ids:
  with np.load(HERE/'scenes'/(fid+'.npz'),allow_pickle=False) as z:
   for k in z.files:store.setdefault(k,[]).append(z[k])
 data={k:np.stack(v) for k,v in store.items()};n=int(data['n'].sum());r={}
 for i,name in enumerate(METHODS):
  ss=data['sse'][:,i].sum(0);r[name]={'position_vector_RMSE_mm':np.sqrt(ss[:,:3].sum(1)/n).tolist(),
    'rotation_vector_RMSE_deg':np.sqrt(ss[:,3:].sum(1)/n).tolist(),'max_component_error':data['max_abs'][:,i].max(0).tolist(),
    'same_axis_hit':(data['same_axis'][:,i].sum(0)/n).tolist(),'all12_hit':(data['joint12'][:,i].sum(0)/n).tolist(),
    'single_hits':(data['individual_hits'][:,i].sum(0)/n).tolist()}
  uvar=ss[3]-(data['unknown_sum'][:,i].sum(0)**2)/n
  tvar=data['extra'][:,0].sum(0)-(data['total_sum'].sum(0)**2)/n
  cov=data['cross'][:,i].sum(0)-data['unknown_sum'][:,i].sum(0)*data['total_sum'].sum(0)/n
  r[name]['corr_unknown_error_vs_total_by_axis']=(cov/np.sqrt(uvar*tvar)).tolist()
 extra=np.sqrt(data['extra'].sum(0).reshape(len(EXTRA),2,3).sum(2)/n)
 diff=np.sqrt(data['mechanism_diff_sse'].sum(0).reshape(3,2,3).sum(2)/n)
 rec={'development_scenes':len(ids),'robot_models':len(set(data['model'])),'physical_rows_at_32_records':n,'source_order':SOURCES,'methods':r,
      'position_mm_and_orientation_deg_RMSE':dict(zip(EXTRA,extra.tolist())),'mechanical_RMSE_difference_analytic_vs_net':diff.tolist(),
      'max_final_static_angle_update_rad':float(data['eq'].max()),'upper_12_rate_fixed_total':(data['upper'].sum(0)/n).tolist(),
      'protocol_sha256':digest(HERE/'protocol.json')}
 (HERE/'results.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
 print('Finished',len(ids),n,flush=True)
if __name__=='__main__':main()
