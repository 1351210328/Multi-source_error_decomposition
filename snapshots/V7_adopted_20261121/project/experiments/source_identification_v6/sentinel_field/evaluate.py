"""Fixed research comparison, complete data only. Query labels are used by score() after predictions."""
import argparse,hashlib,json,os,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent;ROOT=H.parents[2];sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.budgets.world_budget import BUDGETS,episodes,open_world,scene_ids
from experiments.source_identification_v6.sentinel.mechanics import predict as physics
from inference.predict import FrozenScenePredictor
from field import fit_predict
V5=ROOT/'experiments/fixed_tolerance_v5/model/constrained/best.pt'
TFILE=ROOT/'experiments/fixed_tolerance_v5/threshold/locked_thresholds.json'
T=json.loads(TFILE.read_bytes());tau=np.repeat([T['position_threshold_mm'],T['orientation_threshold_deg']],3)
NAMES=['v5_frozen','bounded_continuous_field']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init():
 global NET
 torch.set_num_threads(1)
 if sha(V5)!='02acdc65f2ae4159c344d990e52c87d4f4898c6578dbff0eb64cedb6af67043a':raise ValueError('unexpected frozen v5')
 NET=FrozenScenePredictor(V5).model.eval()
def score(tot,parts,mean,truth):
 err=tot-mean
 norm=np.linalg.norm(err.reshape(-1,2,3),axis=2)
 diff=np.abs(parts-truth);hit=diff<=tau
 same=hit.all(1)
 return np.r_[len(mean),norm.sum(0),np.square(norm).sum(0),hit[:,3,:].sum(0),same.sum(0),same.reshape(-1,2,3).all(2).sum(0),hit[:,3,:].reshape(-1,2,3).all(2).sum(0)]
def evaluate(fid):
 dst=H/'development'/(fid+'.npz')
 if dst.exists():return
 s=open_world(fid,'development');n=s.n_rows
 known=np.zeros((n,3,6));positions=np.zeros((n,3));orient=np.zeros((n,4));mass=np.zeros(n)
 # Deduplicate physical commands before evaluating physics; duplicates only share public commands.
 for ep in episodes(s,8,21573,profile='full',layout='spread'):
  ix=ep.query_rows;pub=ep.task(ix)['inputs'];rows=pub['query']
  scene=pub['scene'];robot=scene['robot_nominal'];rated=robot['rated_payload_kg'];reach=robot['reach_reference_mm']
  positions[ix]=[np.asarray(r['target_pose']['position_mm'])/reach for r in rows];orient[ix]=[r['target_pose']['orientation_wxyz'] for r in rows]
  mass[ix]=[pub['load_groups'][r['load_group']]['mass_kg']['value']/rated for r in rows]
  _,representative,inv=np.unique(np.c_[np.array([r['command_joint_deg'] for r in rows]),positions[ix],orient[ix],mass[ix]],axis=0,return_index=True,return_inverse=True)
  known[ix]=physics(dict(pub,query=[rows[k] for k in representative]))[0][inv]
 result=np.zeros((2,6,2,21))
 for j,lay in enumerate(('spread','paired')):
  for b,budget in enumerate(BUDGETS):
   seen=np.zeros(n,np.uint8)
   for ep in episodes(s,budget,21573,profile='full',layout=lay):
    c=ep.context()['inputs'];si=ep.support_rows;qi=ep.query_rows
    obs=np.array([r['total_position_error_mm'] for r in c['support']]);ys=obs-known[si,:,:3].sum(1)
    unknown=fit_predict(c['scene'],positions[si],orient[si],mass[si],ys,positions[qi],orient[qi],mass[qi])
    predicted_parts=np.concatenate((known[qi],np.concatenate((unknown,np.zeros_like(unknown)),axis=1)[:,None]),axis=1)
    with torch.inference_mode():
     ctx=NET.condition(c)
     for start in range(0,len(qi),384):
      ix=qi[start:start+384];pub=ep.task(ix)['inputs'];res=NET(pub,support_cache=ctx)
      comp=predicted_parts[start:start+len(ix)]
      true=ep.numeric(ix)[1]
      mean=np.column_stack((true['total_position_mean_mm'],true['total_orientation_rotvec_deg']))
      truth=np.concatenate((true['source_position_mean_mm'],true['source_orientation_rotvec_deg']),axis=2)
      result[j,b,0]+=score(res['total'].double().numpy(),res['parts'].double().numpy(),mean,truth)
      result[j,b,1]+=score(comp.sum(1),comp,mean,truth)
      seen[ix]+=1
   if not np.all(seen==1):raise ValueError('query coverage error')
 tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:np.savez(f,stats=result,robot=s.model,physical_rows=n)
 os.replace(tmp,dst)
def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=24);args=p.parse_args()
 ids=sorted(scene_ids('development'))
 (H/'development').mkdir(exist_ok=True)
 settings={'development_ids':ids,'train_priors_sha':sha(H/'priors.json'),'model_sha':sha(H/'field.py'),'scoring_sha':sha(Path(__file__)),'threshold_sha':sha(TFILE),
  'physical_reference_sha':sha(H.parent/'sentinel/mechanics.py'),'v5_sha':sha(V5),'seed':21573,'budgets':list(BUDGETS),'layouts':['spread','paired'],'profile':'full',
  'use':'fixed exploratory full-mechanical-information branch; no deployment change; held-out development installations; compare mean total residual norm, RMS and hit rates.'}
 dst=H/'design.json'
 if dst.exists() and json.loads(dst.read_bytes())!=settings:raise ValueError('Frozen research comparison differs')
 dst.write_text(json.dumps(settings,indent=2)+'\n')
 with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool:
  for i,_ in enumerate(pool.map(evaluate,ids),1):
   if i%30==0:print(i,flush=True)
 print('finished',len(ids),flush=True)
if __name__=='__main__':main()
