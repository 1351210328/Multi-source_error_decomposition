"""Compare continuous generic and leave-one-asset-family-member-out priors on identical held-out queries."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
import evaluate as common
import hashlib,json,os
import numpy as np
import gp
NAMES=['continuous_pooled_3013','strict_leave_target_robot_model_out']
def run(fid):
 dst=H/'development'/(fid+'.npz')
 if dst.exists():return
 s=common.open_world(fid,'development');n=s.n_rows
 known=np.empty((n,3,6));positions=np.empty((n,3));ori=np.empty((n,4));mass=np.empty(n)
 for ep in common.episodes(s,8,21573,'full','spread'):
  ix=ep.query_rows;pub=ep.task(ix)['inputs'];qr=pub['query'];scene=pub['scene'];g=pub['load_groups'];r=scene['robot_nominal']
  positions[ix]=np.array([x['target_pose']['position_mm'] for x in qr])/r['reach_reference_mm']
  ori[ix]=np.array([x['target_pose']['orientation_wxyz'] for x in qr])
  mass[ix]=np.array([g[x['load_group']]['mass_kg']['value'] for x in qr])/r['rated_payload_kg']
  _,row,rev=np.unique(np.c_[np.array([x['command_joint_deg'] for x in qr]),positions[ix],ori[ix],mass[ix]],axis=0,return_index=True,return_inverse=True)
  known[ix]=common.physics(dict(pub,query=[qr[k] for k in row]))[0][rev]
 out=np.zeros((2,6,2,21))
 # The fold identifier is exclusively an evaluator operation that picks which training rows must be excluded.
 priors=[gp.PRIORS['deployed_prior'],gp.PRIORS['heldout_model_training_folds'][s.model]]
 for a,layout in enumerate(('spread','paired')):
  for k,b in enumerate(common.BUDGETS):
   seen=np.zeros(n,np.uint8)
   for ep in common.episodes(s,b,21573,'full',layout):
    c=ep.context()['inputs'];si=ep.support_rows;qi=ep.query_rows
    residual=np.array([row['total_position_error_mm'] for row in c['support']])-known[si,:,:3].sum(1)
    # Deliberately omit robot_model from both predictor calls.
    scene=dict(c['scene'],robot_nominal={key:v for key,v in c['scene']['robot_nominal'].items() if key!='robot_model'})
    qs=[]
    for prior in priors:
     est=gp.fit_predict(scene,positions[si],ori[si],mass[si],residual,positions[qi],ori[qi],mass[qi],prior)
     qs.append(np.concatenate((known[qi],np.c_[est,np.zeros_like(est)][:,None]),axis=1))
    y=ep.numeric(qi)[1];mean=np.c_[y['total_position_mean_mm'],y['total_orientation_rotvec_deg']]
    truth=np.concatenate((y['source_position_mean_mm'],y['source_orientation_rotvec_deg']),axis=2)
    for j,parts in enumerate(qs):out[a,k,j]+=common.score(parts.sum(1),parts,mean,truth)
    seen[qi]+=1
   assert np.all(seen==1)
 tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
 with tmp.open('wb') as f:np.savez(f,stats=out,model=s.model,physical_rows=n)
 os.replace(tmp,dst)
def main():
 ids=sorted(common.scene_ids('development'));(H/'development').mkdir(exist_ok=True)
 d={'ids':ids,'model_modes':NAMES,'method_sha':common.sha(H/'gp.py'),'all_priors_sha':common.sha(H/'continuous_priors.json'),
    'scorer_sha':common.sha(Path(__file__)),'matched_original_eval':common.sha(H.parent/'design.json'),'meta_train_selection':'analytical estimation only on standard train installations; no tuning on calibration',
    'visible_formula':'three continuous numeric predictors and shared 4 coefficients; robot identifier deliberately removed from test calls',
    'leave_one_model_out':'for each of 43 assessed robot types both covariance and amplitude priors exclude every training installation of that type; shared mechanical formulas; v5 comparator was pretrained on all 43'}
 p=H/'design.json';blob=json.dumps(d,indent=2)+'\n'
 if p.exists() and p.read_text()!=blob:raise ValueError('generic lock changed')
 p.write_text(blob)
 with ProcessPoolExecutor(24) as pool:
  for n,_ in enumerate(pool.map(run,ids),1):
   if n%30==0:print(n,flush=True)
 print('done',len(ids))
if __name__=='__main__':main()
