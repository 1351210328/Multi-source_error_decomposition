"""Verify public-only single/batch equivalence, query closure, rotation sign invariance and full-information gate."""
import copy, hashlib, json, sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parents[2]))
from experiments.source_identification_v6.sentinel_field.predict_field import predict_public
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world,scene_ids
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def vector(pair):
 return np.r_[pair['position_mean_mm'],pair['orientation_rotvec_deg']]
def main():
 s=open_world(scene_ids('development')[0],'development');checks=[]
 for n in [8,32,256]:
  e=episodes(s,n,21573,'full','spread')[0];p=e.task(e.query_rows[:7])['inputs']
  out=predict_public(p);one=predict_public(dict(p,query=[p['query'][4]]))
  neg=copy.deepcopy(p);ori=neg['query'][4]['target_pose']['orientation_wxyz'];neg['query'][4]['target_pose']['orientation_wxyz']=[-v for v in ori]
  flip=predict_public(neg)
  q=out['query'][4]
  isolated=np.max(np.abs(vector(q['total'])-vector(one['query'][0]['total'])))
  rot=np.max(np.abs(vector(q['total'])-vector(flip['query'][4]['total'])))
  closure=max(np.abs(sum(vector(v) for v in row['contributions'].values())-vector(row['total'])).max() for row in out['query'])
  assert max(isolated,rot,closure)<1e-8 and out['output_frame']=='world'
  checks.append(dict(support=n,independent_batch_max_delta=float(isolated),quaternion_sign_max_delta=float(rot),closure=float(closure)))
 bad=copy.deepcopy(p);bad['scene']['joint_compliance_rad_per_nm']={'value':None,'observed_mask':0}
 try:
  predict_public(bad)
 except ValueError:pass
 else:raise ValueError('Missing compliance must be handled by the separate incomplete-input model')
 result=dict(status='passed',checks=checks,missing_mechanical_inputs_rejected=True,files={k:sha(H/k) for k in ['field.py','predict_field.py','priors.json','design.json']})
 (H/'public_check.json').write_text(json.dumps(result,indent=2)+'\n')
 print(checks)
if __name__=='__main__':main()
