"""Offline feasibility of changing the total. No predictions or checkpoints are altered."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
DEV=ROOT/'experiments/fixed_tolerance_v5/threshold'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 t=json.loads((DEV/'locked_thresholds.json').read_bytes());budgets=(8,16,32,64,128,256)
 index=DEV/'cache_manifest.csv'
 if sha(index)!=t['cached_rows_manifest_sha256']:raise ValueError('Unverified development residuals')
 with index.open() as f:rows=list(csv.DictReader(f))
 if len(rows)!=433:raise ValueError('Unexpected development cohort')
 levels=np.array([t['position_threshold_mm'],t['orientation_threshold_deg']])
 # Each case stores squared norms before/after projection, squared and Euclidean distances moved, and failed queries.
 sm=np.zeros((2,6,2,5));n=0
 for record in rows:
  p=DEV/'scenes'/(record['physical_id']+'.npz')
  if sha(p)!=record['residual_cache_sha256']:raise ValueError('Cache changed')
  with np.load(p,allow_pickle=False) as z:
   residual=np.abs(z['residual']).reshape(6,-1,2,3)
  n+=residual.shape[1]
  for i,factor in enumerate((4,1)):
   cap=(factor*levels)[:,None]
   projected=np.minimum(residual,cap)
   movement=np.maximum(residual-cap,0)
   sq=np.square(movement).sum(3)
   stats=[np.square(residual).sum(3),np.square(projected).sum(3),sq,np.sqrt(sq),(movement>0).any(3)]
   for j,a in enumerate(stats):sm[i,:,:,j]+=a.sum(1)
 def metrics(a,den):
  frac=a[:,4]/den
  return {'evaluations':den,'feasible_fraction':(1-frac).tolist(),'fraction_requiring_total_change':frac.tolist(),
          'unmodified_vector_RMSE':np.sqrt(a[:,0]/den).tolist(),'oracle_box_projected_vector_RMSE':np.sqrt(a[:,1]/den).tolist(),
          'minimal_vector_change_RMS_all':np.sqrt(a[:,2]/den).tolist(),'minimal_vector_change_mean_all':(a[:,3]/den).tolist(),
          'minimal_vector_change_mean_among_infeasible':(a[:,3]/a[:,4]).tolist()}
 result={'kind':'development diagnostic using synthetic truths only; projection is not a deployment predictor',
         'threshold_sha256':sha(DEV/'locked_thresholds.json'),'physical_rows':n,'scenes':len(rows),
         'domain_order':['position mm','rotation vector deg'],'axis_tolerances':levels.tolist(),
         'pointwise_Linf_necessary_for_12_simultaneously':(4*levels).tolist(),
         'pointwise_L2_necessary_for_12_simultaneously':(4*np.sqrt(3)*levels).tolist(),
         'pointwise_L2_sufficient_for_total_residual_box_only':(4*levels).tolist(),
         'no_worse_scalar_RMSE_only_allows_perfect_oracle_global_ceiling':1.0,
         'derivation':'For a fixed total residual r, the conditional oracle existence for all 12 is ||r||_infinity <= 4t. If total may change, the smallest Euclidean change allowing this is ||(|r|-4t)_+||_2. Clipping each residual coordinate to [-4t,4t] cannot worsen any row total norm. Splitting the clipped residual equally among four errors attains the oracle bound given truth. If all three known mechanics errors are exactly zero, apply the same calculation with t (one free remaining source).'}
 for i,name in enumerate(('arbitrary_four_sources','exact_three_mechanical_sources')):
  result[name]={'by_budget':{str(b):metrics(sm[i,k],n) for k,b in enumerate(budgets)},
                'all_budgets':metrics(sm[i].sum(0),n*len(budgets))}
 (HERE/'total_flexibility_bounds.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print('pointwise',result['pointwise_Linf_necessary_for_12_simultaneously'],result['pointwise_L2_necessary_for_12_simultaneously'])
 print(result['arbitrary_four_sources']['all_budgets']);print(result['exact_three_mechanical_sources']['all_budgets'])
if __name__=='__main__':main()
