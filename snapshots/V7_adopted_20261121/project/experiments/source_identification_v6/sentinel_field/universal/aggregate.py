"""Compare named, continuous and strictly held-out-model priors across predeclared budgets/layouts."""
import json,sys,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent))
from report import stat,metrics
NAMES=['v5','named_prior','continuous_prior','strict_heldout_model_prior']
def main():
 design=json.loads((H/'design.json').read_bytes());specs=design['ids'];rows=[];groups=defaultdict(list)
 for i,fid in enumerate(specs):
  with np.load(H/'development'/(fid+'.npz'),allow_pickle=False) as a,np.load(H.parent/'development'/(fid+'.npz'),allow_pickle=False) as b:
   assert str(a['model'])==str(b['robot'])
   groups[str(a['model'])].append(i);pair=np.concatenate((b['stats'],a['stats']),axis=2)
   assert np.all(pair[...,0]==int(a['physical_rows']));rows.append(pair)
 raw=np.stack(rows);s=raw.sum(0);table={}
 for label,d in zip(['spread','paired','both'],[s[0],s[1],s.sum(0)]):
  table[label]={str(b):dict(zip(NAMES,map(stat,ss))) for b,ss in zip([8,16,32,64,128,256,'all'],[*d,d.sum(0)])}
 rng=np.random.default_rng(196317);w=np.zeros((4000,len(specs)),np.int64)
 for ix in groups.values():w[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(w))
 v=raw.sum((1,2));boot=metrics(np.einsum('rs,smi->rmi',w,v));ci={}
 for k in [2,3]:
  ci[NAMES[k]]={}
  for j in [0,1]:
   q=np.quantile(boot[:,k]-boot[:,j],[.025,.975],axis=0).T
   ci[NAMES[k]][NAMES[j]]={'mean_norm':q[:2].tolist(),'vector_RMSE':q[2:4].tolist(),'unknown_by_axis':q[4:10].tolist(),'all4_by_axis':q[10:16].tolist(),'all12':q[16:18].tolist()}
 bymod={name:dict(zip(NAMES,map(stat,v[ix].sum(0)))) for name,ix in groups.items()}
 res={'models':len(groups),'scenes':len(rows),'physical_rows':int(s[0,0,0,0]),'by_layout':table,'paired_intervals':ci,'by_model':bymod,
      'unseen_scope':'Target model excluded from all GP amplitude, mass slope, noise-scale-independent covariance training moments in each fold. The frozen v5 comparator itself knew these robot types in training. No evidence on new families, sensor models or real-world full-information transfers.'}
 (H/'development_results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
 for b,cells in table['both'].items():
  print(b,' | '.join(f"{name}:"+','.join(f"{v:.4f}" for v in [vv['mean_norm_mm_deg'][0],vv['vector_RMSE_mm_deg'][0],100*vv['all12_position_orientation'][0]]) for name,vv in cells.items()))
 print('generic-v5 CI',ci['continuous_prior']['v5']['vector_RMSE'][0],ci['continuous_prior']['v5']['all12'][0])
 print('LORO-v5 CI',ci['strict_heldout_model_prior']['v5']['vector_RMSE'][0],ci['strict_heldout_model_prior']['v5']['all12'][0])
if __name__=='__main__':main()
