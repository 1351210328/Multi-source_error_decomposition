"""Report independent gated comparisons by budget and by actual availability."""
from pathlib import Path
import json,hashlib
from collections import Counter,defaultdict
import numpy as np
from report import stat,metrics
H=Path(__file__).resolve().parent
def summarize(root):
 p=root/'protocol.json';seal=json.loads((root/'complete.json').read_bytes());assert hashlib.sha256(p.read_bytes()).hexdigest()==seal['protocol_sha256']
 settings=json.loads(p.read_bytes());arr=[];groups=defaultdict(list);prof=defaultdict(lambda:np.zeros(3,np.int64))
 for i,spec in enumerate(settings['schedule']):
  f=root/'scenes'/(spec[1]+'.npz')
  if hashlib.sha256(f.read_bytes()).hexdigest()!=seal['images'][i]:raise ValueError('unregistered calibration result')
  with np.load(f,allow_pickle=False) as z:
   a=z['stats'];arr.append(a);groups[str(z['model'])].append(i);prof[str(z['profile'])]+=a[:, :,0,0].sum(0).astype(np.int64)
 a=np.stack(arr);s=a.sum(0);rng=np.random.default_rng(923817)
 boot=np.zeros((4000,len(a)),np.int64)
 for ix in groups.values():boot[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(boot))
 table={}
 for i,k in enumerate(('all','triggered','fallback')):
  bybudget={}
  for b,s0 in zip([*settings['BUDGETS'],'all'],[*s[:,i],s[:,i].sum(0)]):
   d={name:stat(v) for name,v in zip(('v5','field_branch'),s0)} if s0[0,0]>0 else {}
   bybudget[str(b)]=d
  x=a[:,:,i].sum(1);m=metrics(np.einsum('rs,smi->rmi',boot,x));delta=m[:,1]-m[:,0];ci=np.quantile(delta,[.025,.975],axis=0).T
  table[k]={'by_budget':bybudget,'paired_95_interval_mean_norm':ci[:2].tolist(),'paired_95_interval_RMSE':ci[2:4].tolist(),'paired_95_interval_all12':ci[16:18].tolist()}
 alltab=table['all']['by_budget']
 bad={}
 for key,index in [('mean_norm_mm_deg',0),('vector_RMSE_mm_deg',0),('all12_position_orientation',0)]:
  is_hit=key.startswith('all12')
  bad[key]=[b for b in map(str,settings['BUDGETS']) if ((alltab[b]['field_branch'][key][index]<alltab[b]['v5'][key][index]) if is_hit else (alltab[b]['field_branch'][key][index]>alltab[b]['v5'][key][index]))]
 r=dict(calibration_installations=len(a),unique_rows=int(s[0,0,0,0]),profiles_counts_all_triggered_fallback={k:x.tolist() for k,x in prof.items()},
        actual_trigger_rate=s[:,1,0,0].sum()/s[:,0,0,0].sum(),triggering_installations=int((a[:,:,1,0,0].max(1)>0).sum()),
        unfavorable_overall_position_budgets=bad,aggregate=table,protocol_digest=seal['protocol_sha256'])
 (root/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
 for key in table:
  v,n=table[key]['by_budget']['all'].values()
  print(key,'rows',v['query_evaluations'],'mean/RMS/joint12:',*[[(w[vk][0]) for vk in ['mean_norm_mm_deg','vector_RMSE_mm_deg','all12_position_orientation']] for w in [v,n]])
 print('bad',bad)
if __name__=='__main__':
 import argparse
 cli=argparse.ArgumentParser();cli.add_argument('root',type=Path,nargs='?',default=H/'calibration');args=cli.parse_args();summarize(args.root)
