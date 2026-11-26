"""Aggregate full-info development metrics and paired installation-level intervals."""
import json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
H=Path(__file__).resolve().parent
def metrics(x):
 n=x[...,0,None];z=x[...,1:]/n
 return np.concatenate((z[...,:2],np.sqrt(z[...,2:4]),z[...,4:]),axis=-1)
def stat(x):
 m=metrics(x)
 return dict(query_evaluations=int(x[0]),mean_norm_mm_deg=m[:2].tolist(),vector_RMSE_mm_deg=m[2:4].tolist(),
             unknown_by_axis=m[4:10].tolist(),four_sources_on_same_axis=m[10:16].tolist(),
             all12_position_orientation=m[16:18].tolist(),unknown_three_axis_position_orientation=m[18:20].tolist())
def main():
 design=json.loads((H/'design.json').read_bytes());ids=design['development_ids'];rows=[];mods=[]
 for sid in ids:
  with np.load(H/'development'/(sid+'.npz'),allow_pickle=False) as z:
   rows.append(z['stats']);mods.append(str(z['robot']))
   if not np.all(rows[-1][...,0]==int(z['physical_rows'])):raise ValueError('Incomplete coverage')
 a=np.stack(rows);s=a.sum(0)
 def pair(x):return {name:stat(z) for name,z in zip(('v5','bounded_field'),x)}
 table={}
 for name,x in (('spread',s[0]),('paired',s[1]),('both',s.sum(0))):
  table[name]={str(b):pair(x[i]) for i,b in enumerate(design['budgets'])}
  table[name]['all']=pair(x.sum(0))
 grouped=defaultdict(list)
 for i,m in enumerate(mods):grouped[m].append(i)
 rng=np.random.default_rng(891637);bl=np.zeros((4000,len(ids)),dtype=np.int64)
 for ix in grouped.values():
  n=len(ix);bl[:,ix]=rng.multinomial(n,np.full(n,1/n),size=len(bl))
 combined=a.sum((1,2));bw=np.einsum('rs,smi->rmi',bl,combined)
 mm=metrics(bw);change=mm[:,1]-mm[:,0]
 ci=np.quantile(change,[.025,.975],axis=0).T.tolist()
 res=dict(design_sha256=hashlib.sha256((H/'design.json').read_bytes()).hexdigest(),installations=len(ids),models=len(grouped),
          unique_rows=int(a[:,0,0,0,0].sum()),aggregate=table,paired_95pct_interval_bounded_minus_v5=dict(mean_norm=ci[:2],
          vector_RMSE=ci[2:4],unknown_by_axis=ci[4:10],four_sources_same_axis=ci[10:16],all12=ci[16:18]),bootstrap='4000 resamples of whole installations stratified by robot model; all supports/layouts of a selected installation stay together')
 (H/'development_result.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
 print(res['installations'],res['unique_rows'],json.dumps(table['both']['all']),json.dumps(res['paired_95pct_interval_bounded_minus_v5']),flush=True)
if __name__=='__main__':main()
