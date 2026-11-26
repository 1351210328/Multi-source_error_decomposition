from pathlib import Path
import hashlib,json
from collections import defaultdict
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parents[2];M=ROOT/'experiments/source_identification_v6/mechanics';gate=json.loads((M/'load_gate/public_masks.json').read_bytes())
threshold=.158004
summary=defaultdict(lambda:np.zeros(5))
for f in (M/'cache/development').glob('*.npz'):
 with np.load(f,allow_pickle=False) as z:
  sid=str(z['scene']);ix=z['id'];e=z['err'].copy();p=str(z['profile']);offset=0
  for on,n,digest in gate[sid]:
   sl=slice(offset,offset+n)
   if hashlib.sha256(ix[sl].tobytes()).hexdigest()!=digest:raise ValueError(sid)
   if on:
    dx=.5*z['bank'][sl,2,:,1];e[sl,2]+=dx;e[sl,3]-=dx
   offset+=n
  summary[p]+=np.r_[len(ix), (np.abs(e)<=threshold).mean(2).sum(0)]
doc={k:{'query_budget_evaluations':int(s[0]),'install_joint_payload_unknown':(s[1:]/s[0]).tolist(),'pooled_hit':float(np.mean(s[1:]/s[0]))} for k,s in summary.items()}
(H/'development_strata.json').write_text(json.dumps(doc,indent=2)+'\n');print(doc)
