"""Train a public-parameter correction with simulator-only mechanical supervision. Validation is installation-disjoint within training."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from torch.nn import functional as F
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent))
import collect as c
import teacher

def main():
 torch.set_num_threads(1);torch.manual_seed(77397);np.random.seed(77397)
 files=sorted((H/'train_samples').glob('*.npz'))
 if len(files)!=3013:raise ValueError('Incomplete training population')
 data={k:[] for k in ('f','q','y','mask','valid')}
 for p in files:
  with np.load(p,allow_pickle=False) as z:
   n=len(z['f'])
   if not n:continue
   for k in ['f','q','y','mask']:data[k].append(z[k])
   valid=int(hashlib.sha256(('head-val/'+p.stem).encode()).hexdigest()[:8],16)%8==0
   data['valid'].append(np.full(n,valid))
 data={k:torch.tensor(np.concatenate(v),dtype=torch.bool if k=='valid' else torch.float32) for k,v in data.items()}
 f,Q,y,ms,val=[data[k] for k in ('f','q','y','mask','valid')]
 tr=torch.where(~val)[0];va=torch.where(val)[0]
 net=teacher.ParameterHead(f.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.01)
 def evaluate(ix):
  pred=net(f[ix],Q[ix]); return (F.smooth_l1_loss(pred,y[ix],reduction='none',beta=.4)*ms[ix]).sum()/ms[ix].sum().clamp_min(1)
 with torch.no_grad():baseline=evaluate(va).item()
 best=baseline;best_epoch=0;beststate={k:v.detach().clone() for k,v in net.state_dict().items()};log=[]
 for epoch in range(1,81):
  for ix in tr[torch.randperm(len(tr))].split(128):
   loss=evaluate(ix);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  with torch.no_grad():v=evaluate(va).item()
  log.append([epoch,v])
  if v<best:best=v;best_epoch=epoch;beststate={k:t.detach().clone() for k,t in net.state_dict().items()}
  if epoch-best_epoch>=12:break
 torch.save({'width':f.shape[-1],'state':beststate},H/'head.pt')
 doc={'training_universe_scenes':len(files),'contexts':len(f),'head_fit_contexts':len(tr),'heldout_within_train_contexts':len(va),'heldout_gaussian_Huber':baseline,'heldout_teacher_Huber':best,'selected_epoch':best_epoch,'log':log,'supervision':'15 train-only mechanical parameters: installation rotation, joint zero and compliance. No translation head, no query measurements or test labels.'}
 (H/'head_fit.json').write_text(json.dumps(doc,indent=2)+'\n');print(doc['contexts'],baseline,best,best_epoch,flush=True)
if __name__=='__main__':main()
