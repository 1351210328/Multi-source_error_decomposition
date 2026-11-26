"""Compare the eight frozen training-only allocators across all development parents and budgets."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import defaultdict
import json,shutil,sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
S=HERE.parent;sys.path[:0]=[str(HERE/'code'),str(S)]
from extract import ROOT,T,digest,put,OLD,BUDGETS
from public_policy import correction
from inference.predict import load_model_class
from experiments.world_sources_v4.data.world_data import scene_ids

def weights():
 r=json.loads((HERE/'trained.json').read_bytes())['methods']
 return [(name,0,np.load(HERE/(name+'.npy'))) for name in r]
def init():
 global W;torch.set_num_threads(1);W=weights()
def score(e):
 h=np.abs(e)<=T
 return np.r_[h.sum(0).ravel(),np.square(e).sum((0,2),dtype='d'),h.all(1).sum(0),h.all((1,2)).sum()]
def file(path):
 with np.load(path,allow_pickle=False) as z:
  x=z['dx'];g=z['group'];base=z['err'];parent=torch.from_numpy(z['parent_parts']);target=parent.double().numpy()-base;m=[score(np.abs(base))]
  for name,i,w in W:
   d=torch.from_numpy(correction(x,g,w))
   pred=parent+torch.cat([d,-d.sum(1,keepdim=True)],1);err=pred.double().numpy()-target
   m.append(score(err))
  return str(z['scene']),str(z['model']),int(z['b']),len(base),np.stack(m)
def summarize(v,n):
 h=v[...,:12].reshape(v.shape[:-1]+(4,3))/n
 return dict(mean=float(np.mean(h)),source=h.mean(-1).tolist(),source_axis=h.tolist(),
         source_vector_rmse=np.sqrt(v[...,12:16]/n).tolist(),same_axis=float(v[...,16:19].mean()/n),all_twelve=float(v[...,19]/n),query_evaluations=int(n))
def ckpt(name):
 ck=torch.load(OLD,weights_only=True,map_location='cpu')
 net=load_model_class(HERE/'code')(**ck['model_kwargs']);r=net.load_state_dict(ck['state_dict'],strict=False)
 if set(r.missing_keys)!={'hit_weights','hit_group_mode','action_tree'} or r.unexpected_keys:raise ValueError(r)
 if name!='v6':
  bank={k:(m,w) for k,m,w in weights()};mode,w=bank[name];net.action_tree.copy_(torch.from_numpy(w))
 ck.update(state_dict=net.state_dict(),marginal_hit_calibration={'candidate':name,'threshold':T,'parent_sha256':digest(OLD)})
 to=HERE/'candidates'/(name+'.pt');torch.save(ck,to);return to
def main():
 if Path(sys.executable).parent.parent.name!='genshin':raise RuntimeError("Use genshin")
 paths=sorted((S/'cache/development').glob('phys_*.npz'))
 if len(paths)!=433*6:raise ValueError('Missing features')
 ids=sorted(scene_ids('development'));sidmap={sid:i for i,sid in enumerate(ids)}
 names=['v6',*[v[0] for v in weights()]];loc=np.zeros((433,6,len(names),20));n=np.zeros((433,6),dtype='i8');models=np.empty(433,dtype=object)
 with ProcessPoolExecutor(max_workers=24,initializer=init) as pool:
  for sid,model,b,k,v in pool.map(file,paths,chunksize=4):
   i,j=sidmap[sid],BUDGETS.index(b)
   if n[i,j]:raise ValueError("Duplicate")
   loc[i,j]=v;n[i,j]=k;models[i]=model
 if not np.all(n.sum(0)==865685) or np.any(n==0):raise ValueError("Coverage")
 np.savez_compressed(HERE/'development_counts.npz',scene=ids,model=models.astype(str),n=n,metrics=loc,method=names)
 methods={};pooled=loc.sum((0,1));nt=n.sum()
 for m,name in enumerate(names):
  r=summarize(pooled[m],nt)
  r['by_budget']={str(b):summarize(loc[:,j,m].sum(0),n[:,j].sum()) for j,b in enumerate(BUDGETS)}
  r['by_robot_type']={key:summarize(loc[models==key,:,m].sum((0,1)),n[models==key].sum()) for key in sorted(set(models))}
  methods[name]=r
 baseline=methods['v6'];refh=np.asarray(baseline['source']);refe=np.asarray(baseline['source_vector_rmse'])
 eligible=[];filters={};files={}
 (HERE/'candidates').mkdir(exist_ok=True)
 for i,name in enumerate(names):
  m=methods[name];h=np.array(m['source']);e=np.array(m['source_vector_rmse'])
  guard={'source_hit':(h>=refh-.003-1e-9).tolist(),'vector_rmse':(e<=1.05*refe+.05*T+1e-12).tolist(),'mean':bool(m['mean']>=baseline['mean']-1e-12)}
  filters[name]=guard
  if all(np.all(ok) for ok in guard.values()):eligible.append((-m['mean'],i,name))
  p=ckpt(name);files[name]={'checkpoint':str(p),'code_dir':str(HERE/'code'),'sha256':digest(p)}
 chosen=min(eligible)[-1];best=max(names,key=lambda x:methods[x]['mean']);shutil.copyfile(files[chosen]['checkpoint'],HERE/'best.pt')
 j=names.index(chosen);v=(loc[:,:,j,:12]-loc[:,:,0,:12]).sum(1);den=n.sum(1)
 boot=np.random.default_rng(106981).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=5000).astype('d')
 boots=((boot@v)/(boot@den)[:,None]).reshape(-1,4,3).mean(-1)
 c=dict(paired_installation_mean_95ci=np.quantile(boots.mean(1),[.025,.975]).tolist(),paired_installation_source_95ci=np.quantile(boots,[.025,.975],axis=0).tolist(),
        robot_types_improved=sum(methods[chosen]['by_robot_type'][k]['mean']>v['mean'] for k,v in baseline['by_robot_type'].items()))
 out=dict(chosen=chosen,exploratory_best=best,threshold_mm=T,selection_guard=filters,admissible=[z[2] for z in sorted(eligible)],methods=methods,
          summary_ci=c,candidate_files=files,checkpoint_sha256=digest(HERE/'best.pt'),coverage={'train_scenes':3013,'train_rows':6024995,'dev_scenes':433,'dev_rows':865685,'budget_repeated':int(nt),'robot_types':len(set(models))},
          sha={k:digest(HERE/k) for k in ('trained.json','../policy_protocol.json','development_counts.npz','evaluate_policy.py','code/model.py','code/public_policy.py')})
 put(HERE/'development_selection.json',out)
 for name in names:print(name,methods[name]['mean'],methods[name]['source'],filters[name],flush=True)
 print('selected',chosen,flush=True)
if __name__=='__main__':main()

