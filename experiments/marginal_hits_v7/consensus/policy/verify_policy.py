"""Verify selected deployment via real public tasks against v6 and the stored direction cache."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;S=HERE.parent
sys.path[:0]=[str(HERE/'code'),str(S)]
from extract import ROOT,T,digest,put,OLD,BUDGETS
from public_policy import correction
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes
from experiments.world_sources_v4.model.collect import schedule
from inference.predict import load_model_class,FrozenScenePredictor

def load(path,code):
 ck=torch.load(path,map_location='cpu',weights_only=True)
 m=load_model_class(code)(**ck['model_kwargs']);m.load_state_dict(ck['state_dict']);return m.eval()
def equal(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
 if isinstance(a,dict):return set(a)==set(b) and all(equal(v,b[k]) for k,v in a.items())
 if isinstance(a,(list,tuple)):return isinstance(b,type(a)) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 if isinstance(a,np.ndarray):return np.array_equal(a,b)
 return a==b
def check(candidate,path,rows,base):
 model=load(path,HERE/'code');seen=0;gap=0.;match=0.;angle=True;total=True;extra=True;full=True;guard=True
 trees=model.action_tree.cpu().numpy()
 public_predictor=FrozenScenePredictor(path,HERE/'code')
 user_check=False
 with torch.inference_mode():
  for i,(role,sid,_,p,l) in enumerate(rows):
   b=BUDGETS[i%6];scene=open_world(sid,'development')
   with np.load(S/'cache/development'/(sid+f'_{b}.npz')) as z:
    err=z['err'];x=z['dx'];g=z['group']
   for ep in episodes(scene,b,21573,p,l):
    ids=ep.query_rows[:29];task=ep.task(ids);pub=task['inputs']
    old=base(pub);new=model(pub);y=ep.numeric(ids)[1]['source_position_mean_mm']
    if not user_check:
     out=public_predictor.predict(pub);user_check=isinstance(out,dict) and len(out)>0
    total &= torch.equal(old['total'],new['total']);angle &= torch.equal(old['parts'][:,:,3:],new['parts'][:,:,3:])
    extra &= all(equal(old[k],new[k]) for k in old if k not in ('parts','total'))
    if p=='full':full &= torch.equal(old['parts'],new['parts'])
    delta=correction(x[ids],g[ids],trees)
    expected=err[ids]+np.concatenate((delta,-delta.sum(1,keepdims=True)),axis=1)
    actual=new['parts'][:,:,:3].double().numpy()-y
    match=max(match,float(np.abs(actual-expected).max()));gap=max(gap,float((new['parts'].sum(1)-new['total']).abs().max()))
    v=old['parts'][:,1:3,:3].double().numpy();v2=new['parts'][:,1:3,:3].double().numpy()
    # The transfer is collinear and cannot reverse the parent joint/load direction.
    guard &= bool(np.max(np.linalg.norm(np.cross(v,v2),axis=-1)/(1+np.linalg.norm(v,axis=-1)**2))<2e-6 and np.min(np.sum(v*v2,axis=-1))>=-1e-6)
    seen+=len(ids)
 if not all((user_check,total,angle,extra,full,guard,match<2e-5,gap<3e-5)):raise ArithmeticError((user_check,total,angle,extra,full,guard,match,gap))
 return dict(rows=seen,public_predictor_ok=user_check,total_equal=total,orientation_equal=angle,completion_equal=extra,complete_metadata_preserves_all_parts=full,
       source_gain_direction_valid=guard,max_raw_error_cache_difference_mm=match,max_source_closure=gap,checkpoint_sha256=digest(path))
def main():
 torch.set_num_threads(1);reg=json.loads((HERE/'development_selection.json').read_bytes())
 first={};base=load(OLD,OLD.parent/'code')
 for it in schedule('development'):first.setdefault((it[3],it[4]),it)
 res={}
 for name in dict.fromkeys([reg['chosen'],reg['exploratory_best']]):
  path=HERE/'best.pt' if name==reg['chosen'] else Path(reg['candidate_files'][name]['checkpoint'])
  res[name]=check(name,path,list(first.values()),base)
 put(HERE/'public_verification.json',dict(tolerance_mm=T,checks=res));print(res,flush=True)
if __name__=='__main__':main()

