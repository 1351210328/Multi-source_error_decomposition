"""Assemble the standalone candidate and check it against independent numerical caches."""
import hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
import torch
H=Path(__file__).resolve().parent;ROOT=H.parents[2];sys.path.insert(0,str(ROOT))
from inference.predict import FrozenScenePredictor
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world
from experiments.world_sources_v4.model.collect import schedule
from fit import apply
V=ROOT/'experiments/source_identification_v6/mechanics/load_gate'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);package=H/'candidate';code=package/'code';code.mkdir(parents=True,exist_ok=True)
 for p in (V/'code').glob('*.py'):
  shutil.copy2(p,code/('geometry_base_v6.py' if p.name=='model.py' else p.name))
 for name in ['posterior.py','prior.json','kernel.json']:shutil.copy2(H/name,code/name)
 shutil.copy2(H/'candidate_model.py',code/'model.py')
 weights=np.asarray(json.loads((H/'weights.json').read_bytes())['weights'])
 ck=torch.load(V/'best.pt',weights_only=True,map_location='cpu');ck['state_dict']['geometry_posterior_gain_radius']=torch.as_tensor(weights)
 torch.save(ck,package/'best.pt')
 old=FrozenScenePredictor(V/'best.pt',V/'code').model.eval();new=FrozenScenePredictor(package/'best.pt',code).model.eval()
 specs=schedule('development')
 cases=[]
 for profile in ['position_only','mixed','scene_hidden','full','load_hidden','orientation_hidden']:
  for budget in (16,128):
   rec=next(s for s in specs if s[3]==profile);role,sid,_,mode,layout=rec
   sc=open_world(sid,role);ar=np.load(H/'cache/development'/(sid+f'_{budget}.npz'))
   for ep in episodes(sc,budget,21573,profile=mode,layout=layout)[:1]:
    c=ep.context()['inputs'];ix=ep.query_rows[:20];pub=ep.task(ix)['inputs']
    with torch.inference_mode():
     aa=old(pub,support_cache=old.condition(c));bb=new(pub,support_cache=new.condition(c))
    if not torch.equal(aa['total'],bb['total']):raise ArithmeticError('frozen total differs')
    if not torch.equal(aa['parts'][:,:,3:],bb['parts'][:,:,3:]):raise ArithmeticError('orientation changed')
    clos=(bb['parts'].sum(1)-bb['total']).abs().max().item()
    y=ep.numeric(ix)[1]['source_position_mean_mm']
    expect=apply(ar['err'][:len(ix)],ar['delta'][:len(ix)],ar['key'][:len(ix)],weights)
    diff=np.max(np.abs(bb['parts'][:,:,:3].double().numpy()-y-expect))
    if clos>4e-5 or diff>2e-5:raise ArithmeticError((profile,budget,clos,diff))
    cases.append(dict(profile=profile,budget=budget,exact_total=True,exact_orientation=True,closure=clos,offline_parity=float(diff)))
 out={'checkpoint_sha256':sha(package/'best.pt'),'base_v6_sha256':sha(V/'best.pt'),'checks':cases,'code':{p.name:sha(p) for p in code.glob('*') if p.is_file()}}
 (package/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print('verified',out['checkpoint_sha256'])
if __name__=='__main__':main()
