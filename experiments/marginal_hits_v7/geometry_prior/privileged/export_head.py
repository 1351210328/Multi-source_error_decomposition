import sys,shutil,json,hashlib
from pathlib import Path
import torch
H=Path(__file__).resolve().parent;P=H.parent;ROOT=P.parents[2];sys.path.insert(0,str(ROOT))
from inference.predict import FrozenScenePredictor
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world
from experiments.world_sources_v4.model.collect import schedule
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);pack=H/'candidate';code=pack/'code';code.mkdir(parents=True,exist_ok=True)
 for p in (P/'candidate/code').glob('*'):
  if p.is_file():shutil.copy2(p,code/('gaussian_scene_model.py' if p.name=='model.py' else p.name))
 shutil.copy2(H/'teacher.py',code/'teacher.py');shutil.copy2(H/'model_source.py',code/'model.py')
 w=torch.load(P/'candidate/best.pt',weights_only=True,map_location='cpu');store=torch.load(H/'head.pt',weights_only=True,map_location='cpu')
 w['state_dict'].update({'mechanical_teacher.'+k:v for k,v in store['state'].items()})
 w['state_dict']['supervised_transfer']=torch.tensor(json.loads((H/'transfer_gains.json').read_bytes())['gains'],dtype=torch.float64)
 torch.save(w,pack/'best.pt')
 model=FrozenScenePredictor(pack/'best.pt',code).model.eval();base=FrozenScenePredictor(ROOT/'experiments/source_identification_v6/mechanics/load_gate/best.pt').model.eval()
 checks=[]
 for role in ['scene_hidden','mixed','position_only','full']:
  spec=next(s for s in schedule('development') if s[3]==role)
  sc=open_world(spec[1],'development');ep=episodes(sc,32,21573,role,spec[-1])[0];pub=ep.task(ep.query_rows[:60])['inputs']
  with torch.inference_mode():a=base(pub);n=model(pub)
  assert torch.equal(a['total'],n['total']) and torch.equal(a['parts'][:,:,3:],n['parts'][:,:,3:])
  err=float((n['parts'].sum(1)-n['total']).abs().max());assert err<5e-5;checks.append({'profile':role,'exact_total':True,'exact_orientation':True,'closure':err})
 (pack/'verification.json').write_text(json.dumps({'sha256':sha(pack/'best.pt'),'checks':checks,'files':{f.name:sha(f) for f in code.glob('*') if f.is_file()}},indent=2)+'\n')
 print('public verified',sha(pack/'best.pt'))
if __name__=='__main__':main()
