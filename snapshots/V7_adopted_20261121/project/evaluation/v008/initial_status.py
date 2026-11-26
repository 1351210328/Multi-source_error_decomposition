from collections import Counter
from pathlib import Path
import json,sys,torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'versions/v011'),str(ROOT/'experiments/v001'),str(ROOT/'experiments/v002_support_study'),str(ROOT/'production/v017_formalio'),str(ROOT/'production')]
from model import SceneModel
from fast_scene import load_scene
from support_design import SupportPanel
from cohort import stratified
p=ROOT/'manifests/strict_stage1.json';d=json.loads(p.read_text());ids=stratified(d['entries'],'development',6,20261118)
torch.set_num_threads(2);torch.manual_seed(8831);net=SceneModel().eval();rows=[]
with torch.no_grad():
 for sid in ids:
  s=load_scene(sid,frame='scene',root=Path(d['physical_root']));panel=SupportPanel(s,41,16)
  t=panel.make(64,2,'hidden')[0];r=net(t['inputs'],return_diagnostics=True);ds=r['diagnostics']
  statuses=Counter(z['mass_kg']['status'] for z in r['completion']['load_groups'].values())
  rows.append({'scene':sid,'rank':ds['paired_profiled_mass_rank'],'nullity':ds['paired_mass_nullity'],'public_status':dict(statuses)})
print(json.dumps(rows,indent=1))
