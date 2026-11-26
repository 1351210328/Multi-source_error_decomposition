from pathlib import Path
import hashlib,json,shutil,sys
import torch
H=Path(__file__).resolve().parent;R=H.parents[2];sys.path.insert(0,str(R))
from inference.predict import FrozenScenePredictor
V=R/'experiments/source_identification_v6/mechanics/load_gate'
P=H.parent/'geometry_prior';S=R/'experiments/source_identification_v6/sentinel_field/universal'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    release=H/'release';code=release/'code';lock=release/'lock.json'
    if lock.exists():raise RuntimeError('This candidate is locked')
    code.mkdir(exist_ok=True,parents=True)
    for p in (V/'code').glob('*.py'):shutil.copy2(p,code/(p.name if p.name!='model.py' else 'v6_parent_release.py'))
    shutil.copy2(P/'posterior.py',code/'source_posterior.py')
    for name in ('kernel.json','prior.json'):shutil.copy2(P/name,code/name)
    shutil.copy2(S/'continuous_priors.json',code/'continuous_priors.json')
    body=(H/'posterior_field.py').read_text().replace("P=H.parent/'geometry_prior'","P=H").replace("H.parents[2]/'experiments/source_identification_v6/sentinel_field/universal/continuous_priors.json'","H/'continuous_priors.json'")
    (code/'bounded_latents.py').write_text(body);shutil.copy2(H/'candidate.py',code/'model.py')
    ck=torch.load(V/'best.pt',weights_only=True,map_location='cpu');ck['state_dict']['bounded_field_gain']=torch.ones(3,dtype=torch.float64);torch.save(ck,release/'best.pt')
    _=FrozenScenePredictor(release/'best.pt')
    doc={'checkpoint_sha256':sha(release/'best.pt'),'parent_sha256':sha(V/'best.pt'),'files':{p.name:sha(p) for p in sorted(code.iterdir()) if p.is_file()},'data_roles':'Freeze after an exploratory 160 training installations before complete development assessment. Fixed candidate applied if any of four scene mechanics blocks is missing. All three evaluated mechanical increments have weight 1; source 4 receives the complementary change. Select for testing if development pooled source-coordinate gain is positive and rate >=70%.','threshold_mm':.158004,'target_fraction':.70,'mean_source_label':True,'total_unchanged':True}
    lock.write_text(json.dumps(doc,indent=2)+'\n');print(doc['checkpoint_sha256'])
if __name__=='__main__':main()

