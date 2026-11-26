from pathlib import Path
import json,hashlib,sys
import numpy as np,torch
sys.path.insert(0,str(Path.cwd()))
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world,scene_ids
from experiments.world_sources_v4.predict_world import predict
from experiments.marginal_hits_v7.predict_world import load_predictor
from experiments.world_sources_v4.model.collect import schedule
from inference.predict import FrozenScenePredictor
torch.set_num_threads(2)
current=load_predictor();parent=FrozenScenePredictor(Path('experiments/source_identification_v6/mechanics/load_gate/best.pt'))
out=[]
for ix in ('scene_hidden','mixed','full','position_only','orientation_hidden','load_hidden'):
    role,sid,_,profile,layout=next(s for s in schedule('development') if s[3]==ix)
    scene=open_world(sid,role)
    ep=episodes(scene,16,21573,profile=profile,layout=layout)[0]
    pub=ep.task(ep.query_rows[:6])['inputs']
    a=predict(current,pub);b=predict(parent,pub)
    assert a['output_frame']=='world' and len(a['query'])==6
    assert all(x['total']==y['total'] for x,y in zip(a['query'],b['query']))
    closure=max(float(np.abs(np.array(p['total']['position_mean_mm'])-np.array([s['position_mean_mm'] for s in p['contributions'].values()]).sum(0)).max()) for p in a['query'])
    assert closure<5e-5
    out.append({'profile':ix,'sid':sid,'queries':6,'closure_mm':closure,'frozen_parity':True,'sample_public_sha256':hashlib.sha256(json.dumps(a,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()})
print(json.dumps({'tests':out,'population':{r:len(scene_ids(r)) for r in ('train','development','calibration','test')},'python':sys.executable,'torch':torch.__version__}))
