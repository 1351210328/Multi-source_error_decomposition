from pathlib import Path
import sys
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes,scene_ids
from inference.predict import FrozenScenePredictor
from mechanics import predict
torch.set_num_threads(1)
m=FrozenScenePredictor(ROOT/'experiments/fixed_tolerance_v5/model/constrained/best.pt').model.eval()
for f in scene_ids('development')[:4]:
 s=open_world(f,'development');e=episodes(s,32,21573,'full','spread')[0];ix=e.query_rows[:256];p=e.task(ix)['inputs'];known,single,it=predict(p)
 with torch.inference_mode():o=m(p)
 yt=e.numeric(ix)[1];y=np.concatenate([yt['source_position_mean_mm'],yt['source_orientation_rotvec_deg']],2)
 def rms(x):return np.sqrt((x[:,:,:3]**2).sum(2).mean(0)).round(5)
 print(s.model,'phys',rms(known-y[:,:3]),'net',rms(o['parts'].numpy()-y),'pure install',rms(single[:,None]-y[:,:1]),'it',it,flush=True)
