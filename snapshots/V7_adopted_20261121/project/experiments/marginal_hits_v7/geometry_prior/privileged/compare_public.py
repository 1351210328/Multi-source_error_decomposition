from pathlib import Path
import sys,json
import numpy as np
import torch
H=Path(__file__).resolve().parent;ROOT=H.parents[3];sys.path.insert(0,str(ROOT))
from inference.predict import FrozenScenePredictor
from experiments.world_sources_v4.budgets.world_budget import episodes,open_world
from experiments.world_sources_v4.model.collect import schedule
def main():
 torch.set_num_threads(1);active=FrozenScenePredictor(H/'candidate/best.pt',H/'candidate/code').model.eval()
 out=[]
 for role in ['scene_hidden','position_only','mixed','full']:
  spec=next(s for s in schedule('development') if s[3]==role and (H/'dev'/(s[1]+'_16.npz')).is_file())
  _,sid,_,_,layout=spec;sc=open_world(sid,'development');total=np.zeros((4,3),np.int64);n=0
  with torch.inference_mode():
   for ep in episodes(sc,16,21573,profile=role,layout=layout):
    c=active.condition(ep.context()['inputs'])
    for j in range(0,len(ep.query_rows),256):
     ix=ep.query_rows[j:j+256];pub=ep.task(ix)['inputs'];pred=active(pub,support_cache=c)
     y=ep.numeric(ix)[1]['source_position_mean_mm'];total+=(np.abs(pred['parts'][:,:,:3].double().numpy()-y)<=.158004).sum(0);n+=len(ix)
  with np.load(H/'dev'/(sid+'_16.npz')) as a:cached=a['count'][3]
  dp=total-cached;out.append(dict(scene=sid,profile=role,budget=16,rows=n,maximum_count_difference=int(np.abs(dp).max()),total_count_difference=int(dp.sum())))
 (H/'candidate/public_count_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
