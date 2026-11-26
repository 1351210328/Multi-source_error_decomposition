"""Create extra visibility masks per training scene; only training supervision opens the simulator parameters."""
from pathlib import Path
import sys,hashlib,json,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent;P=H.parent;ROOT=P.parents[2]
sys.path.insert(0,str(P))
import collect as c
import posterior
import teacher
from experiments.world_sources_v4.data.world_data import scene_ids
def init():
 c.init()
def sample(s):
 i,sid=s;dst=H/'train_samples'/(sid+'.npz')
 if dst.exists():return
 sc=c.open_world(sid,'train');r=sc._model['reach_reference_mm'];rt=sc._model['rated_payload_kg']
 truth=np.r_[Rotation.from_euler('xyz',sc._cfg['installation_euler_scene_deg'],degrees=True).as_rotvec()*r,
           np.deg2rad(sc._cfg['joint_offset_deg'])*r,np.array(sc._cfg['joint_compliance_rad_per_nm'])*(r*r*.001*rt*9.81)]
 f=[];proj=[];target=[];mask=[]
 with torch.inference_mode():
  conditions=('scene_hidden','mixed','position_only')
  for j in range(2):
   profile=conditions[(i+j)%3];budget=[8,16,32,64,128,256][(i//3+3*j)%6]
   ep=c.episodes(sc,budget,913711+37*j,profile=profile,layout=['paired','spread'][(i+j)%2])[j]
   pub=ep.context()['inputs']
   if not posterior.active(pub):continue
   cache=c.NET.condition(pub);one=c.NET(ep.task(ep.query_rows[:1])['inputs'],support_cache=cache)
   s0=posterior.fit(pub,one['completion'])
   if s0 is None:continue
   ff,Q,free,scale=teacher.features(pub,s0);z=s0[1]
   f.append(ff.numpy());proj.append(Q.numpy());mask.append(free.numpy());target.append((truth-z.numpy()[3:18])/scale.numpy())
 tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
 with tmp.open('wb') as fp:np.savez(fp,f=f,q=proj,y=target,mask=mask,sid=sid)
 os.replace(tmp,dst)
def main():
 ids=sorted(scene_ids('train'),key=lambda i:hashlib.sha256(('parameter-teacher/'+i).encode()).digest());(H/'train_samples').mkdir(exist_ok=True)
 with ProcessPoolExecutor(16,initializer=init) as pool:
  for n,_ in enumerate(pool.map(sample,enumerate(ids)),1):
   if n%200==0:print(n,flush=True)
 print('done',len(ids),flush=True)
if __name__=='__main__':main()
