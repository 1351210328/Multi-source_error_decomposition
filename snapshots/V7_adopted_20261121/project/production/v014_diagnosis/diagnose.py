"""Base-frame source attribution over 16 counterfactuals; native B/J/L plus additive world-frame U."""
import math
import argparse, csv, hashlib, json, os, time, traceback
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--portable-root",required=True)
parser.add_argument("--shard",type=int,default=0)
parser.add_argument("--shards",type=int,default=1)
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,width=64,height=64,anti_aliasing=0,multi_gpu=False,
                       active_gpu=3,physics_gpu=3,limit_cpu_threads=5,
                       extra_args=['--/app/extensions/registryEnabled=false','--/app/enableTelemetry=false']))
import numpy as np
from scipy.spatial.transform import Rotation as R
from isaac_robot import IsaacRobot,matrix,wxyz
def main():
    root=Path(__file__).resolve().parents[1];registry=json.loads(Path(__file__).with_name("registry.json").read_text())["models"]
    reports={}
    for key in ('kuka_kr210_l150','fanuc_m900ib280'):
        robot=IsaacRobot(next(m for m in registry if m['key']==key))
        try:
            rng=np.random.default_rng(376)
            qs=rng.uniform(robot.limits[:,0]+.002,robot.limits[:,1]-.002,size=(40,6))
            result={}
            for i in (14,15,16,420):
                T=matrix([1.2+.15*(i%3),-.4+.2*(i%2),.65],R.from_euler('z',15+11*(i%5),degrees=True).as_matrix())
                obs=[]
                for q in qs:
                    t,_=robot.read(q,T);links=robot.view.get_link_transforms()[0]
                    idx=int(np.argmin(links[:,2]))
                    obs.append(dict(floor=bool(t[2,3]<.03 or np.min(links[:,2])<.015),lowest_link=robot.links[idx],floor_z=float(links[idx,2]),pairs=sorted([list(x) for x in robot.collision_pairs()]),tcp=t[:3,3].tolist()))
                result[i]=obs
            reports[key]=result
        finally:robot.close()
    (root/'v014_diagnosis/report.json').write_text(json.dumps(reports,indent=2))
try:main()
finally:app.close(skip_cleanup=True)
