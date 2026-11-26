"""Grid-check both moving wrist pairs and certify proper containment handling with a closed fixture."""
import json,sys
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'v023_strict'));from hulls import ConvexChecks
from wrist import Shell
v=np.array([[0.,0.,0.],[1,0,0],[0,1,0],[0,0,1]])
f=np.array([[0,2,1],[0,1,3],[1,2,3],[0,3,2]])
shell=Shell(dict(V0=v,F0=f,cc0=np.array([0]),closed0=np.array(True)),0)
assert shell.contains(np.array([[.19,.21,.23]])) and not shell.contains(np.array([[.6,.6,.1]])) and not shell.contains(np.array([[2.,0.,0.]]))
reports={}
for key in ['fanuc_m20_25_18d','fanuc_cr_50f_16b']:
    engine=ConvexChecks(json.loads((root/'collision_assets'/(key+'.json')).read_text()))
    m=json.loads((root/'models'/(key+'.json')).read_text());lim=np.deg2rad(m['joint_limits_deg'])
    qs=np.zeros((41**2,6));qs[:,4]=np.repeat(np.linspace(lim[4,0]+.005,lim[4,1]-.005,41),41);qs[:,5]=np.tile(np.linspace(lim[5,0]+.005,lim[5,1]-.005,41),41)
    dist=engine.transforms(qs)[:,engine.link_ix]@engine.geom_local;occupied=[]
    ref=np.eye(4);ref[:3,:3]=R.from_euler('xyz',[28,-62,53],degrees=True).as_matrix();ref[:3,3]=[.41,-.63,1.77]
    changes=0
    for index,T in enumerate(dist):
        hit=engine.wrist.intersects(T);occupied.append(int(hit))
        if index%9==0:changes+=int(hit!=engine.wrist.intersects(ref@T))
    reports[key]=dict(states=len(occupied),high_resolution_volume_overlap=sum(occupied),rigid_invariance_probes=(len(qs)+8)//9,rigid_label_changes=changes,asset_sha256=engine.wrist.sha256)
    (root/'v019_geometry_checks/refined_solids.json').write_text(json.dumps(dict(containment_fixture=True,models=reports),indent=2))
    print(key,reports[key],flush=True)
