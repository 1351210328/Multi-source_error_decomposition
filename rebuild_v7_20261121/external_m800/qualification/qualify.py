"""Run only once the original-law main test has completed. Qualification alone does not score predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

parser=argparse.ArgumentParser()
parser.add_argument('--portable-root',required=True)
args=parser.parse_args()
H=Path(__file__).resolve().parent.parent
R=H.parent
if not (R/'training/COMPLETE.json').is_file() or not (R/'studies/receipt.json').is_file():raise SystemExit('Main test receipts are missing')
from isaacsim import SimulationApp
gpu=int(os.environ['WORLD_GPU'])
app=SimulationApp(dict(headless=True,width=64,height=64,anti_aliasing=0,multi_gpu=False,active_gpu=gpu,physics_gpu=gpu,limit_cpu_threads=4,
    extra_args=['--/app/asyncRendering=false','--/app/extensions/registryEnabled=false','--/app/enableTelemetry=false']))
import numpy as np
from native_checks import capture,check_native
from probe_robot import IsaacRobot

def write(path,doc):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n');temp.replace(path)

def perform():
    reg=json.loads((H/'native/registry.json').read_bytes())['models'];assert len(reg)==1
    spec=reg[0];key=spec['key'];robot=IsaacRobot(spec)
    try:
        if list(robot.names)!=spec['arm_joint_names'] or len(robot.collision_shapes)!=7:raise ValueError('Native shape count or joint names differ')
        if not np.isfinite(robot.masses).all() or (robot.masses<=0).any():raise ValueError('Native rigid-body masses')
        nominal=robot.metadata()
        authored=np.array([[-185,185],[-90,135],[-77,140],[-360,360],[-125,125],[-360,360]])
        np.testing.assert_allclose(np.rad2deg(robot.limits),authored,atol=.003)
        np.testing.assert_allclose(nominal['base_initial_asset_matrix_m'],np.eye(4),atol=1e-6)
        t,q=robot.read(np.zeros(6),np.eye(4))
        np.testing.assert_allclose(t[:3,3]*1000,[1402,0,1625],atol=.1)
        np.testing.assert_allclose(t[:3,:3],np.eye(3),atol=1e-4)
        assert len(nominal['joint_axes_at_zero'])==6
        rng=np.random.default_rng(554401)
        cases=[check_native(robot,[robot.limits[:,0]+v*(robot.limits[:,1]-robot.limits[:,0])],np.eye(4)) for v in rng.uniform(.2,.8,size=(8,6))]
        layers={l.realPath:hashlib.sha256(Path(l.realPath).read_bytes()).hexdigest() for l in robot.source.GetUsedLayers() if l.realPath}
    finally:robot.close()
    write(H/'qualification/nominal_native'/(key+'.json'),nominal)
    hulls=capture(spec)
    assert len(hulls['geometries'])==7 and len(set(g['link_name'] for g in hulls['geometries']))==7
    write(H/'qualification/collision_assets'/(key+'.json'),hulls)
    return {'native_dof_names':spec['arm_joint_names'],'positive_masses':True,'native_gravity_and_jacobian_cases':cases,
        'asset_layer_sha256':layers,'all_link_kinematics_poses':hulls['native_poses_checked'],'all_link_max_pose_error_mm':hulls['max_link_position_mm'],
        'all_link_max_rotation_error_deg':hulls['max_link_orientation_deg'],'native_cooked_shapes':len(hulls['geometries'])}

try:
    result=perform()
    write(H/'qualification/PASSED.json',result)
except Exception as exc:
    write(H/'qualification/FAILED.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
    raise
finally:app.close(skip_cleanup=True)
