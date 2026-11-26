"""Read native zero pose and reconstruct nominal screw axes from the distal-link Jacobian."""
import argparse,json,traceback
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument("--portable-root",required=True);args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,width=64,height=64,anti_aliasing=0,multi_gpu=False,active_gpu=3,physics_gpu=3,
 limit_cpu_threads=6,extra_args=['--/app/extensions/registryEnabled=false','--/app/enableTelemetry=false']))
import numpy as np
from scipy.spatial.transform import Rotation as R
from isaac_robot import IsaacRobot,matrix,wxyz
from expanded import publish

def export(model):
    robot=IsaacRobot(model)
    try:
        metadata=robot.metadata()
        initial,_=robot.read(np.zeros(6),np.eye(4))
        jac=robot.view.get_jacobians()[0,robot.last_idx-1].astype(float)[:,robot.ids]
        angular=jac[3:].T
        if not np.allclose(np.linalg.norm(angular,axis=1),1,atol=3e-5):raise ValueError("Non-unit native angular Jacobian")
        angular=angular/np.linalg.norm(angular,axis=1)[:,None]
        endpoint_velocity=robot.jacobian(robot.last_to_tcp[:3,3]).T
        velocity=endpoint_velocity-np.cross(angular,initial[:3,3])
        axis_points=np.cross(angular,velocity)
        rng=np.random.default_rng(90870)
        discrepancies=[]
        for q in [np.zeros(6),*rng.uniform(robot.limits[:,0]+.002,robot.limits[:,1]-.002,size=(16,6))]:
            raw,_=robot.read(q,np.eye(4))
            total=np.eye(4)
            for a,origin,angle in zip(angular,axis_points,q):
                r=R.from_rotvec(a*angle).as_matrix()
                total=total@matrix((np.eye(3)-r)@origin,r)
            total=total@initial
            discrepancies.append([float(np.linalg.norm(total[:3,3]-raw[:3,3])*1000),float(R.from_matrix(total[:3,:3]@raw[:3,:3].T).magnitude()*180/np.pi)])
        worst=np.max(discrepancies,axis=0)
        if worst[0]>.08 or worst[1]>.008:raise ValueError(f"PoE does not reproduce native readback {worst}")
        return dict(robot_model=model["key"],asset_sha256=model["asset_sha256"],arm_joint_names=model["arm_joint_names"],
          frame="nominal robot base; no installation error or payload",joint_axes_at_zero=angular.tolist(),joint_origins_at_zero_mm=(axis_points*1000).tolist(),
          joint_origins_convention="closest point to base origin on each zero-pose motion screw line. Numerically reconstructed using native angular and TCP linear Jacobian.",
          usd_joint_origins_at_zero_mm=metadata["joint_origins_at_zero_mm"],usd_joint_axes_at_zero=metadata["joint_axes_at_zero"],
          nominal_tcp_at_zero_wxyz=wxyz(initial[:3,:3]).tolist(),nominal_tcp_at_zero_position_mm=(initial[:3,3]*1000).tolist(),
          max_validation_tcp_position_mm=float(worst[0]),max_validation_orientation_deg=float(worst[1]),
          validation_pose_count=len(discrepancies),validation_seed=90870,source="native zero state and distal-link spatial Jacobian; cross-checked native full-range FK")
    finally:robot.close()
root=Path(__file__).resolve().parent.parent
try:
    for model in json.loads(Path(__file__).with_name("registry.json").read_text())["models"]:
        try:
            report=export(model);publish(root/"nominal_native"/(model["key"]+".json"),report)
            print("NOMINAL",model["key"],report["max_validation_tcp_position_mm"],flush=True)
        except Exception as error:
            traceback.print_exc();publish(root/"nominal_errors"/(model["key"]+".json"),dict(error=repr(error),traceback=traceback.format_exc()))
finally:app.close(skip_cleanup=True)
