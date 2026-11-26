"""Hold out a joint-dependent periodic unknown field, separately from the native v4 physics."""
from copy import deepcopy
from hashlib import sha256
import numpy as np
from scipy.spatial.transform import Rotation


def independent_periodic_field(task, scale_mm=.5, seed=63719):
    """Counterfactual evaluation perturbation; uses no quantities derived from query measurements."""
    result=deepcopy(task);inputs=result["inputs"];meta=result["metadata"];rows=inputs["support"]+inputs["query"]
    if meta.get("mechanism_extension"):
        raise ValueError("Use one named mechanism at a time")
    parent=meta["scene_id"]
    rng=np.random.default_rng(int.from_bytes(sha256(f"periodic_v1/{seed}/{parent}".encode()).digest()[:8],"big"))
    q=np.deg2rad([r["command_joint_deg"] for r in rows])
    freq=rng.integers(-2,3,size=(11,6));phase=rng.uniform(-np.pi,np.pi,11)
    features=np.sin(q@freq.T+phase)
    coefs=rng.normal(0,scale_mm/np.sqrt(len(freq)/2),size=(len(freq),6))
    f=features@coefs;reach=inputs["scene"]["robot_nominal"]["reach_reference_mm"]
    translation=f[:,:3];angular=np.rad2deg(f[:,3:]/reach)
    for i,row in enumerate(inputs["support"]):
        row["total_position_error_mm"]=(row["total_position_error_mm"]+translation[i]).tolist()
        observed=row["actual_orientation_wxyz"]
        if observed["observed_mask"]:
            ref=Rotation.from_quat(row["target_pose"]["orientation_wxyz"],scalar_first=True)
            actual=Rotation.from_quat(observed["value"],scalar_first=True)
            rot=(actual*ref.inv()).as_rotvec(degrees=True)+angular[i]
            observed["value"]=(Rotation.from_rotvec(rot,degrees=True)*ref).as_quat(scalar_first=True).tolist()
    for k,y in enumerate(result["targets"]["query"],start=len(inputs["support"])):
        for key in ("total_position_mean_mm","total_position_observed_mm"):
            y[key]=(y[key]+translation[k]).tolist()
        y["total_orientation_rotvec_deg"]=(y["total_orientation_rotvec_deg"]+angular[k]).tolist()
        source=y["contributions"]["unknown"]
        source["position_mean_mm"]=(source["position_mean_mm"]+translation[k]).tolist()
        source["orientation_rotvec_deg"]=(source["orientation_rotvec_deg"]+angular[k]).tolist()
    meta["mechanism_extension"]={"mechanism":"periodic_joint_field_v1","scope":"analytic OOD only, additive in selected output chart",
                                 "field_seed":seed,"tip_scale_mm":scale_mm,"parent":parent}
    return result
