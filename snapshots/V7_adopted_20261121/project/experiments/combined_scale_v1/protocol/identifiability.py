"""Controlled installation / first-joint ambiguity using public nominal axes in a stationary task."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from cohort import ROOT, PRODUCTION, put, stratified, digest
sys.path.insert(0,str(PRODUCTION))
from fast_scene import load_scene


def given(value):
    return {"value":value,"observed_mask":1}


def experiment(scene, net, delta_deg):
    task=scene.sample_task(n_support=16,n_query=24,seed=81137,profile="full")
    original=task["inputs"];xs=original["scene"];cs=xs["coordinate_system"]
    rb=Rotation.from_quat(cs["nominal_base_orientation_wxyz"],scalar_first=True)
    base=np.array(cs["nominal_base_position_mm"])
    axis=rb.apply(xs["robot_nominal"]["joint_axes_at_zero"][0])
    axis=axis/np.linalg.norm(axis)
    origin=base+rb.apply(xs["robot_nominal"]["joint_origins_at_zero_mm"][0])
    change=Rotation.from_rotvec(delta_deg*axis,degrees=True)
    translation=((origin-base)-change.apply(origin-base)).tolist()
    quat=change.as_quat(scalar_first=True).tolist()
    ready=deepcopy(original)
    for group in ready["load_groups"].values():
        group["mass_kg"]=given(0.);group["com_flange_mm"]=given([0.,0.,50.])
    for row in ready["support"]+ready["query"]:
        row["load_group"]="identical_zero_load"
    ready["load_groups"]={"identical_zero_load":next(iter(ready["load_groups"].values()))}
    ready["scene"]["joint_compliance_rad_per_nm"]=given([0.]*6)
    displacements=[]
    for i,rec in enumerate(ready["support"]+ready["query"]):
        p=np.array(rec["target_pose"]["position_mm"])
        e=change.apply(p-origin)-(p-origin)
        if i<len(ready["support"]):
            rec["total_position_error_mm"]=e.tolist()
            target=Rotation.from_quat(rec["target_pose"]["orientation_wxyz"],scalar_first=True)
            rec["actual_orientation_wxyz"]=given((change*target).as_quat(scalar_first=True).tolist())
        else:displacements.append(e)
    response=np.asarray(displacements)
    variants=[]
    for k in ("installation","joint"):
        v=deepcopy(ready)
        sc=v["scene"]
        sc["installation_translation_mm"]=given(translation if k=="installation" else [0.]*3)
        sc["installation_rotation_wxyz"]=given(quat if k=="installation" else [1.,0.,0.,0.])
        sc["joint_offset_deg"]=given(([delta_deg] if k=="joint" else [0.])+[0.]*5)
        variants.append(v)
    def hide(inp):
        out=deepcopy(inp)
        for k in ("installation_translation_mm","installation_rotation_wxyz","joint_offset_deg"):
            out["scene"][k]={"value":None,"observed_mask":0}
        return out
    both=[hide(v) for v in variants]
    encoded=[json.dumps(v,sort_keys=True,allow_nan=False).encode() for v in both]
    if encoded[0]!=encoded[1]:raise ValueError("Supposedly observationally identical inputs differ")
    with torch.inference_mode():
        hidden=net(both[0]);known=[net(v) for v in variants]
    expected=np.zeros((len(response),4,3))
    def metrics(result,k):
        true=expected.copy();true[:,k]=response
        part=result["parts"][:,:,:3].cpu().numpy()
        total=result["total"][:,:3].cpu().numpy()
        return np.square(part-true).sum(-1).mean(0),float(np.sqrt(np.square(total-response).sum(-1).mean()))
    hidden_error=[metrics(hidden,k)[0] for k in range(2)]
    hidden_mse=np.mean(hidden_error,axis=0)
    lower=float(np.square(response).sum(-1).mean()/4)
    if min(hidden_mse[:2])+1e-8<lower:raise ValueError("Squared-error lower bound violated")
    return {"common_inputs_sha256":hashlib.sha256(encoded[0]).hexdigest(),"changed_first_axis_deg":delta_deg,
            "equal_prior_minimum_position_mse_per_ambiguous_source_mm2":lower,
            "observed_hidden_mse_by_source_mm2":hidden_mse.tolist(),
            "hidden_total_rmse_mm":metrics(hidden,0)[1],
            "known_source_rmse_by_world_mm":[np.sqrt(metrics(known[k],k)[0]).tolist() for k in range(2)],
            "known_total_rmse_by_world_mm":[metrics(known[k],k)[1] for k in range(2)]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cohort",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--delta-deg",type=float,default=.035);p.add_argument("--max-scenes",type=int,default=12)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    m=json.loads(a.cohort.read_bytes());ids=stratified(m["entries"],"development",a.max_scenes,4719)
    sys.path.insert(0,str(a.checkpoint.resolve().parent/"code"));from model import SceneModel
    bundle=torch.load(a.checkpoint,map_location="cpu",weights_only=True);model=SceneModel(**bundle.get("model_kwargs",{})).eval()
    model.load_state_dict(bundle.get("state_dict",bundle));torch.set_num_threads(2)
    data={i:experiment(load_scene(i,root=Path(m["physical_root"])),model,a.delta_deg) for i in ids}
    put(a.output,{"scope":"analytic intervention, shared nominal geometry, no extra real labels or Isaac collision claim",
                 "checkpoint_sha256":digest(a.checkpoint),"results":data})
