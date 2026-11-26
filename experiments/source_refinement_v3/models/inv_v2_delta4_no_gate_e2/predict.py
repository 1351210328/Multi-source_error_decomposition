"""Run a frozen public-input scene model on one or many new query conditions."""
import argparse
from copy import deepcopy
import importlib
import threading
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

if __package__:
    from .observability import certify, ordered_inputs
else:
    from observability import certify, ordered_inputs

SOURCES=("installation","joint","payload","unknown")
SCENE={"installation_translation_mm":3,"installation_rotation_wxyz":4,"joint_offset_deg":6,
       "joint_compliance_rad_per_nm":6}
LOAD={"mass_kg":1,"com_flange_mm":3}
SUPPORT={"actual_orientation_wxyz":4,"joint_feedback_deg":6,"measurement_method":None,
         "measurement_precision_mm":1,"data_quality":None,"repeat_index":1,"batch_token":None}


def finite_public_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (OverflowError, ValueError):
        return False


def vector(value, n, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != n or not all(finite_public_number(x) for x in value):
        raise ValueError(f"{name} requires {n} finite numeric components")

    a=np.asarray(value,dtype=float)
    if a.shape!=(n,) or not np.isfinite(a).all():
        raise ValueError(f"{name} requires {n} finite components")
    return a


def quaternion(v, name):
    a=vector(v,4,name)
    if abs(np.linalg.norm(a)-1)>1.e-4:raise ValueError(f"{name} requires a unit WXYZ quaternion")
    return Rotation.from_quat(a,scalar_first=True)


def optional(block, width, name, rotation=False):
    if not isinstance(block,dict) or "observed_mask" not in block or "value" not in block:
        raise ValueError(f"{name} requires value and observed_mask")
    m=block["observed_mask"];v=block["value"]
    if width in (None, 1):
        if isinstance(m, list):
            if len(m) != 1:
                raise ValueError(f"{name} needs one scalar mask")
            m = m[0]
        if isinstance(v, list):
            if len(v) != 1:
                raise ValueError(f"{name} needs one scalar value")
            v = v[0]
        block["observed_mask"], block["value"] = m, v
    if width is not None and isinstance(m, list) and isinstance(v, list):
        for flag, item in zip(m, v):
            if flag == 1 and not finite_public_number(item):
                raise ValueError(f"{name} requires a finite number for every observed component")
    if name == "repeat_index" and m == 1:
        if not finite_public_number(v) or v < 0 or not float(v).is_integer():
            raise ValueError("repeat_index requires a nonnegative integer")
    if width == 1 and m == 1 and name in ("mass_kg", "measurement_precision_mm"):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not finite_public_number(v) or v < 0:
            raise ValueError(f"{name} requires a finite nonnegative value")
    if name in ("measurement_method", "data_quality", "batch_token") and m == 1:
        text_value = isinstance(v, str) and bool(v.strip())
        numeric_value = (not isinstance(v, bool) and isinstance(v, (int, float)) and finite_public_number(v))
        if not (text_value or (name != "measurement_method" and numeric_value)):
            raise ValueError(f"{name} requires a declared category or supported scalar value")

    if isinstance(m,list):
        if width is None or rotation or len(m)!=width or not isinstance(v,list) or len(v)!=width:
            raise ValueError(f"{name} has an invalid component mask")
        for flag,x in zip(m,v):
            if flag not in (0,1) or bool(flag)!=(x is not None) or (flag and not np.isfinite(float(x))):
                raise ValueError(f"{name} value and mask disagree")
    elif m not in (0,1) or bool(m)!=(v is not None):
        raise ValueError(f"{name} value and mask disagree")
    elif m and rotation:
        quaternion(v,name)
    elif m and width is not None:
        vector([v] if width==1 and not isinstance(v,list) else v,width,name)


def nominal_target(scene,q):
    """Use registered *nominal* home screws and TCP only; no installation error is assumed."""
    robot=scene["robot_nominal"];cs=scene["coordinate_system"]
    required=("joint_axes_at_zero","joint_origins_at_zero_mm","nominal_tcp_at_zero_position_mm","nominal_tcp_at_zero_wxyz")
    if not all(k in robot for k in required):
        raise ValueError("Provide the target pose or the verified nominal home screws and home TCP")
    axes=np.array(robot[required[0]],float);origins=np.array(robot[required[1]],float)
    if axes.shape!=(6,3) or origins.shape!=(6,3) or np.max(abs(np.linalg.norm(axes,axis=1)-1))>1e-4:
        raise ValueError("Expected six unit home axes with six origins in mm")
    rot=quaternion(cs["nominal_base_orientation_wxyz"],"base orientation");p=vector(cs["nominal_base_position_mm"],3,"base position").copy()
    for axis,origin,angle in zip(axes,origins,np.deg2rad(q)):
        turn=Rotation.from_rotvec(axis*angle)
        p+=rot.apply(origin-turn.apply(origin))
        rot=rot*turn
    tip=p+rot.apply(vector(robot[required[2]],3,"home TCP"))
    orientation=rot*quaternion(robot[required[3]],"home orientation")
    return {"position_mm":tip.tolist(),"orientation_wxyz":orientation.as_quat(scalar_first=True).tolist()}


def prepare(public,require_query=True):
    inputs=deepcopy(public)
    scene=inputs["scene"];groups=inputs["load_groups"];cs=scene["coordinate_system"]
    declared=cs.get("units",{})
    if declared.get("position","mm")!="mm" or declared.get("angle","deg")!="deg":
        raise ValueError("Convert physical fields to mm and angular fields to degrees before prediction")
    vector(cs["nominal_base_position_mm"],3,"nominal base");quaternion(cs["nominal_base_orientation_wxyz"],"nominal base")
    if len(scene["robot_nominal"]["arm_joint_names"])!=6:raise ValueError("Expected an ordered six-axis nominal model")
    if not inputs["support"] or (require_query and not inputs.get("query")):
        raise ValueError("Supply observed support and at least one prediction query")
    inputs.setdefault("query",[])
    for k,w in SCENE.items():optional(scene[k],w,k,rotation=k.endswith("wxyz"))
    for g,fields in groups.items():
        for k,w in LOAD.items():optional(fields[k],w,k)
    for kind in ("support","query"):
        for row in inputs[kind]:
            q=vector(row["command_joint_deg"],6,"command_joint_deg")
            if row["load_group"] not in groups:raise ValueError("Undeclared load group")
            if row.get("target_pose") is None:row["target_pose"]=nominal_target(scene,q)
            target=row["target_pose"];p=vector(target["position_mm"],3,"target position")
            rot=quaternion(target["orientation_wxyz"],"target orientation")
            if kind=="query":
                if any(k in row for k in ("total_position_error_mm","measured_position_mm","actual_orientation_wxyz","contributions")):
                    raise ValueError("A query must contain only commands and publicly available conditions")
                continue
            if "total_position_error_mm" not in row:
                row["total_position_error_mm"]=(vector(row["measured_position_mm"],3,"measured TCP")-p).tolist()
            vector(row["total_position_error_mm"],3,"support total position error")
            if "actual_orientation_wxyz" not in row and "total_orientation_rotvec_deg" in row:
                f=row["total_orientation_rotvec_deg"];optional(f,3,"support orientation error")
                if isinstance(f["observed_mask"],list):raise ValueError("Support orientation is observed as a full rotation block")
                qmeas=(Rotation.from_rotvec(f["value"],degrees=True)*rot).as_quat(scalar_first=True).tolist() if f["observed_mask"] else None
                row["actual_orientation_wxyz"]={"value":qmeas,"observed_mask":f["observed_mask"]}
            for k,w in SUPPORT.items():optional(row[k],w,k,rotation=k.endswith("wxyz"))
    return ordered_inputs(inputs)


def json_value(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
    if isinstance(value,dict):return {k:json_value(v) for k,v in value.items() if k!="estimate"}
    if isinstance(value,(list,tuple)):return [json_value(v) for v in value]
    return value


_IMPORT_LOCK=threading.RLock()


def load_model_class(model_dir):
    # Historical snapshots use absolute sibling imports. Isolate them while loading
    # so independent predictors in one interpreter retain their own classes.
    with _IMPORT_LOCK:
        names={p.stem for p in model_dir.glob("*.py")}
        old={name:sys.modules[name] for name in names if name in sys.modules}
        for name in old:sys.modules.pop(name)
        path=str(model_dir.resolve());sys.path.insert(0,path)
        try:
            return importlib.import_module("model").SceneModel
        finally:
            sys.path.remove(path)
            for name in names:sys.modules.pop(name,None)
            sys.modules.update(old)


class FrozenScenePredictor:
    """Load once. A v009 or later support cache can be reused across query batches."""
    def __init__(self,checkpoint,model_dir=None):
        checkpoint=Path(checkpoint)
        model_dir=Path(model_dir) if model_dir else checkpoint.parent/"code"
        bundle=torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.model=load_model_class(model_dir)(**bundle.get("model_kwargs",{}))
        self.model.load_state_dict(bundle.get("state_dict",bundle))
        self.model.eval()

    @torch.inference_mode()
    def condition(self,public):
        inputs=prepare(public,require_query=False)
        method=getattr(self.model,"condition",None)
        return method(inputs) if method else None

    @torch.inference_mode()
    def predict(self,public,support_cache=None):
        inputs=prepare(public)
        out=self.model(inputs,support_cache=support_cache) if support_cache is not None else self.model(inputs)
        out,_=certify(inputs,out,paired=hasattr(self.model,"paired_load"))
        return public_output(inputs,out)


def predict(public,model_dir,checkpoint):
    return FrozenScenePredictor(checkpoint,model_dir).predict(public)


def public_output(inputs,out):
    total=out["total"].double();parts=out["parts"].double()
    if not torch.isfinite(total).all() or not torch.isfinite(parts).all() or not torch.allclose(parts.sum(1),total,atol=5e-5,rtol=1e-6):
        raise ValueError("Nonfinite or nonclosing decomposed prediction")
    query=[]
    for i,token in enumerate(inputs["query"]):
        def pair(a):return {"position_mean_mm":a[:3].tolist(),"orientation_rotvec_deg":a[3:].tolist()}
        query.append({"query_index":i,"load_group":token["load_group"],"total":pair(total[i]),
                      "contributions":{k:pair(parts[i,j]) for j,k in enumerate(SOURCES)}})
    return {"output_frame":inputs["scene"]["coordinate_system"]["output_frame"],"query":query,
            "completion":json_value(out["completion"])}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("--input",type=Path,required=True)
    cli.add_argument("--checkpoint",type=Path,required=True);cli.add_argument("--model-dir",type=Path)
    cli.add_argument("--output",type=Path);args=cli.parse_args()
    torch.set_num_threads(2);data=json.loads(args.input.read_text())
    out=predict(data.get("inputs",data),args.model_dir or args.checkpoint.parent/"code",args.checkpoint)
    content=json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x") as f:f.write(content)
    else:sys.stdout.write(content)
