"""Offline branch that preserves every baseline value except eligible unknown and total position."""
from pathlib import Path
import sys
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[2]))
from experiments.source_identification_v6.sentinel_field.field import PRIORS,fit_predict
from experiments.source_identification_v6.sentinel_field.predict_field import features
from experiments.source_identification_v6.sentinel.mechanics import predict as known_mechanics

REQUIRED=("installation_translation_mm","installation_rotation_wxyz","joint_offset_deg","joint_compliance_rad_per_nm")
def complete(block):
    return block is not None and block.get("value") is not None and np.all(np.asarray(block.get("observed_mask",0))==1)

def good_load(group):
    return all(complete(group.get(k)) for k in ("mass_kg","com_flange_mm"))

def support_context(public):
    scene=public["scene"];groups=public["load_groups"];support=public["support"];robot=scene["robot_nominal"]
    if robot["robot_model"] not in PRIORS["amplitude_prior"] or not all(complete(scene.get(k)) for k in REQUIRED):
        return None
    if not (np.any(scene["installation_translation_mm"]["value"]) or np.any(scene["joint_offset_deg"]["value"])):
        return None  # Outside the positive-scale prior estimated from the training installations.
    if not support or not all(good_load(groups[r["load_group"]]) for r in support):
        return None
    sp,sq,sm=features(support,scene,groups)
    obs=np.asarray([r["total_position_error_mm"] for r in support],dtype=float)
    sy=obs-known_mechanics(dict(public,query=support))[0][:,:,:3].sum(1)
    return (sp,sq,sm,sy)

def proposal(public,context):
    n=len(public["query"]);groups=public["load_groups"];scene=public["scene"]
    if context is None:
        return np.zeros(n,dtype=bool),np.empty((0,3))
    ok=np.array([good_load(groups[r["load_group"]]) for r in public["query"]],dtype=bool)
    if not ok.any():return ok,np.empty((0,3))
    good=[r for r,k in zip(public["query"],ok) if k]
    qp,qq,qm=features(good,scene,groups)
    return ok,fit_predict(scene,*context,qp,qq,qm)

def replace_position(total,parts,ok,new_unknown):
    total=np.array(total,copy=True,dtype=np.float64);parts=np.array(parts,copy=True,dtype=np.float64)
    if ok.any():
        total[ok,:3]+=new_unknown-parts[ok,3,:3]
        parts[ok,3,:3]=new_unknown
    return total,parts
