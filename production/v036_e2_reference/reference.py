"""Independent source reconstruction from a nominal screw chain and frozen generative parameters.

Vectorized float64 checkpoint. Each joint and load coalition is recomputed with an analytic
gravity wrench at the payload COM; four-source attributions explicitly traverse all 24 orders.
Uses development fixtures only, independent of learned model predictions or real data.
"""
import argparse
import collections
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "strict_v1"
SOURCES = ("installation", "joint", "payload", "unknown")

def matrix(q):
    return Rotation.from_quat(np.asarray(q)[..., [1,2,3,0]]).as_matrix()

def normmax(v):
    return float(np.linalg.norm(v, axis=-1).max())

def screw_chain(q, nominal):
    axis = np.asarray(nominal["joint_axes_at_zero"])
    axis = axis / np.linalg.norm(axis,axis=1)[:,None]
    origins = np.asarray(nominal["joint_origins_at_zero_mm"])*.001
    count = len(q)
    orientation = np.tile(np.eye(3), (count,1,1))
    position = np.zeros((count,3))
    axes, locations = [], []
    for j in range(6):
        axes.append(orientation @ axis[j])
        locations.append(position + orientation @ origins[j])
        turn = Rotation.from_rotvec(q[:,j,None]*axis[j]).as_matrix()
        position += np.einsum("nij,nj->ni",orientation,origins[j]-turn@origins[j])
        orientation = orientation @ turn
    home_ori = matrix(nominal["nominal_tcp_at_zero_wxyz"])
    flange = position + orientation @ (np.asarray(nominal["nominal_tcp_at_zero_position_mm"])*.001)
    return flange, orientation @ home_ori, np.stack(axes,axis=1),np.stack(locations,axis=1)

def static(q, bias, compliance, mass, gravity, com, nominal, alpha, tau_ref):
    command = q + bias
    actual = command.copy()
    for _ in range(40):
        flange, orient, axes, origins = screw_chain(actual, nominal)
        center = flange + orient @ com
        jacobian_columns = np.cross(axes,center[:,None,:]-origins)
        torque = (jacobian_columns @ gravity)*mass[:,None]
        updated = command + compliance*(1 + alpha*np.tanh(np.abs(torque)/tau_ref))*torque
        if np.max(np.abs(updated-actual)) < 1e-12:
            break
        actual = updated
    else:
        raise RuntimeError("Independent compliance solve failed")
    return flange*1000, orient, torque, actual

def field(cfg, pos, orient, ratio):
    f = cfg["unknown_field"]
    quats = Rotation.from_matrix(orient).as_quat()
    centers = np.asarray(f["center_position_scene_mm"])
    displacement = pos[:,None,:]-centers[None,:,:]
    distances = np.einsum("nka,nka->nk",displacement,displacement)
    dots = quats @ np.asarray(f["center_quaternion_xyzw"]).T
    activations = np.exp(-.5*(distances/np.square(f["position_width_mm"])+(1-dots*dots)/np.square(f["orientation_width"])))
    basis = activations/(.15+activations.sum(1,keepdims=True))
    def score(name):
        return basis@f[name+"_weights"]+f[name+"_bias"]+ratio[:,None]*f[name+"_mass_weights"]
    mean = np.tanh(score("mean"))*f["mean_amplitude_mm"]
    low,high=f["eigen_std_bounds_mm"]
    sigma = low+(high-low)/(1+np.exp(-score("std")))
    axes=np.asarray(f["covariance_eigenvectors_scene"])
    cov=(axes[None,:,:]*np.square(sigma[:,None,:]))@axes.T
    return mean,cov

def permute(values):
    sample = values[0]
    components = np.zeros((4,)+sample.shape)
    for order in itertools.permutations(range(4)):
        mask=0
        for source in order:
            next_mask = mask | (1<<source)
            components[source] += values[next_mask]-values[mask]
            mask=next_mask
    return np.moveaxis(components/24,0,1)

def select():
    plan = [json.loads(s) for s in (ROOT/"plans/qualified_standard4300.jsonl").read_text().splitlines()]
    # Fixed, predeclared parent selection uses neither numerical labels nor generated availability.
    groups=collections.defaultdict(list)
    for row in plan:
        if row["evaluation_splits"]["seen_model_scene_holdout"] == "development":
            groups[row["model_key"]].append(row["physical_instance_id"])
    return {key:min(ids,key=lambda i:hashlib.sha256(("source_ref_v1."+i).encode()).digest()) for key,ids in sorted(groups.items())}

def audit(key,fid,root):
    cfg=json.loads((root/"scenes"/(fid+".json")).read_text())
    nominal=json.loads((root/"nominal_native"/(key+".json")).read_text())
    receipt=json.loads((root/"receipts"/(fid+".json")).read_text())
    with np.load(root/"fast_cache"/(fid+".npz"),allow_pickle=False) as packed:
        vals=packed["values"]; fields=packed["fields"].tolist()
        pose,mass_id,rep=[packed[k].astype(int) for k in ("pose","mass","repeat")]
        mass_levels=packed["load_values"]
    with np.load(root/"base_views_v2"/(fid+".npz"),allow_pickle=False) as block:
        base = {k:block[k] for k in ("source_position_mean_mm","source_orientation_rotvec_deg","observation_noise_cov_mm2","unknown_contribution_cov_mm2")}
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(("config_ref."+cfg.get("paired_parent_id",fid)).encode()).digest()[:8],"big"))
    chosen=np.sort(rng.choice(200,16,replace=False))
    row=(rep==0)&np.isin(pose,chosen); vals=vals[row];pi=pose[row];mi=mass_id[row]
    def v(name,unit,labels="xyz"):
        return vals[:,[fields.index(name+"_"+str(a)+unit) for a in labels]]
    q=np.deg2rad(v("joint_angle_ideal","_deg",range(1,7)))
    com=np.asarray(cfg["payload_com_flange_mm"])*.001
    rn=matrix(cfg["nominal_base_quaternion_wxyz"])
    ra=Rotation.from_euler("xyz",cfg["installation_euler_scene_deg"],degrees=True).as_matrix() @ rn
    tn=np.asarray(cfg["nominal_base_position_scene_mm"]);ta=tn+cfg["installation_translation_scene_mm"]
    bias=np.deg2rad(cfg["joint_offset_deg"]); comp=np.asarray(cfg["joint_compliance_rad_per_nm"])
    worldpos=[]; worldorient=[]; basepos=[]; baseorient=[]
    for mask in range(8):
        rb,tb=(ra,ta) if mask&1 else (rn,tn)
        mass=mass_levels[mi] if mask&4 else np.zeros(len(q))
        pos,rot,tau,qactual=static(q,bias if mask&2 else 0.,comp,mass,rb.T@[0.,0.,-9.81],com,nominal,cfg.get("e2_alpha",0),cfg.get("e2_tau_ref_nm",1))
        basepos.append(pos);baseorient.append(rot)
        worldpos.append(pos@rb.T+tb);worldorient.append(rb@rot)
    mus,cov=field(cfg,worldpos[0],worldorient[0],mass_levels[mi]/receipt["plan"]["reference_payload_kg"])
    world16=worldpos+[p+mus for p in worldpos]
    base16=basepos+[p+mus@(ra if mask&1 else rn) for mask,p in enumerate(basepos)]
    def orientations(rot):
        ref=rot[0].transpose(0,2,1)
        rv=[Rotation.from_matrix(r@ref).as_rotvec(degrees=True) for r in rot]
        return permute(rv+rv)
    pworld=permute(world16);pbase=permute(base16)
    aworld=orientations(worldorient);abase=orientations(baseorient)
    true_world=np.stack([v("position_error_"+s,"_mm") if s!="unknown" else v("unknown_mean","_mm") for s in SOURCES],axis=1)
    true_world_angles=np.stack([v("orientation_error_"+s,"_deg") for s in SOURCES],axis=1)
    meanR=.5*(rn+ra)
    metrics=dict(scene_source_mm={s:normmax((pworld-true_world)[:,i]) for i,s in enumerate(SOURCES)},
                 scene_source_deg={s:normmax((aworld-true_world_angles)[:,i]) for i,s in enumerate(SOURCES)},
                 base_source_mm={s:normmax((pbase-base["source_position_mean_mm"][pi,mi])[:,i]) for i,s in enumerate(SOURCES)},
                 base_source_deg={s:normmax((abase-base["source_orientation_rotvec_deg"][pi,mi])[:,i]) for i,s in enumerate(SOURCES)},
                 observation_cov_max_mm2=float(np.max(np.abs(ra.T@cov@ra-base["observation_noise_cov_mm2"][pi,mi]))),
                 unknown_cov_max_mm2=float(np.max(np.abs(meanR.T@cov@meanR-base["unknown_contribution_cov_mm2"][pi,mi]))),
                 gravity_tau_max_nm=normmax(tau-v("payload_joint_torque","_nm",range(1,7))),
                 actual_q_max_deg=normmax(np.rad2deg(qactual)-v("joint_angle_actual","_deg",range(1,7))))
    return dict(physical_id=fid,robot_model=key,unique_pose_count=len(chosen),conditions=len(mass_levels)*len(chosen),
                pose_indices_zero_based=chosen.tolist(),parent=cfg["parent_fixed_scene_id"],raw_sha256=receipt["dataset"]["sha256"],metrics=metrics)

def main():
    root=HERE.parent/"e2_v1"
    groups=[json.loads(line) for line in (root/"development_paired.jsonl").read_text().splitlines()]
    result={}
    for group in groups:
        fid=group["paired_parent_id"]
        variants={"baseline":audit(group["model"],fid,ROOT)}
        for v in group["interventions"]:
            if v["split"]!="development":
                raise ValueError("Development audit scope")
            variants[v["mechanism"]]=audit(group["model"],v["id"],root)
        if len({tuple(s["pose_indices_zero_based"]) for s in variants.values()})!=1:
            raise ValueError("Different pose fixture across interventions")
        result[fid]=variants
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("PAIRED",len(result),"ARTIFACTS",sum(map(len,result.values())))
if __name__=="__main__":
    main()
