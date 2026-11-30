"""Rebuild 79-row asset/gauge inventory and check physical units at every insertion."""
import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.stats import qmc

from geometry import (DOCS, LENGTH, LEGACY_UNIT, TRUNCATION, TRUNC_STD, geometry_scales,
                      perturb_scaled, physical_scales, sample_z)
from asset_catalog import compile_chain
from geu_v5.installation import rigid, perturb
from geu_v5.mass import inspect_mass, require_complete_mass
from geu_v5.physics import chart_log, chain_frames
sys.path.insert(0,str(DOCS / "geu_v5_2"))
from representatives import load_representatives

HERE = Path(__file__).resolve().parent
FD_POSITION_TOL_MM = 2e-7
FD_ROTATION_TOL_RAD = 2e-9
FD_DZ = .03125


def js(value):
    return json.dumps(value.tolist() if isinstance(value,np.ndarray) else value,
                      separators=(",",":"),ensure_ascii=False,allow_nan=False)


def write_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def joint_points_at_q(c,q):
    body,_,_ = chain_frames(q,c["before"],c["axes"],c["after"])
    previous = np.concatenate((np.broadcast_to(np.eye(4),(len(q),1,4,4)),body[:,:5]),axis=1)
    return previous @ c["before"], body[:,-1] @ c["flange"]


def finite_difference(c,q):
    # Differentiate the expected world-left twist using the adjoint at each insertion.
    joints, tip = joint_points_at_q(c,q)
    scales = physical_scales(c)
    inv = np.linalg.inv(tip)
    max_err = np.zeros(2)
    jac = []
    for j, sigma in enumerate(scales):
        if j < 24:
            i, d = divmod(j,4)
            inset = joints[:,i]
            axis_index = np.flatnonzero(c["axes"][i]==0)[d%2]
        else:
            inset = tip
            axis_index = (j-24)%3
        direction = inset[:,:3,axis_index]
        expected = np.zeros((len(q),6))
        if LENGTH[j]:
            expected[:,:3] = sigma * direction
        else:
            expected[:,3:] = sigma * direction
            expected[:,:3] = 1000 * np.cross(inset[:,:3,3],expected[:,3:])
        z = np.zeros(30)
        z[j] = FD_DZ
        def read(standard):
            before,tool = perturb_scaled(c,standard)
            return chart_log((rigid(q,c,before)@tool) @ inv)
        measured = (read(z)-read(-z))/(2*FD_DZ)
        diff = np.max(np.abs(expected-measured), axis=0)
        max_err = np.maximum(max_err,[diff[:3].max(),diff[3:].max()])
        jac.append(expected)
    # Can an external base or zero-offset pose response be locally represented in 30D?
    jg = np.stack(jac,axis=-1)
    raw = []
    for k in range(6):
        e = np.eye(6)[k]
        raw.append(np.broadcast_to(e * LEGACY_UNIT[-6:],(len(q),6)))
    for i in range(6):
        omega = (joints[:,i,:3,:3] @ c["axes"][i]) * .0001
        raw.append(np.concatenate((1000*np.cross(joints[:,i,:3,3],omega),omega),axis=1))
    wb = np.array([1,1,1,1000,1000,1000])
    X = (jg * wb[None,:,None]).reshape(-1,30)
    Y = (np.stack(raw,axis=-1) * wb[None,:,None]).reshape(-1,12)
    coefficients,_,rank,_ = np.linalg.lstsq(X,Y,rcond=1e-10)
    relative = np.max(np.linalg.norm(X@coefficients-Y,axis=0)/np.linalg.norm(Y,axis=0))
    return max_err, rank, relative


def joint_draws(m, count_power=11):
    lim = np.deg2rad(np.array(m["audit"]["limits"],float))
    if not np.isfinite(lim).all() or np.any(lim[:,0]>=lim[:,1]):
        return None
    cube = qmc.Sobol(6,scramble=True,seed=31217).random_base2(count_power)
    return lim[:,0] + cube*(lim[:,1]-lim[:,0])


def response(c,q,global_length,mask=None):
    nominal = rigid(q,c,c["before"])
    base = np.linalg.inv(nominal)
    chart, cartesian = [], []
    for seed in range(12):  # Common random numbers for all 79 arms and both gauge designs.
        z = sample_z([521,seed])
        if mask is not None:
            z = z * mask
        before,tool = perturb_scaled(c,z,global_length=global_length)
        pose = rigid(q,c,before) @ tool
        chart.append(chart_log(pose @ base))
        cartesian.append((pose[:,:3,3]-nominal[:,:3,3])*1000)
    a = np.array(chart)
    return [float(np.sqrt(np.mean(np.sum(b*b,axis=-1)))) for b in (a[...,:3],a[...,3:],np.stack(cartesian))]


def body_summary(m, stage):
    rows,terms = inspect_mass(m,stage)
    counts = Counter(row["decision"] for row in rows)
    try:
        mass,centers = require_complete_mass(rows,terms)
        mass_kg = float(mass.sum())
    except ValueError:
        mass_kg = None
    moving = [r for r in rows if r["decision"] != "excluded_static_base"]
    inertias = {p["path"]:p.get("DiagonalInertia") for p in m["body_properties"]}
    def valid_diag(d):
        return d is not None and np.shape(d) == (3,) and np.isfinite(d).all() and np.all(np.array(d)>0)
    return dict(rigid_bodies=len(rows),mass_decisions=js(dict(counts)),
                fixed_satellites=sum(r["fixed_satellite"] for r in rows), moving_mass_kg=mass_kg,
                verified_terms_partial_kg=sum(t.mass_kg for t in terms),
                moving_or_unresolved_bodies=len(moving), usable_diagonal_inertia_count=sum(
                    valid_diag(inertias.get(r["path"])) for r in moving),
                mass_detail="geu_v5_1/gravity_mass_audit.csv keyed by asset + body path",
                inertia_detail="geu_v5/evidence/usd_snapshot.json.gz body_properties.DiagonalInertia + PrincipalAxes (authored values)",
                fixed_topology=js([[f["name"],f["body0"],f["body1"]] for f in m["usd"]["fixed"]]))


def summarize(group,m,c,stage,live):
    scope = geometry_scales(c)
    q = joint_draws(m)
    if q is None:
        reach = None
        # Finite FK at an interior point is still testable without an approved whole-axis window.
        lim = np.deg2rad(np.asarray(m["audit"]["limits"],float))
        center = np.array([np.mean(b) if np.isfinite(b).all() else 0. for b in lim])
        q_diag = center + .2*(qmc.Sobol(6,scramble=True,seed=31217).random_base2(6)-.5)
    else:
        radius = np.linalg.norm(rigid(q,c,c["before"])[:,:3,3],axis=-1)
        reach = float(radius.max())
        q_diag = q[:64]
    err,rank,rel = finite_difference(c,q_diag[:16])
    if np.any(err>[FD_POSITION_TOL_MM,FD_ROTATION_TOL_RAD]) or rel > 1e-7:
        raise AssertionError((m["label"], err, rank, rel))
    local = response(c,q_diag,False)
    global_resp = response(c,q_diag,True)
    angle_only = response(c,q_diag,False,~LENGTH)
    shift_only = response(c,q_diag,False,LENGTH)
    before_after_tf = [c["after"][j] @ c["before"][j+1] for j in range(5)]
    b,mj = live.get("bodies",{}),m["usd"]
    if live and (live["status"]!="PASS" or live["root_sha256"]!=m["asset_sha256"]
                 or live["meters_per_unit"]!=mj["meters_per_unit"]
                 or live["verified_layers"]!=len(m["audit"]["layers"])):
        raise ValueError(f"Original USD measurement mismatch {m['path']}")
    def box(path, measure):
        body = b.get(path,{})
        bounds = body.get("bounds_m")
        if bounds is None:
            return None
        if not np.allclose(body["body_world_singular_scales"],1,rtol=0,atol=1e-6):
            raise ValueError("Scaled mesh gauge requires a metric/world conversion")
        lower,upper = np.array(bounds)
        if np.any(lower>upper) or not np.isfinite(bounds).all():
            raise ValueError("Inconsistent bounding box")
        return ((upper-lower) if measure=="extent" else .5*(upper+lower)).tolist()
    by_name = {d["joint"].rsplit("/",1)[-1]:d for d in live.get("drives",[])}
    def drive_values(prop):
        return [by_name.get(j["name"],{}).get("attributes",{}).get("drive:angular:physics:"+prop) for j in mj["axes"]]
    paths = [j["body1"] for j in mj["axes"]] + [mj["tip"]]
    relative_shifts = []
    for i,path in enumerate(paths):
        extent = box(path,"extent")
        # Regular home has three translation components, joint interfaces have two.
        absolute_limit = (TRUNCATION/TRUNC_STD)*9e-4*scope["local_m"][i]*np.sqrt(3 if i==6 else 2)
        ratio = absolute_limit/np.linalg.norm(extent) if extent and np.linalg.norm(extent)>0 else None
        relative_shifts.append(ratio)
    source_asset = m["path"]
    return dict(model=m["label"],asset=source_asset,asset_sha256=m["asset_sha256"],signature=group["signature"],
                structure=group["structure"],partition=group["partition"],meters_per_unit=mj["meters_per_unit"],
                snapshot="geu_v5/evidence/usd_snapshot.json.gz",geometry_units="m; orientation dimensionless",
                local_axis_codes=js([j["axis"] for j in mj["axes"]]),origin_base_at_home_m=js(c["origins"]),
                directions_base_at_home=js(c["directions"]),base_to_first_joint_home=js(c["before"][0]),
                successive_joint_frames_home=js(np.array(before_after_tf)),base_to_flange_home=js(c["zero_flange"]),
                body6_to_flange=js(c["flange"]),flange_reference=c["flange_source"],
                provisional_flange=c["provisional_flange"],tcp="Nominal TCP = chosen flange for these probes; external tool registration missing",
                limits_deg=js(m["audit"]["limits"]), segment_lengths_m=js(scope["segments_m"]),
                global_chain_upper_bound_m=scope["global_m"],sampled_radius_max_m=reach,
                sampled_radius_scope=("2048 Sobol within finite limits; collision/envelope unchecked" if reach else
                                      "BLOCKED missing finite work window; only interior G diagnostics"),
                base_joint_offset_m=scope["segments_m"][0],last_joint_flange_offset_m=scope["segments_m"][-1],
                local_scales_J1_to_J6_then_tip_m=js(scope["local_m"]),local_scale_sources=js(scope["source"]),
                g_actual_sigma_30_mm_rad=js(physical_scales(c)),g_local_position_RMS_mm=local[0],
                g_local_angle_RMS_rad=local[1],g_local_TCP_displacement_RMS_mm=local[2],
                g_angle_only_TCP_displacement_RMS_mm=angle_only[2],g_shift_only_TCP_displacement_RMS_mm=shift_only[2],
                g_all_global_position_RMS_mm=global_resp[0],g_all_global_angle_RMS_rad=global_resp[1],
                g_all_global_TCP_displacement_RMS_mm=global_resp[2],g_FD_max_mm=err[0],g_FD_max_rad=err[1],
                g_16q_rank=rank,base_zero_projection_max_relative_residual=rel,
                mesh_drive_source=("fresh composed USD: usd_geometry_drive.jsonl.gz" if b else "MISSING: original mesh not measured"),
                mesh_base_extents_m=js(box(mj["base"],"extent")),mesh_active_body_extents_m=js([box(j["body1"],"extent") for j in mj["axes"]]),
                mesh_active_body_box_midpoints_m=js([box(j["body1"],"midpoint") for j in mj["axes"]]),
                mesh_tip_extents_m=js(box(mj["tip"],"extent")),
                max_high_amplitude_shift_over_owned_box_diagonal_J1_to_J6_tip=js(relative_shifts),
                mesh_extent_scope="composed owned mesh points including visual/collision; body-local axes; midpoint not CoM",
                controller_stiffness_authored_stage=js(drive_values("stiffness")),controller_damping_authored_stage=js(drive_values("damping")),
                drive_detail=("usd_geometry_drive.jsonl.gz keyed by path; native USD angular DriveAPI values, force/acceleration modes per drive; no transfer compliance conversion" if b else "MISSING"),
                **body_summary(m,stage),historical_payload_reference_kg=m.get("historical_reference_payload_kg"),
                installed_tool_mass="MISSING; independent of native flange",tool_payload_envelope="separate evidence in geu_v5_1/parameter_evidence.csv",
                robot_repeat_6d_records="MISSING in frozen USD snapshot; no measured field covariance",
                g_scale_check="PASS",production="BLOCKED")


def parameter_rows():
    out = []
    for j in range(30):
        if j < 24:
            i,d = divmod(j,4)
            basis = f"e_perp{(d%2)+1}: ascending Cartesian axes perpendicular to joint drive axis"
            target = f"before[{i}] @ Exp(xi_local)"
            kind = "assembly axis-normal location" if LENGTH[j] else "assembly axis orientation tilt"
            name = f"J{i+1}_{'shift' if LENGTH[j] else 'tilt'}{(d%2)+1}"
            scale = f"L_J{i+1}"
        else:
            basis = "XYZ"[(j-24)%3]
            target = "fk_flange @ Exp(xi_home)"
            kind = "effective flange/TCP home tangent"
            name = f"tip_{'shift' if LENGTH[j] else 'tilt'}_{basis}"
            scale = "L_tip"
        out.append(dict(index_1=j+1,index_0=j,name=name,physical_effect=kind,local_basis=basis,
                        belongs_to=f"joint {j//4+1}" if j<24 else "flange home",frame="local insertion frame",
                        math="rho = z*sigma" if LENGTH[j] else "phi = z*sigma",transform=target,
                        unit="mm" if LENGTH[j] else "rad",length=bool(LENGTH[j]),angle=not bool(LENGTH[j]),
                        geometry_scale=scale if LENGTH[j] else "none",previous_fixture_sigma=LEGACY_UNIT[j],
                        proposed_sigma="1000*alpha*"+scale+"(m)" if LENGTH[j] else "beta",
                        proposed_factor="alpha=[0.0001,0.0003,0.0009]" if LENGTH[j] else "beta_rad=[0.00003,0.00010,0.00030]",
                        source="USD joint frames + asset gauge; synthetic proportional tolerance" if LENGTH[j] else "synthetic angular tolerance",
                        status="SYNTHETIC_PROPOSED"))
    return out


def run(out,measured=None):
    out.mkdir(exist_ok=True,parents=True)
    with (DOCS/"geu_v5_1"/"stage_mass.jsonl").open(encoding="utf8") as f:
        stage = {r["path"]:r for line in f for r in [json.loads(line)]}
    live = {}
    if measured:
        with gzip.open(measured,"rt",encoding="utf8") as f:
            live = {r["path"]:r for line in f for r in [json.loads(line)]}
    frozen = load_representatives(DOCS/"geu_v5"/"split_manifest.json",DOCS/"geu_v5"/"evidence"/"usd_snapshot.json.gz")
    if live and set(live) != {g["path"] for g,_ in frozen}:
        raise ValueError("Fresh USD measurement set differs from frozen representatives")
    rows = [summarize(g,m,compile_chain(m),stage[m["path"]],live.get(m["path"],{})) for g,m in frozen]
    write_csv(out/"asset_measurement_summary.csv",rows)
    write_csv(out/"g_parameter_scale_mapping.csv",parameter_rows())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--measured",type=Path,help="Use pinned fresh USD geometry+drive measurements")
    a = p.parse_args()
    run(a.out,a.measured)

