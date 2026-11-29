"""Compare authored mass gravity with PhysX and an independent energy oracle."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

V5=Path(__file__).resolve().parents[1]/"geu_v5"
sys.path.insert(0,str(V5))
import numpy as np
from scipy.optimize import root
from scipy.spatial.transform import Rotation
from asset_catalog import compile_chain, read_snapshot, rotation_delta
from bounded_validation import setup, GRAVITY, TOOL_FIXTURE_COM_M, TOOL_FIXTURE_KG
from geu_v5.mass import MovingMass, aggregate_mass, explicit_torques, flange_point, inspect_mass, potential_energy
from geu_v5.physics import chain_frames, chart_log, gravity_torques, pose, solve_static

ABS_NM=.08
REL_NM=2e-4
AGG_NM=2e-9
ENERGY_NM=5e-5
FD_STEP=1e-5
E_Q_RAD=2e-8


def native_tforms(rows):
    raw=np.array(rows)
    return pose(raw[...,:3],Rotation.from_quat(raw[...,3:].reshape(-1,4)).as_matrix().reshape(raw.shape[:-1]+(3,3)))


def peak_delta(a,b):
    return float(np.max(np.abs(a-b)))


def verify(m,stage,native):
    c=compile_chain(m)
    rows, fixed=inspect_mass(m,stage)
    cases=native["cases"]
    q=np.array([x["q"] for x in cases])
    native_frames=native_tforms([x["transforms_xyzw"] for x in cases])
    ids={name:i for i,name in enumerate(native["link_names"])}
    src=[p["path"] for p in m["body_properties"]]
    masses=np.array(native["masses_kg"])
    centers=np.array(native["coms_local_m"])
    actual=np.array([x["torques_Nm"] for x in cases])
    terminal=ids[m["usd"]["tip"].rsplit("/",1)[-1]]
    base=ids[m["usd"]["base"].rsplit("/",1)[-1]]
    b,a,o=chain_frames(q,c["before"],c["axes"],c["after"])
    base_w=native_frames[:,base]
    local_up=np.swapaxes(base_w[:,:3,:3],-1,-2)@GRAVITY
    assert np.max(np.abs(local_up-GRAVITY))<1e-6
    native_fk=np.linalg.inv(base_w)@native_frames[:,terminal]@c["flange"]
    expected=b[:,-1]@c["flange"]
    all_terms=list(fixed)
    inferred=[]; unmodeled=[]
    by_path={x["path"]:x for x in m["body_properties"]}
    for row in rows:
        if row["decision"]!="blocked_attachment_state":
            continue
        name=row["path"].rsplit("/",1)[-1]
        prop=by_path[row["path"]]
        k=ids.get(name)
        if k is None or prop["Mass"] is None or prop["CenterOfMass"] is None:
            unmodeled.append(row["path"])
            continue
        relative=np.linalg.inv(native_frames[:,terminal])@native_frames[:,k]
        tf=relative[0]
        pos_variation=peak_delta(relative[:,:3,3],tf[:3,3])
        rot_variation=float(max(rotation_delta(relative[:,:3,:3],tf[:3,:3])))
        deviation=peak_delta(np.asarray(prop["CenterOfMass"]),centers[k])
        massdev=abs(prop["Mass"]-masses[k])
        if pos_variation>1e-5 or rot_variation>1e-5 or deviation>1e-5 or massdev>1e-5:
            unmodeled.append(row["path"])
            continue
        center=tf[:3,:3]@np.asarray(prop["CenterOfMass"])+tf[:3,3]
        all_terms.append(MovingMass(row["path"],5,prop["Mass"],center))
        inferred.append(dict(path=row["path"],pose_variation_xyz_m=pos_variation,pose_variation_rad=rot_variation,
                             com_delta_m=deviation,mass_delta_kg=float(massdev),relative_to_terminal=tf.tolist()))
    old_terms=[t for t in fixed if t.path in {x["body1"] for x in m["usd"]["axes"]}]
    bare=explicit_torques(b,a,o,old_terms,GRAVITY)
    approved_fixed=explicit_torques(b,a,o,fixed,GRAVITY)
    full=explicit_torques(b,a,o,all_terms,GRAVITY)
    mass,com=aggregate_mass(all_terms)
    archived=gravity_torques(b,a,o,mass,com,expected,np.array(0.),np.zeros(3),GRAVITY)
    numerical=[]
    for j in range(6):
        dq=np.eye(6)[j]*FD_STEP
        up=potential_energy(chain_frames(q+dq,c["before"],c["axes"],c["after"])[0],all_terms,GRAVITY)
        down=potential_energy(chain_frames(q-dq,c["before"],c["axes"],c["after"])[0],all_terms,GRAVITY)
        numerical.append((down-up)/(2*FD_STEP))
    oracle=np.stack(numerical,axis=-1)
    aggregate_error=peak_delta(full,archived)
    energy_error=peak_delta(full,oracle)
    engine_error=peak_delta(full,actual)
    relative=float(np.linalg.norm(full-actual)/np.linalg.norm(actual))
    acc_check=None
    if native["accessory_link"]:
        extra=next(x for x in fixed if x.path.endswith("/"+native["accessory_link"]))
        dm=MovingMass(extra.path,extra.owner,native["accessory_delta_mass_kg"],extra.com_owner_m)
        dt=explicit_torques(b,a,o,[dm],GRAVITY)
        a1=np.array([x["accessory_delta_Nm"] for x in cases])
        acc_check=dict(max_abs_Nm=peak_delta(dt,a1),relative_l2=float(np.linalg.norm(dt-a1)/np.linalg.norm(a1)),
                       native_delta_mass_kg=dm.mass_kg)
    return dict(model=m["label"],asset_sha256=m["audit"]["sha"],cases=len(q),
                status="PASS" if not unmodeled and engine_error<ABS_NM and relative<REL_NM and aggregate_error<AGG_NM and energy_error<ENERGY_NM else "FAIL",
                physical_production="BLOCKED",raw_bodies=len(rows),old_moving_bodies=len(old_terms),
                fixed_graph_included=len(fixed),fixed_attached_included=sum(r["fixed_satellite"] and r["decision"]=="included_authored" for r in rows),
                measured_locked_moving_bodies=len(inferred),locked=inferred,unmodeled=unmodeled,
                excluded=[dict(path=r["path"],reason=r["decision"]) for r in rows if r["decision"].startswith("excluded")],
                movement_mass_old_kg=sum(t.mass_kg for t in old_terms),fixed_graph_mass_kg=sum(t.mass_kg for t in fixed),
                movement_mass_verified_configuration_kg=float(mass.sum()),tool_additional_in_engine_kg=0.,payload_in_engine_kg=0.,
                nominal_fk_position_mm=float(1000*np.max(np.linalg.norm(native_fk[:,:3,3]-expected[:,:3,3],axis=1))),
                nominal_fk_rotation_rad=float(np.max(rotation_delta(native_fk[:,:3,:3],expected[:,:3,:3]))),
                old_to_fixed_max_Nm=peak_delta(bare,approved_fixed),old_to_all_max_Nm=peak_delta(bare,full),
                old_to_engine_max_Nm=peak_delta(bare,actual),explicit_aggregate_max_Nm=aggregate_error,energy_gradient_max_Nm=energy_error,
                engine_max_abs_Nm=engine_error,engine_relative_l2=relative,accessory_mass_delta_test=acc_check)


def elasticity(m,stage):
    c,limits,_,_,rating,k=setup(m,stage)
    _,terms=inspect_mass(m,stage)
    tool=flange_point("fixture-fixed-tool",TOOL_FIXTURE_KG,TOOL_FIXTURE_COM_M,c["flange"])
    q=limits[:,0]+(limits[:,1]-limits[:,0])*[.35,.58,.45,.59,.42,.39]
    cases=[("arm_self",terms,0,0),("fixed_tool",[*terms,tool],0,0),
           ("payload_A",[*terms,tool,flange_point("payload",.25*rating,[0,0,.04],c["flange"])],.25*rating,0),
           ("payload_B",[*terms,tool,flange_point("payload",.25*rating,[.03,.025,.06],c["flange"])],.25*rating,0),
           ("tilt",[*terms,tool,flange_point("payload",.25*rating,[.03,.025,.06],c["flange"])],.25*rating,25)]
    out=[]
    for label,bodies,mass,tilt in cases:
        mount=pose(np.zeros(3),Rotation.from_euler("y",tilt,degrees=True).as_matrix())
        read=lambda x:chain_frames(q+x,c["before"],c["axes"],c["after"],mount)
        force=lambda x:explicit_torques(*read(x),bodies,GRAVITY)
        def V(x):
            return potential_energy(read(x)[0],bodies,GRAVITY)+.5*np.dot(k*x,x)
        def fd(x):
            eye=np.eye(6)*FD_STEP
            return np.array([(V(x+dx)-V(x-dx))/(2*FD_STEP) for dx in eye])
        fitted,metrics=solve_static(force,np.diag(k),(6,))
        test=root(fd,np.zeros(6),method="hybr",options={"xtol":1e-8})
        qerr=peak_delta(fitted,test.x)
        t0=read(np.zeros(6))[0][-1]@c["flange"]
        t1=read(fitted)[0][-1]@c["flange"]
        t2=read(test.x)[0][-1]@c["flange"]
        pose_diff=chart_log(t1@np.linalg.inv(t2))
        out.append(dict(case=label,status="PASS" if qerr<E_Q_RAD and float(np.max(np.abs(fd(test.x))))<ENERGY_NM else "FAIL",
                        added_fixed_tool_kg=TOOL_FIXTURE_KG if label!="arm_self" else 0.,payload_kg=mass,base_tilt_deg=tilt,
                        exact_engine_gravity_is_not_elastic_validation=True,root_reports_success=bool(test.success),
                        potential_stationarity_Nm=float(np.max(np.abs(fd(test.x)))),joint_solution_max_rad=qerr,
                        equilibrium=metrics,gravitational_torques_Nm=force(np.zeros(6)).tolist(),
                        joint_d_rad=fitted.tolist(),tcp_deformation_mm_rad=chart_log(t1@np.linalg.inv(t0)).tolist(),
                        tcp_solver_difference_mm_rad=pose_diff.tolist()))
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path);p.add_argument("stage",type=Path);p.add_argument("native",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    models={x["label"]:x for x in read_snapshot(a.snapshot)["models"]}
    stages={x["path"]:x for x in map(json.loads,a.stage.read_text(encoding="utf8").splitlines())}
    parts=[]; elastic={}
    for n in json.loads(a.native.read_text(encoding="utf8")):
        if "cases" not in n:
            parts.append(n)
            continue
        m=models[n["model"]];s=stages[m["path"]]
        parts.append(verify(m,s,n))
        if n["model"]!="COBOTTA PRO 1300":
            elastic[n["model"]]=elasticity(m,s)
    result=dict(thresholds=dict(absolute_Nm=ABS_NM,relative_l2=REL_NM,aggregation_Nm=AGG_NM,energy_Nm=ENERGY_NM,
                      elastic_joint_rad=E_Q_RAD,fd_step_rad=FD_STEP),
                scope="USD gravity and numerical elastic fixture; not measured industrial stiffness",
                probes=parts,elastic_independent=elastic)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for x in parts:
        print(x["model"],x["status"],x.get("engine_max_abs_Nm"),x.get("old_to_all_max_Nm"),x.get("unmodeled"))


if __name__=="__main__":
    main()

