"""Produce per-body, physical configuration, and sampling coverage evidence."""
from collections import Counter, defaultdict
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import qmc

V5=Path(__file__).resolve().parents[1]/"geu_v5"
sys.path.insert(0,str(V5))
from asset_catalog import compile_chain, read_snapshot, rotation_delta
from geu_v5.physics import chain_frames
from geu_v5.mass import inspect_mass, aggregate_mass
from geu_v5.profiles import allocate,canonical_digest
from geu_v5.sampling import nominal_limits
from geu_v5.tasks import configuration_groups, split_groups


def csv_write(file,rows):
    keys=list(dict.fromkeys(x for r in rows for x in r))
    with file.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False,separators=(",",":")) if isinstance(v,(list,dict)) else v
                     for k,v in row.items()} for row in rows)


def mask_counts(rows):
    return Counter(r["decision"] for r in rows)


def signature(m,c,terms):
    mass,com=aggregate_mass(terms)
    pose,*_=chain_frames(np.zeros(6),c["before"],c["axes"],c["after"])
    world=(pose[:,:3,:3]@com[...,None])[...,0]+pose[:,:3,3]
    inertias=[(x["DiagonalInertia"],x.get("PrincipalAxes")) for x in m["body_properties"]]
    return dict(mass=mass, com_zero=world, inertia=inertias)


def difference(a,b,static_complete):
    mass=np.asarray(a["mass"])-b["mass"]
    center=np.asarray(a["com_zero"])-b["com_zero"]
    if not static_complete:
        static="unknown_incomplete"
    elif not np.allclose(mass,0,atol=1e-4,rtol=0) or not np.allclose(center,0,atol=1e-5,rtol=0):
        static="authored_mass_or_com_difference"
    else:
        static="same_within_resolution"
    return dict(static_difference=static,mass_by_owner_delta_kg=mass.tolist(),
                com_at_zero_delta_mm=(1000*np.linalg.norm(center,axis=1)).tolist(),
                inertia_authored_values_differ=a["inertia"]!=b["inertia"])


def precheck(group,m,c,bodies):
    row=dict(kinematic_model_id=group["signature"],model=m["label"],partition=group["partition"],
             nominal_test="BLOCKED",joint_mode_test="BLOCKED",q_checked=0,group_capacity="NOT RUN",
             full_four_category="NOT RUN",physical="BLOCKED",
             mass_topology="PASS" if all(not x["decision"].startswith("blocked") for x in bodies) else "BLOCKED")
    try:
        low,span=nominal_limits(np.deg2rad(np.array(m["audit"]["limits"],float)))
        q=low+span*(.035+.93*qmc.Sobol(6,scramble=True,seed=994).random_base2(9)[:400])
        p,*_=chain_frames(q,c["before"],c["axes"],c["after"])
        assert np.isfinite(p).all() and np.all((q>low)&(q<low+span))
        groups,eq,_=configuration_groups(q,("finite",)*6,span,set())
        assert len(set(eq.values()))==400
        row.update(q_checked=len(q),nominal_test="PASS",joint_mode_test="PASS")
        eligible={i:[(i,l,r) for l in range(6) for r in range(3)] for i in range(len(q))}
        f=split_groups(groups,eligible,692)
        row.update(group_capacity="PASS",fold_counts=[sum(len(groups[g]) for g in fold) for fold in f])
    except (ValueError,AssertionError) as error:
        row["reason"]=str(error) or "Invalid nominal fixture"
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path);p.add_argument("stage",type=Path);p.add_argument("manifest",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    models={m["path"]:m for m in read_snapshot(a.snapshot)["models"]}
    stages={m["path"]:m for m in map(json.loads,a.stage.read_text(encoding="utf8").splitlines())}
    manifest=json.loads(a.manifest.read_text(encoding="utf8"))
    audits=[];profiles=[];configs=[]
    for group in manifest["models"]:
        rep=group["path"]
        rows=[]
        for path in group["all_members"]:
            m=models[path]; stage=stages[path]; c=compile_chain(m)
            if "error" in stage:
                mass_rows,terms=inspect_mass(m)
            else:
                mass_rows,terms=inspect_mass(m,stage)
            for r in mass_rows:
                audits.append(dict(model=m["label"],asset=path,asset_sha256=m["audit"]["sha"],
                                   representative=path==rep,**r))
            rows.append((m,c,mass_rows,terms,signature(m,c,terms)))
        m0,c0,b0,_,s0=next(r for r in rows if r[0]["path"]==rep)
        configs.append(precheck(group,m0,c0,b0))
        candidates=[]
        for m,c,b,terms,s in rows:
            complete=not any(x["decision"].startswith("blocked") or x["stage_kg"] is None for x in b if x["owner"]!=-1)
            complete0=not any(x["decision"].startswith("blocked") or x["stage_kg"] is None for x in b0 if x["owner"]!=-1)
            cmp=difference(s,s0,complete and complete0)
            dp=float(1000*np.linalg.norm(c["zero_flange"][:3,3]-c0["zero_flange"][:3,3]))
            dr=float(rotation_delta(c["zero_flange"][:3,:3],c0["zero_flange"][:3,:3]))
            raw_hash=canonical_digest(m["body_properties"])
            static_hash=canonical_digest(dict(masses=np.round(s["mass"],6).tolist(),
                first_moment=np.round(s["com_zero"]*s["mass"][:,None],8).tolist(),
                status="complete_USD" if complete else "partial_USD"))
            dynamic_hash=canonical_digest(s["inertia"])
            profile_hash=canonical_digest(dict(fk=group["signature"],mass_com=static_hash,inertia_overview=dynamic_hash,
                work_window=m["audit"]["limits"],flange=np.round(c["zero_flange"],9).tolist(),
                reference_payload=m["historical_reference_payload_kg"]))
            flap="BLOCKED physical reference" if c["provisional_flange"] else "USD mapped; hardware cross-check pending"
            row=dict(kinematic_model_id=group["signature"],structural_cluster_id=group["structure"],
                     representative=m0["label"],source_model=m["label"],source_asset_id=m["path"],asset_sha256=m["audit"]["sha"],
                     physical_profile_id=profile_hash[:24],physical_profile_hash=profile_hash,
                     static_profile_hash=static_hash,dynamic_inertia_authored_hash=dynamic_hash,
                     raw_metadata_hash=raw_hash,raw_hash_differs_from_representative=raw_hash!=canonical_digest(m0["body_properties"]),
                     **cmp,limits_differ=m["audit"]["limits"]!=m0["audit"]["limits"],joint_limits_deg=m["audit"]["limits"],
                     flange_reference=c["flange_source"],flange_delta_mm=dp,flange_delta_rad=dr,
                     flange_reference_status=flap,mass_com_evidence_status="USD authored for all moving bodies" if complete else "BLOCKED",
                     payload_reference_kg=m["historical_reference_payload_kg"],
                     payload_differs_from_representative=m["historical_reference_payload_kg"]!=m0["historical_reference_payload_kg"],
                     payload_evidence_status="rated hints only; approved full envelope absent",
                     physical_evidence_source="pinned composed USD and MassAPI; manufacturer evidence register separate",
                     motion_mass_authored_kg=sum(t.mass_kg for t in terms),motion_bodies_included=len(terms),mass_decisions=dict(mask_counts(b)),
                     partition=group["partition"],original_roles=list(group["installations_by_role"]),
                     installed_by_role={},production_eligible=False,
                     exclusion="Missing model and tool/pose-specific qualified load, collision and parameter evidence")
            candidates.append(row)
        assert not allocate(group,candidates)
        profiles.extend(candidates)
    bpath=a.out/"bounded_metrics.json"
    if bpath.is_file():
        done=json.loads(bpath.read_text(encoding="utf8"))["installations"]
        for c in configs:
            trials=[r for r in done if r["model"]==c["model"]]
            if trials:
                c["full_four_category"]="PASS numerical" if len(trials)==4 and all(r["status"]=="PASS" for r in trials) else "FAIL or BLOCKED"
                c["observations_in_fixture"]=sum(r["observations"] for r in trials)
        installations=[]
        for r in done:
            s=r.get("sampling",{})
            installations.append(dict(model=r["model"],install=r.get("index"),seed=r.get("seed"),status=r["status"],
                       global_accepted=s.get("counts",{}).get("global",0),local_accepted=s.get("counts",{}).get("local",0),
                       boundary_accepted=s.get("counts",{}).get("boundary",0),high_torque_accepted=s.get("counts",{}).get("high_torque",0),
                       inverse_accepted=s.get("counts",{}).get("inverse",0),pairs=len(s.get("inverse_pairs",[])),
                       proposed_ik=s.get("attempts",{}).get("ik_attempts"),observations=r["observations"],q_sha256=r.get("q_sha256"),
                       physical="BLOCKED"))
        csv_write(a.out/"configuration_sampling_audit.csv",installations)
    csv_write(a.out/"gravity_mass_audit.csv",audits)
    csv_write(a.out/"physical_profile_mapping.csv",profiles)
    csv_write(a.out/"sampling_precheck_79.csv",configs)
    print(json.dumps(dict(bodies=len(audits),profiles=len(profiles),nominal_pass=sum(r["nominal_test"]=="PASS" for r in configs),
        mass_blocked=sum(r["mass_topology"]=="BLOCKED" for r in configs),
        flange_proxy=sum(r["flange_reference_status"].startswith("BLOCKED") and
              r["source_asset_id"] in {m["path"] for m in manifest["models"]} for r in profiles),
        static_difference=Counter(r["static_difference"] for r in profiles if
              r["source_asset_id"] not in {m["path"] for m in manifest["models"]}),
        profile_assigned=0),ensure_ascii=True))


if __name__=="__main__":
    main()

