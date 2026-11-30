"""Production preflight with signed, content-bound approval and deny-by-default."""
from __future__ import annotations

import argparse
import base64
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

# Enrollment requires a reviewed release. A request cannot supply its own key.
OWNER_PUBLIC_KEYS = {}
PARAMETERS = frozenset({"G","E","U","robot_repeat","sensor_noise"})
CHECKS = frozenset({"defined_reconstruction","frozen_partitions","identifiability_record",
                    "regression","reproducible","storage_test","recovery_test",
                    "collision_clearance","six_load_envelope","engine_qualification"})
EVIDENCE = frozenset({"flange","mass_com","tool","payload","G","E","U","robot_repeat","sensor_noise"})
FILES = frozenset({"split_manifest.json","physical_profile_mapping.csv","parameter_evidence.csv","runner_manifest.json"})
FROZEN_SPLIT_SHA256 = "50cddb8cc235ad47c026f0ea74da97e26bdeb9dca92a47dbd5828a64690d3821"


class ProductionBlocked(RuntimeError):
    pass


def _reject_nonfinite(name):
    raise ValueError(f"Non-finite JSON constant {name}")


def _nonnull(value):
    if value is None or isinstance(value,bool):
        return False
    if isinstance(value,str):
        return bool(value.strip()) and value.strip().lower() not in {"null","missing","fixture","synthetic","blocked","pending"}
    if isinstance(value,(list,dict)):
        return bool(value) and all(_nonnull(x) for x in (value.values() if isinstance(value,dict) else value))
    return isinstance(value,(int,float))


def check_state(state):
    """Machine checks are conjunctive. Missing flags and unknown statuses deny."""
    fail=[]
    for gate in ("A","B","C"):
        if state.get("gates",{}).get(gate)!="PASS":
            fail.append(f"gate {gate} has no PASS")
    if state.get("mode")!="production" or state.get("diagnostic_parameters") is not False:
        fail.append("mode is not a production configuration")
    params=state.get("parameters",{})
    for key in sorted(PARAMETERS):
        p=params.get(key,{})
        if p.get("grade") not in ("A","B") or not _nonnull(p.get("value")) or not _nonnull(p.get("record")):
            fail.append(f"physical parameter {key} is unqualified")
    for key in sorted(CHECKS):
        if state.get("checks",{}).get(key)!="PASS":
            fail.append(f"required check {key} has no PASS")
    assets=state.get("approved_profiles",[])
    if not isinstance(assets,list) or not assets:
        fail.append("empty or invalid approved profile list")
        assets=[]
    model_partitions={};structures={};profiles=set()
    for a in assets:
        fk=a.get("kinematic_model_id")
        st=a.get("structural_cluster_id")
        part=a.get("partition")
        ident=a.get("physical_profile_id")
        if (not all(_nonnull(x) for x in (fk,st,ident)) or part not in {"ID","OOD"} or
                ident in profiles or a.get("production_eligible") is not True or
                any(a.get("evidence",{}).get(k) not in ("A","B") for k in EVIDENCE)):
            fail.append("a physical profile is incomplete, duplicated or unqualified")
            continue
        profiles.add(ident)
        if fk in model_partitions and model_partitions[fk]!=part or st in structures and structures[st]!=part:
            fail.append("asset structure crosses ID/OOD")
        model_partitions[fk]=part
        structures[st]=part
    if set(state.get("file_sha256",{}))!=FILES:
        fail.append("release files are not pinned")
    return fail


def _validate_manifest(files,state):
    if sha256(files["split_manifest.json"]).hexdigest()!=FROZEN_SPLIT_SHA256:
        raise ProductionBlocked("release tries to change the frozen v5 partition")
    manifest=json.loads(files["split_manifest.json"])
    mapping={m["signature"]:m for m in manifest["models"]}
    rows=list(csv.DictReader(files["physical_profile_mapping.csv"].decode("utf-8-sig").splitlines()))
    profiles={(r["kinematic_model_id"],r["physical_profile_id"]):r for r in rows if r["production_eligible"]=="True"}
    actual={}
    for m in mapping.values():
        for role,slot in m["installations_by_role"].items():
            if (m["partition"]=="OOD") != (role=="Test-OOD"):
                raise ProductionBlocked("role and kinematic partition disagree")
            for i in slot:
                key=(m["signature"],i)
                if key in actual:
                    raise ProductionBlocked("one installation occurs in multiple splits")
                actual[key]=role
    for a in state["approved_profiles"]:
        m=mapping.get(a["kinematic_model_id"],{})
        p=profiles.get((a["kinematic_model_id"],a["physical_profile_id"]),{})
        if (m.get("structure")!=a["structural_cluster_id"] or m.get("partition")!=a["partition"]
                or p.get("structural_cluster_id")!=a["structural_cluster_id"] or p.get("partition")!=a["partition"]):
            raise ProductionBlocked("profile is not an eligible member of its frozen partition")


def verify_owner_approval(receipt_path,state_bytes,scope):
    """Authenticate the exact readiness bytes for the requested release scope."""
    approvals=json.loads(receipt_path.read_text(encoding="utf8"))
    msg=approvals["assertion"]
    key=OWNER_PUBLIC_KEYS.get(approvals["owner_key"])
    valid_until=datetime.fromisoformat(msg["valid_until"])
    if (key is None or msg.get("scope")!=scope
            or msg.get("readiness_sha256")!=sha256(state_bytes).hexdigest()
            or valid_until.tzinfo is None or valid_until<=datetime.now(timezone.utc)):
        raise ProductionBlocked("missing or invalid signed project-owner authorization")
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        (d/"owner.pub").write_bytes(key)
        (d/"document").write_bytes(json.dumps(msg,sort_keys=True,separators=(",",":")).encode())
        (d/"signature").write_bytes(base64.b64decode(approvals["signature"],validate=True))
        run=subprocess.run(["openssl","pkeyutl","-verify","-rawin","-pubin",
            "-inkey",str(d/"owner.pub"),"-in",str(d/"document"),"-sigfile",str(d/"signature")],
            capture_output=True,check=False)
        if run.returncode:
            raise ProductionBlocked("project-owner signature failure")


def require_production(root, status_path, receipt_path):
    """Fail before production work or output creation. Verify release bytes and scope."""
    try:
        state_bytes=status_path.read_bytes()
        state=json.loads(state_bytes,parse_constant=_reject_nonfinite)
        failed=check_state(state)
        if failed:
            raise ProductionBlocked("; ".join(failed))
        files={name:(root/name).read_bytes() for name in FILES}
        for name,expected in state["file_sha256"].items():
            if sha256(files[name]).hexdigest()!=expected:
                raise ProductionBlocked(f"release file hash mismatch: {name}")
        _validate_manifest(files,state)
        verify_owner_approval(receipt_path,state_bytes,"geu-v5.1-full-production")
        return tuple(state["approved_profiles"])
    except ProductionBlocked:
        raise
    except (OSError,ValueError,TypeError,IndexError,AttributeError,KeyError) as error:
        raise ProductionBlocked(f"Malformed or missing release input ({type(error).__name__})") from error


def main():
    p=argparse.ArgumentParser()
    p.add_argument("release_files",type=Path);p.add_argument("readiness",type=Path);p.add_argument("authorization",type=Path)
    args=p.parse_args()
    try:
        require_production(args.release_files,args.readiness,args.authorization)
    except ProductionBlocked as error:
        p.exit(2,f"BLOCKED {error}\n")
    # This release ships the preflight only. An approved, separately deployed
    # worker must call require_production before writer creation or scheduling.
    print("Preflight PASS")


if __name__=="__main__":
    main()

