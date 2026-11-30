"""Validate a signed v5.2 release before any future production dispatch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"geu_v5"))
from geu_v5.production import ProductionBlocked, verify_owner_approval
from random_field import Field
from representatives import frozen_manifest

REQUIRED_CHECKS = {
    "regression","identifiability","six_load_envelope","collision_clearance",
    "engine_qualification","reproducibility","storage","recovery",
}
EVIDENCE = {"flange","mass_com","tool","payload","G","E","R"}


def read_json(raw):
    def fail(token):
        raise ValueError(f"Nonfinite JSON value: {token}")
    return json.loads(raw,parse_constant=fail)


def require_production(root, config, receipt):
    try:
        raw = config.read_bytes()
        state = read_json(raw)
        if state.get("version")!="5.2" or state["mode"]!="production":
            raise ProductionBlocked("v5.2 release is not in production mode")
        if state["gates"]!={"A":"PASS","B":"PASS","C":"PASS"}:
            raise ProductionBlocked("All three gates must pass")
        if any(state["checks"].get(name)!="PASS" for name in REQUIRED_CHECKS):
            raise ProductionBlocked("Required engineering verification is incomplete")
        parameters=state["parameters"]
        if set(parameters)!={"G","E","R"}:
            raise ProductionBlocked("Production configuration must contain exactly G, E and R")
        for key,item in parameters.items():
            if item["grade"] not in ("A","B") or not item["source"] or not item["distribution"]:
                raise ProductionBlocked(f"Unqualified parameter evidence: {key}")
        field=parameters["R"]
        Field(field["kernel"],tuple(field["length"]),tuple(map(tuple,field["covariance"])))
        published=state["file_sha256"]
        payload_names={"split_manifest.json","representative_release.json","parameter_evidence.csv","runner_manifest.json"}
        if set(published)!=payload_names:
            raise ProductionBlocked("Incomplete release digests")
        files={name:(root/name).read_bytes() for name in payload_names}
        if any(sha256(data).hexdigest()!=published[name] for name,data in files.items()):
            raise ProductionBlocked("Release file hash mismatch")
        manifest=frozen_manifest(files["split_manifest.json"])
        registry=read_json(files["representative_release.json"])
        planned={m["signature"]:m for m in manifest["models"]}
        found=set()
        for row in registry:
            model=planned[row["nominal_fk"]]
            if (row["nominal_fk"] in found or row["asset"]!=model["path"]
                    or row["structure"]!=model["structure"] or row["partition"]!=model["partition"]
                    or set(row["evidence"])!=EVIDENCE
                    or any(v not in ("A","B") for v in row["evidence"].values())
                    or row["eligible"] is not True):
                raise ProductionBlocked("A representative has missing evidence or an invalid asset assignment")
            found.add(row["nominal_fk"])
        if found!=set(planned):
            raise ProductionBlocked("Full production requires all 79 representative assets")
        verify_owner_approval(receipt,raw,"geu-v5.2-ger-full-production")
        return tuple(registry)
    except ProductionBlocked:
        raise
    except (OSError,ValueError,TypeError,KeyError,AttributeError,IndexError) as error:
        raise ProductionBlocked(f"Malformed, missing or unqualified release input ({type(error).__name__})") from error


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("release",type=Path)
    parser.add_argument("config",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    try:
        require_production(args.release,args.config,args.receipt)
    except ProductionBlocked as error:
        parser.exit(2,f"BLOCKED {error}\n")
    print("Preflight PASS")

