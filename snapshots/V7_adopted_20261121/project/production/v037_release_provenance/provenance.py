"""Verify full code-manifest payloads and add the archived lineage of promoted nominally safe scenes."""
import collections
import hashlib
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROD=HERE.parent
sys.path.insert(0,str(PROD/"v032_freeze_audit"))
from verify import ROOT, OUT, NATIVE, UNION, read, write, require, now, sha

DIRECT={**NATIVE,"strict_v1_anchor033_boundary":"v033_frozen_boundary","strict_v1_gen034_reverse":"v034_reverse_workers"}
PROMOTED="strict_v1_verified_frozen_parent"

@lru_cache(maxsize=30)
def code(version):
    folder=PROD/version
    manifest=folder/"SHA256SUMS"
    payload=manifest.read_bytes()
    files={}
    for row in payload.decode().splitlines():
        digest,rel=row.split(maxsplit=1)
        rel=rel.strip().lstrip("*")
        path=(PROD.parent/rel if rel.startswith("production/") else folder/rel).resolve()
        require(folder.resolve() in path.parents, "unexpected code manifest path")
        require(sha(path.read_bytes())==digest, "code content no longer matches archive "+version+"/"+path.name)
        files[path.name]=digest
    return dict(code_manifest_sha256=sha(payload),files=files)

@lru_cache(maxsize=43)
def model_asset(model):
    raw=read(ROOT/"models"/(model+".json"))
    native=read(ROOT/"nominal_native"/(model+".json"))
    cooked=read(ROOT/"collision_assets"/(model+".json"))
    require(raw["asset_sha256"]==native["asset_sha256"]==cooked["asset_sha256"],"unmatched nominal asset")
    return raw["asset_sha256"]

def record(fid):
    new=read(ROOT/"receipts"/(fid+".json"))
    require(new["plan"]["physical_instance_id"]==fid, "ID")
    ver=new["version"]
    model=new["plan"]["model_key"]
    if ver in DIRECT:
        folder=DIRECT[ver]
        arc=code(folder)
        require(new["code_manifest_sha256"]==arc["code_manifest_sha256"],"generator manifest")
        require(new["registry_sha256"]==arc["files"]["registry.json"],"model registry")
        return ver,dict(version=folder,code_link="run_record",asset=model_asset(model))
    require(ver==PROMOTED,"unsupported source version")
    parent=new["plan"]["parent_fixed_scene_id"]
    orig=read(PROD/"receipts"/(parent+".json"))
    orig_ver=orig["version"]
    arc=code(orig_ver)
    require(new["parent_csv_sha256"]==orig["dataset"]["sha256"],"frozen archived CSV")
    require(model_asset(model)==new["source_asset_sha256"],"archived asset")
    if "code_manifest_sha256" in orig:
        require(orig["code_manifest_sha256"]==arc["code_manifest_sha256"],"original generator archive mismatch")
        registry=orig.get("registry_sha256",orig.get("source_registry_sha256"))
        require(registry==arc["files"]["registry.json"],"original generator registry mismatch")
        link="original_run_record"
    else:
        require(orig_ver=="v002","unexpected unlinked original generator")
        link="original_version_label_plus_verified_archived_code"
    return ver,dict(version=orig_ver,code_link=link,asset=model_asset(model))

def main():
    once="--once" in sys.argv
    while True:
        ids={p.stem for p in (OUT/"verified").glob("*.json")}
        counts=collections.Counter()
        versions=collections.Counter()
        scoped=collections.defaultdict(dict)
        unlinked=[]
        for fid in sorted(ids):
            v,trace=record(fid)
            counts[v]+=1
            versions[trace["version"]]+=1
            scoped[v][UNION[fid]["model_key"]]=trace["asset"]
            if trace["code_link"].startswith("original_version_label"):unlinked.append(fid)
        report=dict(utc=now(),sealed=len(ids),release_complete=ids==UNION.keys(),production_versions=counts,
                    original_generation_versions=versions,archives={v:code(v) for v in versions},assets_by_version=scoped,
                    originally_version_labeled_without_explicit_code_hash=unlinked,
                    original_v002_scope="Original run metadata records the version. The three archived program files have an independently verified SHA manifest. Data and native/collision receipts are fingerprinted again on strict acceptance.")
        write(OUT/("final_provenance.json" if report["release_complete"] else "provenance_progress.json"),report)
        print("PROVENANCE",len(ids),len(unlinked),flush=True)
        if once or report["release_complete"]:break
        time.sleep(120)
if __name__=="__main__":main()
