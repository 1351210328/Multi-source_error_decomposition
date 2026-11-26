"""Seal verified strict scenes and independently test the two observation frames and task lineage."""
import argparse
import collections
import concurrent.futures
import datetime
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

PROD = Path(__file__).resolve().parents[1]
ROOT = PROD / "strict_v1"
OUT = ROOT / "freeze_audit_v1"
PLANS = {p.stem: {x["physical_instance_id"]: x for x in map(json.loads, p.read_text().splitlines())}
         for p in sorted((ROOT / "plans").glob("*.jsonl"))}
STANDARD = PLANS["qualified_standard4300"]
PILOT = PLANS["qualified_pilot430"]
UNION = {**PILOT, **STANDARD}
NATIVE = {"strict_v1_gen018": "v018_strict", "strict_v1_gen022": "v022_strict",
          "strict_v1_gen023": "v023_strict", "strict_v1_anchor021": "v021_anchor",
          "strict_v1_anchor024": "v024_anchor", "strict_v1_anchor027_pool": "v027_anchor_pool",
          "strict_v1_boundary028": "v028_boundary", "strict_v1_anchor031_tail": "v031_anchor_tail"}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write(path, data):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)

def read(path):
    return json.loads(path.read_bytes())

@lru_cache(maxsize=512)
def geometry(model, version):
    blob = (ROOT / "collision_assets" / (model + ".json")).read_bytes()
    if version in ("strict_v1_gen018", "strict_v1_verified_frozen_parent"):
        return sha(blob)
    tool_policy = PROD / "tool_pair_evidence" / (model + ".json")
    if tool_policy.exists():
        blob += tool_policy.read_bytes()
    wrist = PROD / "visual_wrist_assets" / (model + ".npz")
    if version not in ("strict_v1_gen022", "strict_v1_anchor021") and model in ("fanuc_m20_25_18d", "fanuc_cr_50f_16b"):
        blob += sha(wrist.read_bytes()).encode()
    return sha(blob)

def maxabs(a):
    return float(np.max(np.abs(a)))

def xyz(fields, values, template):
    return values[:, [fields.index(template.format(k)) for k in "xyz"]]

def single(fid):
    recfile = ROOT / "receipts" / (fid + ".json")
    payload = recfile.read_bytes()
    rec = json.loads(payload)
    dataset = rec["dataset"]
    model = dataset["robot_model"]
    parent = rec["plan"]["parent_fixed_scene_id"]
    expected = UNION[fid]
    require(expected["parent_fixed_scene_id"] == parent and expected["model_key"] == model, "plan mismatch")
    require(rec["plan"]["evaluation_splits"] == expected["parent_splits"], "parent partition mismatch")
    require(fid == "phys_" + sha(("strict_native_cooked_fcl_v1|" + parent).encode()), "physical ID drift")
    ver = rec["verification"]
    require(ver["native_replay"] == 1000 and ver["independent_counterfactual_conditions"] == 10, "native replay audit")
    version = rec["version"]
    require(geometry(model, version) == rec["geometry_sha256"], "geometry source fingerprint")
    if version in NATIVE:
        require(sha((PROD / NATIVE[version] / "SHA256SUMS").read_bytes()) == rec["code_manifest_sha256"], "generator version")
    raw = ROOT / "data" / (fid + ".csv")
    raw_bytes = raw.read_bytes()
    source = sha(raw_bytes)
    rows = dataset["rows"]
    require(source == dataset["sha256"] and len(raw_bytes) == dataset["bytes"], "raw table fingerprint/size")
    require(len(raw_bytes.split(b"\n", 1)[0].split(b",")) == dataset["columns"] == 119, "field count")
    require(raw_bytes.count(b"\n") == rows + 1, "raw row count")
    meta = {}
    digests = {}
    for d in ("scenes", "accepted", "base_views_v2", "fast_cache", "adapter_receipts"):
        part = (ROOT / d / (fid + ".json")).read_bytes()
        meta[d] = json.loads(part)
        digests[d] = sha(part)
    conf, accept, base, cache, adapt = (meta[k] for k in ("scenes", "accepted", "base_views_v2", "fast_cache", "adapter_receipts"))
    require(rec["scene_sha256"] == digests["scenes"] == cache["scene_config_sha256"], "scene config fingerprint")
    require(rec["acceptance_sha256"] == digests["accepted"], "collision receipt fingerprint")
    require(conf["data_sha256"] == accept["source_sha256"] == base["source_sha256"] == cache["source_sha256"] == adapt["source_sha256"] == source, "source chain")
    require(conf["physical_instance_id"] == accept["id"] == base["id"] == cache["physical_id"] == adapt["id"] == fid, "physical identity chain")
    require((accept["nominal_checks"], accept["actual_checks"], accept["nominal_collisions"], accept["actual_collisions"]) == (200, 1000, 0, 0), "collision state count")
    require(accept["status"] == "accepted" and accept["geometry_sha256"] == rec["geometry_sha256"], "accepted geometry identity")
    require(accept["minimum_link_origin_height_m"] >= .015-1.0e-6 and accept["minimum_tcp_height_m"] >= .03-1.0e-6, "floor")
    require(conf["rows"] == cache["rows"] == adapt["rows"] == rows and conf["unique_poses"] == 200, "row count chain")
    counts = np.asarray(conf["repeat_counts_per_pose"])
    require(counts.shape == (200,) and np.all((counts >= 1) & (counts <= 3)) and counts.sum() * 5 == rows, "repeat plan")
    mass = np.array([0, .1, .25, .4, .5])*expected["reference_payload_kg"]
    require(np.allclose(conf["payload_mass_levels_kg"], mass, rtol=0, atol=1e-9), "mass design")
    require(maxabs(np.asarray(conf["payload_com_flange_mm"])-[0,0,50]) < 1e-9, "reference COM")
    require(base["native_conditions"] == 1000 and adapt["tasks"] == 6 and len(set(adapt["profiles"])) == 6, "views")
    require(adapt["split"] == expected["parent_splits"]["seen_model_scene_holdout"], "official support/query partition")
    require(adapt["adapter_sha256"] == cache["adapter_sha256"], "task builder identity")
    arrays = {}
    for d in ("base_views_v2", "fast_cache"):
        filepath = ROOT / d / (fid + ".npz")
        require(sha(filepath.read_bytes()) == meta[d]["artifact_sha256"], d + " NPZ fingerprint")
        with np.load(filepath, allow_pickle=False) as bundle:
            arrays[d] = {k: bundle[k] for k in bundle.files}
    b, c = arrays["base_views_v2"], arrays["fast_cache"]
    require(str(b["physical_id"]) == str(c["scene"]) == fid and str(b["scene_csv_sha256"]) == str(c["source"]) == source, "binary identity")
    require(b["source_order"].tolist() == ["installation","joint","payload","unknown"], "source order")
    for bn, cn in (("row_pose_index","pose"), ("row_load_index","mass"), ("row_repeat_index","repeat")):
        require(np.array_equal(b[bn], c[cn]), "coordinate view row correspondence " + bn)
    require(np.array_equal(np.bincount(5*c["pose"].astype(int)+c["mass"], minlength=1000).reshape(200,5), np.tile(counts[:, None], (1,5))), "mass-repeat distribution")
    require(len(set(zip(c["pose"], c["mass"], c["repeat"]))) == rows, "unique observations")
    require(np.allclose(c["load_values"],mass,rtol=0,atol=1e-9) and np.allclose(b["payload_mass_kg"],mass,rtol=0,atol=1e-9), "binary mass")
    values = c["values"]
    fields = c["fields"].tolist()
    require(np.isfinite(values).all(), "non-finite raw value")
    base_closure = maxabs(b["total_position_mean_mm"] - b["source_position_mean_mm"].sum(axis=2))
    angle_closure = maxabs(b["total_orientation_rotvec_deg"] - b["source_orientation_rotvec_deg"].sum(axis=2))
    require(base_closure < 1e-6 and angle_closure < 1e-7, "actual base closure")
    obs = xyz(fields, values, "tcp_position_actual_{}_mm")-xyz(fields, values, "tcp_position_ideal_{}_mm")
    parts = sum(xyz(fields, values, "position_error_"+name+"_{}_mm") for name in ("installation","joint","payload","unknown"))
    world_closure = maxabs(obs-parts)
    require(world_closure < 2e-6, "scene observed position closure")
    average = float(np.linalg.norm(obs,axis=1).mean())
    mean_ratio = abs(average/dataset["target_mean_error_norm_mm"]-1)
    require(mean_ratio <= .01000001 and abs(average-dataset["observed_mean_error_norm_mm"]) < 1e-6, "fixed-scene observed mean")
    task_hash = sha((ROOT / adapt["task_file"]).read_bytes())
    require(task_hash == adapt["task_sha256"], "task view fingerprint")
    digests.update(raw=source, physical_receipt=sha(payload), base_npz=base["artifact_sha256"], cache_npz=cache["artifact_sha256"], task_file=task_hash)
    answer = dict(physical_id=fid, parent_fixed_scene_id=parent, robot_model=model, version=version,
                  rows=rows, splits=expected["parent_splits"], standard=fid in STANDARD, pilot=fid in PILOT,
                  mean_relative_difference=mean_ratio, scene_observed_closure_max_mm=world_closure,
                  actual_base_mean_closure_max_mm=base_closure, actual_base_orientation_closure_max_deg=angle_closure,
                  digests=digests, verified_utc=now())
    write(OUT/"verified"/(fid+".json"),answer)

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--once",action="store_true")
    pa.add_argument("--limit",type=int)
    ar=pa.parse_args()
    require((len(STANDARD),len(PILOT),len(UNION))==(4300,430,4305),"expected coverage")
    require(len({r["parent_fixed_scene_id"] for r in UNION.values()})==len(UNION),"cross-plan alias")
    for f in STANDARD.keys()&PILOT.keys():
        require(STANDARD[f]["parent_splits"] == PILOT[f]["parent_splits"],"cross-plan partition mismatch")
    tried=set()
    while True:
        complete={p.stem for p in (OUT/"verified").glob("*.json")}
        ids={p.stem for p in (ROOT/"adapter_receipts").glob("*.json")}
        ids.intersection_update(p.stem for p in (ROOT/"fast_cache").glob("*.json"))
        pending=sorted(ids-complete-tried)
        if ar.limit:
            pending=pending[:ar.limit]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            active={pool.submit(single,f):f for f in pending}
            for future in concurrent.futures.as_completed(active):
                fid=active[future]
                try:
                    future.result()
                except Exception as err:
                    write(OUT/"errors"/(fid+".json"),dict(utc=now(),id=fid,error=repr(err),traceback=traceback.format_exc()))
                    print("FAILED",fid,repr(err),flush=True)
                tried.add(fid)
        complete={p.stem for p in (OUT/"verified").glob("*.json")}
        write(OUT/"progress.json",dict(utc=now(),sealed=len(complete),standard=len(complete&STANDARD.keys()),pilot=len(complete&PILOT.keys()),planned=len(UNION)))
        print("VERIFIED",len(complete),"of",len(UNION),flush=True)
        if complete == UNION.keys() or ar.once:
            break
        time.sleep(30)
if __name__=="__main__":
    main()
