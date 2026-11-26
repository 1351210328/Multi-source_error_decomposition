"""Compare the closed-error oracle feasibility envelope with actual model hit counts."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.world_sources_v4.data.world_data import inventory, scene_ids
from experiments.world_sources_v4.budgets.world_budget import BUDGETS

AXES = ["X_mm", "Y_mm", "Z_mm", "rotX_deg", "rotY_deg", "rotZ_deg"]
SOURCES = ["installation", "joint", "payload", "unknown"]
EVENTS = [*AXES, "all_12_position_components", "all_12_orientation_components", "all_24_components"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_events(pass_axes):
    # pass_axes [support_budget, physical_query, six_axes]
    joint_checks = [pass_axes[:, :, sl].all(2).sum(1) for sl in (slice(0,3), slice(3,6), slice(None))]
    return np.concatenate([pass_axes.sum(1), np.stack(joint_checks, axis=-1)], axis=-1)


def scored(residual, maxima, tolerance):
    # Exactly four sources, e_i = prediction_i - truth_i, sum e_i = fixed total residual.
    # If abs(sum e_i) <= 4t, assigning the oracle e_i = sum e_i/4 realizes feasibility.
    if residual.shape != maxima.shape or residual.ndim != 3 or residual.shape[2] != 6:
        raise ValueError("Invalid total or source-max shape")
    if not np.isfinite(residual).all() or not np.isfinite(maxima).all() or (maxima < 0).any():
        raise ValueError("Invalid residuals")
    allowed = np.abs(np.asarray(residual,dtype=np.float64)) <= 4*tolerance
    reached = np.asarray(maxima,dtype=np.float64) <= tolerance
    ac = [allowed[:, :, sl].all(2) for sl in (slice(0,3),slice(3,6),slice(None))]
    bc = [reached[:, :, sl].all(2) for sl in (slice(0,3),slice(3,6),slice(None))]
    inconsistent = np.concatenate([(reached&~allowed).sum(1),
                                   np.stack([(b&~a).sum(1) for b,a in zip(bc,ac)],-1)],axis=-1)
    return count_events(allowed), count_events(reached), inconsistent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["development", "calibration"])
    p.add_argument("--method", choices=["parent", "candidate", "refinement_off"], default="parent")
    p.add_argument("--cache", type=Path)
    p.add_argument("--threshold", type=Path, default=HERE.parent/"threshold/locked_thresholds.json")
    args = p.parse_args()
    threshold = json.loads(args.threshold.read_bytes())
    t = np.repeat([float(threshold["position_threshold_mm"]), float(threshold["orientation_threshold_deg"])],3)
    if not np.isfinite(t).all() or min(t) < 0:
        raise ValueError("Enter finite, nonnegative globally locked thresholds")
    base = args.cache or (HERE.parent/"threshold/scenes" if args.split=="development"
                          else HERE/("calibration_"+args.method)/"scenes")
    if args.split == "development":
        index = args.threshold.parent/"cache_manifest.csv"
        if sha(index) != threshold["cached_rows_manifest_sha256"]:
            raise ValueError("Development residual index differs from threshold release")
        with index.open(encoding="utf-8", newline="") as f:
            anchored = {r["physical_id"]:r["residual_cache_sha256"] for r in csv.DictReader(f)}
    else:
        seal = json.loads((base.parent/"complete.json").read_bytes())
        if seal.get("status") != "passed" or sha(base.parent/"protocol.json") != seal["protocol_sha256"]:
            raise ValueError("Calibration residual protocol differs")
        anchored = seal["files"]
    ids = scene_ids(args.split)
    if set(ids) != set(anchored):
        raise ValueError("Candidate cache and frozen physical split differ")
    audit = inventory()
    upper = np.zeros((len(BUDGETS),len(EVENTS)),dtype=np.int64)
    achieved = upper.copy()
    violations = upper.copy()
    singles = np.zeros((len(BUDGETS),4,6),dtype=np.int64)
    files = {}
    n = 0
    all_have_single = True
    for fid in ids:
        path = base/(fid+".npz")
        with np.load(path,allow_pickle=False) as z:
            residual = z["residual"]
            nscene = audit[fid]["rows"]
            if residual.shape != (len(BUDGETS),nscene,6):
                raise ValueError("Coverage differs for "+fid)
            if "budgets" in z and list(z["budgets"])!=list(BUDGETS):
                raise ValueError("Support budget order differs")
            if "scene" in z and str(z["scene"])!=fid:
                raise ValueError("Physical identity differs")
            maxima = z["source_max_abs"]
            a,b,c = scored(residual,maxima,t)
            upper += a
            achieved += b
            violations += c
            if "source_abs" in z:
                src = z["source_abs"]
                if src.shape != (len(BUDGETS),nscene,4,6) or not np.array_equal(src.max(2),maxima):
                    raise ValueError("Source maxima differ")
                singles += (src<=t).sum(1)
            else:
                all_have_single = False
            files[fid]=sha(path)
            if files[fid] != anchored[fid]:
                raise ValueError("Cache differs from registered source for " + fid)
            n+=nscene
    def record(uc, bc, ic, sc, denominator):
        data = {"query_budget_evaluations":int(denominator),
                "upper_bound_counts":uc.tolist(), "upper_bound_rates":(uc/denominator).tolist(),
                "actual_joint_counts":bc.tolist(), "actual_joint_rates":(bc/denominator).tolist(),
                "actual_hits_outside_exact_closure_bound":ic.tolist()}
        if all_have_single:
            data.update(actual_individual_source_axis_counts=sc.tolist(),actual_individual_source_axis_rates=(sc/denominator).tolist())
        return data
    result = {
        "split":args.split,"method":args.method,"physical_scenes":len(ids),"unique_physical_rows":n,"event_order":EVENTS,
        "source_order":SOURCES,"individual_axis_order":AXES,"threshold_digest":sha(args.threshold),"t_by_axis":t.tolist(),
        "threshold_source":str(args.threshold.relative_to(ROOT)) if args.threshold.is_relative_to(ROOT) else str(args.threshold),
        "cache_digest":hashlib.sha256(json.dumps(files,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
        "closed_oracle_definition":"Existence of four errors in [-t,t] with the observed total residual; simultaneous on the requested axes. No true source labels enter this ceiling.",
        "actual_definition":"All four predicted source errors must be within t on each requested axis for the same physical query. Single actual rates count each (source,axis) separately.",
        "denominator":"Pooled physical queries, including zero and near-zero total residuals, once per budget; all_budgets weights the six support budgets equally on the same repeated queries.",
        "budgets":{str(budget):record(upper[k],achieved[k],violations[k],singles[k],n) for k,budget in enumerate(BUDGETS)},
        "all_budgets":record(upper.sum(0),achieved.sum(0),violations.sum(0),singles.sum(0),n*len(BUDGETS))}
    target = HERE/(args.split+"_"+args.method+"_bounds.json")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,target)
    print(args.split,args.method,n, t.tolist(),result["all_budgets"]["upper_bound_rates"],result["all_budgets"]["actual_joint_rates"],flush=True)


if __name__ == "__main__":
    main()
