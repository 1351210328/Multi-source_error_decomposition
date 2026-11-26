"""Compare paired frozen and candidate source predictions on a locked case manifest."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np


SOURCES = ("installation_translation", "effective_joint_offsets", "payload", "unknown_field")
AXES = ("x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg")
DIMS = ("split", "model", "budget", "profile")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def safe_path(root, name):
    target = (root / name).resolve()
    require(target.is_relative_to(root.resolve()) and target.suffix == ".npz", f"Bad path: {name}")
    return target


def fingerprint(value):
    return bool(re.fullmatch("[0-9a-f]{64}", str(value)))


def bit_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes("C") == b.tobytes("C")


def predictions(file, case):
    n = case["n"]
    ids, parts, total = (file[key] for key in ("row_id", "parts", "total"))
    require(str(file["context_sha256"].item()) == case["context_sha256"], "Input fingerprint mismatch")
    require(ids.dtype.kind in "iu" and ids.shape == (n,) and np.unique(ids).size == n,
            "Missing or duplicate query identifiers")
    require(parts.shape == (n, 4, 6) and total.shape == (n, 6), "Prediction shape mismatch")
    require(parts.dtype == total.dtype and parts.dtype.kind == "f" and parts.itemsize in (4, 8),
            "Saved source and total arrays must use the same float32 or float64 dtype")
    require(np.isfinite(parts).all() and np.isfinite(total).all(), "Nonfinite prediction")
    # Recheck numerical closure in high precision. Scale the bound only by IEEE roundoff
    # of the exported dtype; this tolerance is never used in any accuracy comparison.
    high = parts.astype(np.longdouble)
    peak = np.abs(high.sum(axis=1) - total.astype(np.longdouble))
    limits = 8 * np.finfo(parts.dtype).eps * np.abs(high).sum(axis=1)
    require(np.all(peak <= limits), f"Source/total closure failed: maximum discrepancy {float(peak.max()):g}")
    return ids, parts, total, float(peak.max())


def labels(file, case):
    kind = case["source_truth"]
    require(kind in ("full", "partial", "none"), "Unknown source_truth declaration")
    shape = (case["n"], 4, 6)
    if kind == "none":
        if "truth_mask" in file:
            mask = file["truth_mask"]
            require(mask.shape == shape and mask.dtype == bool and not mask.any(), "Visible unregistered labels")
        return None, None
    truth = file["truth"]
    require(truth.shape == shape and np.issubdtype(truth.dtype, np.floating), "Bad source truth")
    if kind == "full":
        mask = np.ones(shape, bool)
        if "truth_mask" in file:
            saved = file["truth_mask"]
            require(saved.dtype == bool and saved.shape == shape and saved.all(), "Incomplete full truth")
    else:
        mask = file["truth_mask"]
        require(mask.shape == shape and mask.dtype == bool and mask.any() and not mask.all(),
                "Bad partial label mask")
    require(np.isfinite(truth[mask]).all(), "Nonfinite registered source truth")
    return truth, mask


def evidence(pred, truth, mask, tolerance):
    # Unobserved targets may contain NaN or arbitrary placeholders. Exclude them from
    # both numerator and denominator; evaluate in extended precision on Linux/genshin.
    error = np.zeros(pred.shape, np.longdouble)
    np.subtract(pred, truth, dtype=np.longdouble, out=error, where=mask)
    absolute = np.abs(error)
    return np.stack((
        mask.sum(axis=0),
        (mask & (absolute <= tolerance)).sum(axis=0),
        absolute.sum(axis=0),
        np.square(error).sum(axis=0),
    ))


def scopes(case, each_scene):
    # Include every marginal and interaction of model, budget and observation profile
    # for each split. The full split is included as the zero-dimensional marginal.
    for k in range(4):
        for chosen in itertools.combinations(DIMS[1:], k):
            group = [case["split"]] + [str(case[d]) if d in chosen else "" for d in DIMS[1:]]
            yield tuple(group + [""])
    if each_scene:
        yield tuple(str(case[d]) for d in DIMS) + (str(case["scene"]),)


def compare_case(old, new, case, mode, tolerance, state):
    ref = safe_path(old, case["path"])
    require(fingerprint(case["base_sha256"]) and file_hash(ref) == case["base_sha256"], "Unverified baseline")
    require(fingerprint(case["context_sha256"]), "Missing public-input fingerprint")
    require(isinstance(case["n"], int) and case["n"] > 0, "Empty case")
    with np.load(ref, allow_pickle=False) as a, np.load(safe_path(new, case["path"]), allow_pickle=False) as b:
        ids_a, parts_a, total_a, close_a = predictions(a, case)
        ids_b, parts_b, total_b, close_b = predictions(b, case)
        require(np.array_equal(ids_a, ids_b), "Baseline and candidate query identifiers/order differ")
        state["max_closure"] = max(state["max_closure"], close_a, close_b)
        same_parts = bit_equal(parts_a, parts_b)
        same_total = bit_equal(total_a, total_b)
        if same_parts:
            state["cases_bitwise_identical_parts"] += 1
        if same_total:
            state["cases_bitwise_identical_totals"] += 1
        if mode == "frozen" and not (same_parts and same_total):
            state["frozen_output_violations"] += 1
            if len(state["first_frozen_mismatches"]) < 50:
                state["first_frozen_mismatches"].append(case["path"])
        truth, mask = labels(a, case)
        if truth is None:
            return None
        return np.stack([evidence(p, truth, mask, tolerance) for p in (parts_a, parts_b)])


def write_metrics(output, metrics, summary):
    failures = []
    with output.open("x", newline="", encoding="utf8") as stream:
        w = csv.writer(stream)
        w.writerow([*DIMS, "scene", "source", "axis", "labeled_count", "old_hits", "new_hits",
                    "old_mae", "new_mae", "old_rms", "new_rms", "pass"])
        for scope, pair in sorted(metrics.items()):
            for s, source in enumerate(SOURCES):
                for i, axis in enumerate(AXES):
                    old, new = pair[:, :, s, i]
                    n = int(old[0])
                    if n == 0:
                        w.writerow([*scope, source, axis, 0, "", "", "", "", "", "", "unobserved"])
                        continue
                    # Same query set and denominators make comparisons of sums exact
                    # counterparts to comparing fractions, MAE and RMS. No margin.
                    ok = bool(new[1] >= old[1] and new[2] <= old[2] and new[3] <= old[3])
                    summary["scored_scope_source_axis_cells"] += 1
                    if not ok:
                        summary["regressed_scope_source_axis_cells"] += 1
                        if len(failures) < 50:
                            failures.append(dict(scope=scope, source=source, axis=axis))
                    w.writerow([*scope, source, axis, n, int(old[1]), int(new[1]), float(old[2]/n),
                                float(new[2]/n), float(np.sqrt(old[3]/n)), float(np.sqrt(new[3]/n)), ok])
    summary["first_regressions"] = failures


def run(args):
    doc = json.loads(args.manifest.read_bytes())
    require(doc["source_order"] == list(SOURCES) and doc["axes"] == list(AXES), "Output order mismatch")
    t = np.array([doc["position_tolerance_mm"]]*3 + [doc["orientation_tolerance_deg"]]*3, dtype=np.longdouble)
    require(np.all(np.isfinite(t) & (t > 0)) and float(t[0]) == .158004, "Invalid registered source thresholds")
    cases = doc["cases"]
    require(cases and len({r["path"] for r in cases}) == len(cases), "Empty or duplicate file inventory")
    identities = [tuple(r[k] for k in (*DIMS, "scene")) + (r.get("support_draw", 0),) for r in cases]
    require(len(set(identities)) == len(cases), "Combine both query folds into one per-case file")
    require(all(all(str(x).strip() for x in key) for key in identities), "Incomplete case identity")
    args.out.mkdir(parents=True, exist_ok=False)
    summary = dict(status="running", mode=args.mode, manifest_sha256=file_hash(args.manifest),
                   expected_cases=len(cases), completed_cases=0, cases_bitwise_identical_parts=0,
                   cases_bitwise_identical_totals=0, frozen_output_violations=0, first_frozen_mismatches=[],
                   max_closure=0.0, scored_scope_source_axis_cells=0,
                   regressed_scope_source_axis_cells=0, source_labels_by_split={})
    metrics = {}
    coverage = Counter()
    try:
        for case in cases:
            summary["current_case"] = case["path"]
            pair = compare_case(args.baseline, args.candidate, case, args.mode, t, summary)
            coverage[(case["split"], case["source_truth"])] += 1
            if pair is not None:
                for group in scopes(case, args.per_scene):
                    if group in metrics:
                        metrics[group] += pair
                    else:
                        metrics[group] = pair.copy()
            summary["completed_cases"] += 1
        summary.pop("current_case")
        if args.mode == "nonregression" and not metrics:
            raise ValueError("There are no source labels on this panel to score")
        write_metrics(args.out / "source_axis_metrics.csv", metrics, summary)
        passed = summary["regressed_scope_source_axis_cells"] == 0 and summary["frozen_output_violations"] == 0
        summary["status"] = "passed" if passed else "failed"
    except Exception as exc:
        summary["status"] = "invalid"
        summary["error"] = str(exc)
    summary["source_labels_by_split"] = {s: {k: coverage[s, k] for k in ("full", "partial", "none")}
                                         for s in sorted({r["split"] for r in cases})}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: summary[k] for k in ("status", "completed_cases", "regressed_scope_source_axis_cells")}))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "baseline", "candidate", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=("frozen", "nonregression"), default="frozen")
    p.add_argument("--per-scene", action="store_true", help="Also require the protected metrics within every installation")
    sys.exit(run(p.parse_args()))
