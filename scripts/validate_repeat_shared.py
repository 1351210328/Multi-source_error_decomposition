"""Paired replay of the frozen 608 diagnostic receipts and 20 UR5 installations."""
import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / "docs/geu_v5_3_2"
sys.path.insert(0, str(VERSION))
from production_acceptance import model_stats, ur5
from production_generator import (Runtime, digest, encode_episodes, generate_physics,
                                  read_json, validate_shard, write_json)

OLD = ROOT / "configs/generation_parameter_protocol.json"
NEW = ROOT / "configs/generation_parameter_protocol.repeat_shared.json"
MANIFEST = ROOT / "configs/split_manifest_v531.json"


def initialize(zero_path, archive):
    global ZERO_RUNTIME, NEW_RUNTIME, ARCHIVE
    ZERO_RUNTIME = Runtime(ROOT, zero_path, MANIFEST)
    NEW_RUNTIME = Runtime(ROOT, NEW, MANIFEST)
    ARCHIVE = archive


def pair_moments(x, y):
    # Known population mean zero. Per-model marginal SD already divided out.
    return [float(np.mean(x*y)), float(np.mean(x*x)), float(np.mean(y*y))]


def spatial_results(r, selections, sigma):
    z = r / sigma
    results = {"same_q_R1_R3": pair_moments(z[:, 0], z[:, 2])}
    for key, (a, b) in selections.items():
        results[key + "_same_repeat"] = pair_moments(z[a], z[b])
        results[key + "_R1_R3"] = pair_moments(z[a, 0], z[b, 2])
    return results


def kernel_pairs(case, q, spec, indices):
    from field_sampling import canonical_rows
    from geu_v5.installation import MODES
    from random_field import coordinates, kernel_matrix

    grid = canonical_rows(q, case.limits, MODES)
    k = kernel_matrix(coordinates(grid, case.limits, MODES), MODES, spec)
    # Fixed production fold: one R1 observation per distinct available support q,
    # one R3 target per distinct query q, no load multiplicity.
    support = np.unique(indices["fold0_R1_support"][:512, 0])
    query = np.unique(indices["fold0_R3_query"][:, 0])
    if np.intersect1d(support, query).size:
        raise ValueError("Overlapping support/query configurations")
    sub = k[np.ix_(support, query)]
    selections = {name: (support[index], query) for name, index in
                  (("near", sub.argmax(axis=0)), ("far", sub.argmin(axis=0)))}
    return selections, {name: float(k[a, b].mean()) for name, (a, b) in selections.items()}


def repeat_variances(field, pose):
    v = np.var(field, axis=1, ddof=1).mean(axis=0)
    tcp = np.var(pose[..., :3, 3] * 1000, axis=2, ddof=1).sum(axis=-1).mean()
    return [float(v[:3].sum()), float(v[3:].sum()), float(tcp)]


def evaluate(row):
    request = row["request"]
    name, slot = request["model"], request["slot"]
    key = request["fk_signature"] + "." + str(slot)
    matches = [path / key for path in ARCHIVE if (path / key).is_dir()]
    if len(matches) != 1:
        raise ValueError(f"Expected one archived shard for {key}")
    folder = matches[0]
    receipt = validate_shard(folder)
    if receipt != row:
        raise ValueError(f"Receipt differs from pinned archive for {key}")
    case = NEW_RUNTIME.case(name, slot)
    spec = NEW_RUNTIME.spec(name)
    with np.load(folder / "observations.npz") as public, np.load(folder / "truth.npz") as truth, np.load(folder / "episodes.npz") as indices:
        q, old_pose = public["q_rad"], public["pose_m"]
        old = {k: truth[k] for k in truth}
        seed = request["seeds"]["R"]
        nominal0, zero, pose0, _, _, energy0, _ = generate_physics(ZERO_RUNTIME, case, q, seed)
        pairs = {frozenset((a, b)) for a, b, *_ in row["sample"]["inverse_pairs"]}
        nominal, new, pose, _, episode, energy, _ = generate_physics(NEW_RUNTIME, case, q, seed, pairs=pairs)
        public_nominal = public["nominal_m"]
        tables = encode_episodes(episode, request["seeds"]["episode"])
        checks = dict(zero_R=np.array_equal(old["R"], zero["R"]),
                      zero_total=np.array_equal(old["total"], zero["total"]),
                      zero_pose=np.array_equal(old_pose, pose0),
                      nominal=np.array_equal(public_nominal, nominal) and np.array_equal(nominal0, nominal),
                      G=np.array_equal(old["G"], new["G"]), E=np.array_equal(old["E"], new["E"]),
                      zero_energy=energy0 == row["energy_mm2"],
                      deterministic_energy=all(energy[k] == row["energy_mm2"][k] for k in ("G","E")),
                      episodes=set(tables) == set(indices.files) and all(np.array_equal(indices[k], v) for k,v in tables.items()),
                      load_sharing=new["R"].shape == (400, 3, 6) and np.array_equal(
                          new["total"], (new["G"] + new["E"])[:, :, None] + new["R"][:, None]))
        selections, kernels = kernel_pairs(case, q, spec, indices)
        sigma = np.sqrt(np.diag(spec.covariance))
        return dict(model=name, slot=slot, checks=checks, kernel=kernels,
                    old_energy=row["energy_mm2"], new_energy=energy,
                    old_corr=spatial_results(old["R"], selections, sigma),
                    new_corr=spatial_results(new["R"], selections, sigma),
                    old_variance=repeat_variances(old["R"], old_pose),
                    new_variance=repeat_variances(new["R"], pose))


def summarize_correlations(rows):
    def correlation(m):
        return m[..., 0] / np.sqrt(m[..., 1] * m[..., 2])
    # Resample whole installations. Equal weight per installation within the
    # fixed historical diagnostic panel, irrespective of q/load pair count.
    boot = np.random.default_rng(532022).integers(len(rows), size=(1500, len(rows)))
    result = {}
    for metric in rows[0]["new_corr"]:
        base = (np.ones(len(rows)) if metric.startswith("same_q") else
                np.array([r["kernel"][metric.split("_")[0]] for r in rows]))
        same = metric.endswith("same_repeat")
        item = {}
        for label, fraction in (("old", 0.), ("new", .3)):
            m = np.array([r[label+"_corr"][metric] for r in rows])
            point = float(correlation(m.mean(axis=0)))
            expected = base * (1 if same else fraction)
            sampled = correlation(m[boot].mean(axis=1))
            item[label] = dict(observed=point, theory=float(expected.mean()),
                               ci95=np.percentile(sampled, [2.5,97.5]).tolist(),
                               difference_ci95=np.percentile(sampled-expected[boot].mean(axis=1), [2.5,97.5]).tolist())
        result[metric] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, nargs="+", required=True)
    parser.add_argument("--raw-ur5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    panel = VERSION / "production_receipts.json.gz"
    reference = read_json(VERSION / "production_preflight_report.json")
    receipts = json.loads(gzip.decompress(panel.read_bytes()))
    if (len(receipts) != len({(r["request"]["fk_signature"], r["request"]["slot"]) for r in receipts})
            or len(receipts) != reference["installs"] or len({r["request"]["model"] for r in receipts}) != 65
            or any(r["request"]["role"] != "diagnostic" or r["request"]["protocol_sha256"] != digest(OLD)
                   or r["request"]["manifest_sha256"] != digest(MANIFEST) for r in receipts)):
        raise ValueError("Incomplete or changed historical paired panel")
    if digest(args.raw_ur5) != reference["ur5"]["raw_sha256"]:
        raise ValueError("Raw UR5 data differ from prior acceptance")
    args.output.mkdir(parents=True, exist_ok=False)
    zero = read_json(OLD)
    zero["R"]["repeat_shared_fraction"] = 0
    zero_path = args.output / "diagnostic_zero_protocol.json"
    write_json(zero_path, zero)
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(zero_path, args.archive)) as pool:
        rows = list(pool.map(evaluate, receipts))
    # Save individual sufficient statistics and actual failed slot checks for inspection.
    write_json(args.output / "paired_installation_statistics.json", rows)
    failed = [(r["model"], r["slot"], k) for r in rows for k,v in r["checks"].items() if not v]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model"]].append(row)
    models = []
    for name, group in grouped.items():
        entry = dict(model=name, installs=len(group))
        for version in ("old", "new"):
            stats = model_stats([dict(energy_mm2=r[version+"_energy"]) for r in group])
            for k in ("G", "E", "R"):
                entry[version+"_"+k] = stats[k]
            entry[version+"_R_ci_low"], entry[version+"_R_ci_high"] = stats["R_interval"]
        for k in ("G","E","R"):
            entry["delta_"+k] = entry["new_"+k] - entry["old_"+k]
        models.append(entry)
    with (args.output / "paired_model_statistics.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(models[0]))
        writer.writeheader()
        writer.writerows(models)
    shares = {v:{k:float(np.mean([m[v+"_"+k] for m in models])) for k in ("G","E","R")}
              for v in ("old", "new")}
    max_r = {v:max(models, key=lambda m:m[v+"_R"]) for v in shares}
    ur_ref = reference["ur5"]
    slots = [r["slot"] for r in ur_ref["per_installation"]]
    if slots != list(range(min(slots), max(slots)+1)):
        raise ValueError("UR5 panel slots are not contiguous")
    actual = {}
    for version, cfg in (("zero",zero_path), ("new",NEW)):
        actual[version] = ur5(Runtime(ROOT, cfg, MANIFEST), args.raw_ur5, min(slots), len(slots))
    variances = {v:np.mean([r[v+"_variance"] for r in rows], axis=0).tolist() for v in shares}
    variances["new_over_old"] = (np.array(variances["new"]) / variances["old"]).tolist()
    excess = {m["model"]:m["new_R"]-.275 for m in models if m["new_R"] > .275}
    ur_equal = actual["zero"]["scenarios_mm"] == ur_ref["scenarios_mm"]
    report = dict(code_commit=read_json(ROOT / "DEPLOYMENT_MANIFEST.json")["commit"],
                  old_config_sha256=digest(OLD), new_config_sha256=digest(NEW), zero_config_sha256=digest(zero_path),
                  panel_sha256=digest(panel), installations=len(rows), models=len(models), shares=shares,
                  max_R={v:[m["model"],m[v+"_R"]] for v,m in max_r.items()},
                  G_below_five=[m for m in models if m["new_G"] < .05], R_cap_excess=excess,
                  correlations=summarize_correlations(rows), variances=variances,
                  checks=list(rows[0]["checks"]), failed_checks=failed,
                  ur5_slots=slots, ur5_reference=ur_ref["scenarios_mm"],
                  ur5_zero=actual["zero"]["scenarios_mm"], ur5_new=actual["new"]["scenarios_mm"],
                  ur5_raw_sha256=digest(args.raw_ur5), ur5_real=ur_ref["target_mm"],
                  ur5_relative=actual["new"]["primary_relative_error"],
                  ur5_nominal_aligned_mm=actual["new"]["nominal_aligned_mm"],
                  gates=dict(compatibility=not failed and ur_equal, G_mean=.20<=shares["new"]["G"]<=.30,
                             R_mean=.18<=shares["new"]["R"]<=.22, R_cap=not excess,
                             UR5=actual["new"]["pass_20pct"] and actual["new"]["nominal_audit_pass"]))
    write_json(args.output / "paired_validation_summary.json", report)
    print(report["gates"], flush=True)


if __name__ == "__main__":
    main()
