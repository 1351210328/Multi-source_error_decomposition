"""Fit on V8 train, choose on development, calibrate by installation, score frozen tests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
import torch

from V8.training import data
from V8.training.bridge import BUDGETS, episode, stable, subsets
from V8.training.mechanics import scale_flex
from V8.training.model import load_model
from V8.geometry_addback.candidate import forward as deployed
from .field import JOINT_FRACTIONS, KERNEL_NAMES, kernel_terms, posterior, variants
from .public import visibility_profile


MODES = ("v8", "field_only", *JOINT_FRACTIONS)
LEVEL = 0.90
TOLERANCE = np.array([0.158004] * 3 + [0.0035938768489664867] * 3)


def init(checkpoint):
    global net
    torch.set_num_threads(1)
    if checkpoint is not None:
        net = load_model(checkpoint)


def fit_scene(record):
    scene = data.load(record)
    geom = scene["geom"]
    latent = scene["truth"][:, :, 3, :3]
    rms = max(np.sqrt(np.mean(latent**2)), 0.015)
    rng = np.random.default_rng(stable(record["scene_id"], "V9 covariance fit"))
    points, masses, _ = latent.shape
    p = rng.integers(points, size=960)
    q = np.concatenate((rng.integers(points, size=640), p[640:]))
    m = rng.integers(masses, size=len(p))
    n = np.concatenate((rng.integers(masses, size=800), m[800:]))
    features = kernel_terms(
        {k: geom[k][p] for k in ("xyz", "quat")},
        {k: geom[k][q] for k in ("xyz", "quat")},
        torch.from_numpy(scene["masses"][m] / geom["rating"]),
        torch.from_numpy(scene["masses"][n] / geom["rating"]),
        diagonal=True,
    ).numpy()
    target = (latent[p, m] * latent[q, n]).mean(1) / rms**2
    rows = np.asarray([
        [1, np.log(geom["reach"] / 1000), np.log(geom["rating"]),
         np.log(max(np.sqrt(np.mean(scene["observation"][rng.choice(len(scene["pose"]), b, replace=False), :3]**2)), 0.03))]
        for b in BUDGETS
    ])
    return features.T @ features, features.T @ target, rows, np.log(rms)


def fit(workers, rows):
    with ProcessPoolExecutor(workers, initializer=init, initargs=(None,)) as pool:
        a, b, design, target = zip(*pool.map(fit_scene, rows, chunksize=3))
    ridge = np.eye(len(KERNEL_NAMES)) * 4.0 * len(rows)
    lower = np.linalg.cholesky(sum(a) + ridge)
    weights, _ = nnls(lower.T, np.linalg.solve(lower, sum(b)))
    # Re-anchor the marginal variance averaged over the frozen generator's train mass range.
    reference = np.ones(len(KERNEL_NAMES))
    reference[[1, 7]] = np.mean(np.array([0., 0.10, 0.25, 0.4, 0.5])**2)
    weights /= weights @ reference
    scale = np.linalg.lstsq(np.concatenate(design), np.repeat(target, len(BUDGETS)), rcond=None)[0]
    return {"weights": weights.tolist(), "scale": scale.tolist(),
            "kernel_names": KERNEL_NAMES, "train_installations": len(rows)}


def point_stats(pred, true, observation):
    diff = pred - true
    delta = pred.sum(1) - true.sum(1)
    measured = pred.sum(1) - observation
    return (np.stack(((np.abs(diff) <= TOLERANCE).sum(0), np.abs(diff).sum(0), (diff**2).sum(0))),
            np.stack((np.abs(delta).sum(0), (delta**2).sum(0), np.abs(measured).sum(0), (measured**2).sum(0))))


def completion_stats(base, field, packed, scene, query_ids, name):
    alpha = JOINT_FRACTIONS.get(name, 0.)
    estimate = {key: ((1 - alpha) * base[key] + alpha * field[key]).numpy()
                for key in ("theta", "mass_fraction", "com_mm")}
    reach, rating = packed["reach"], packed["rating"]
    units = np.r_[[1.] * 3, [180 / (np.pi * reach)] * 6, [1 / scale_flex(reach, rating)] * 6]
    q = packed["query"]
    mass_index = scene["mass"][query_ids]
    diff = np.concatenate((
        np.broadcast_to(estimate["theta"] * units - scene["theta"], (len(query_ids), 15)),
        (estimate["mass_fraction"] * rating - scene["masses"][mass_index])[:, None],
        estimate["com_mm"] - scene["com"][mass_index],
    ), 1)
    visible = np.concatenate((np.broadcast_to(packed["mask"].numpy(), (len(query_ids), 15)),
                              q["kg_mask"].numpy()[:, None], q["com_mask"].numpy()), 1).astype(bool)
    if np.max(np.abs(diff[visible]), initial=0) > 1e-8:
        raise ArithmeticError("Completion changed a visible value")
    missing = np.where(visible, 0, diff)
    return np.stack(((~visible).sum(0), np.abs(missing).sum(0), (missing**2).sum(0)))


def interval_stats(error, width):
    half_width = np.broadcast_to(width, error.shape)
    hit = error <= half_width
    score = 2 * half_width + (2 / (1 - LEVEL)) * np.maximum(error - half_width, 0)
    return np.stack((hit.sum(0), np.full(3, hit.all(1).sum()), 2 * half_width.sum(0), score.sum(0)))


@torch.inference_mode()
def score_scene(record, prior, budgets, mode, scales):
    scene = data.load(record)
    sid = record["scene_id"]
    profile = data.profile(record)
    methods = MODES if mode is None else ("v8", "v9")
    result = []
    for b in budgets:
        n = len(scene["pose"])
        visited = np.zeros(n, dtype=np.uint8)
        points = np.zeros((len(methods), 3, 4, 6))
        totals = np.zeros((len(methods), 4, 6))
        completion = np.zeros((len(methods), 3, 19))
        intervals = np.zeros((2, 4, 3))
        ambiguity = 0.0
        shape = 0.0
        samples = []
        draw = np.random.default_rng(stable(sid, b, "V9 calibration representative")).integers(n)
        for si, qi in subsets(scene, b, stable(sid, "evaluation")):
            pub, label = episode(scene, si, qi, profile, stable(sid, "evalmask"))
            truth = label.numpy()
            baseline = deployed(net, pub)
            field = posterior(net, pub, prior)
            proposals = variants(baseline, field)
            chosen = None if mode is None else mode.get(visibility_profile(pub), "v8")
            for k, name in enumerate(methods):
                variant = chosen if name == "v9" else name
                pred = proposals[variant].numpy()
                p, t = point_stats(pred, truth, scene["observation"][qi])
                points[k] += p
                totals[k] += t
                completion[k] += completion_stats(baseline, field, pub, scene, qi, variant)
            if mode is not None:
                scale = field["scale"].numpy()
                err = np.abs(proposals[chosen].numpy()[:, 3, :3] - truth[:, 3, :3])
                if draw in qi:
                    i = np.flatnonzero(qi == draw).item()
                    samples = [(err[i] / scale[i]).max().item(), err[i].max().item()]
                if scales is not None:
                    q = scales[str(b)][profile]
                    intervals[0] += interval_stats(err, q["adaptive"] * scale)
                    intervals[1] += interval_stats(err, q["constant"])
                ambiguity += field["mechanical_ambiguity_variance"].sum().item()
                shape += 3 * field["shape_variance"].sum().item()
            visited[qi] += 1
        if not (visited == 1).all() or not np.isfinite(points).all() or not np.isfinite(totals).all():
            raise ArithmeticError("Invalid or incomplete scoring for " + sid)
        result.append(dict(scene=sid, model=record["model"], profile=profile, budget=b, n=n,
                           points=points, totals=totals, completion=completion, intervals=intervals,
                           calibrate=samples, ambiguity=ambiguity, shape=shape))
    return result


def score(records, checkpoint, prior, budgets, workers, mode=None, scales=None):
    run = partial(score_scene, prior=prior, budgets=budgets, mode=mode, scales=scales)
    result = []
    with ProcessPoolExecutor(workers, initializer=init, initargs=(checkpoint,)) as pool:
        for idx, scene in enumerate(pool.map(run, records, chunksize=1), 1):
            result.extend(scene)
            if idx % 50 == 0 or idx == len(records):
                print(records[0]["role"], idx, len(records), flush=True)
    return result


def summarize_one(rows, methods, calibrated):
    n = sum(r["n"] for r in rows)
    p = sum(r["points"] for r in rows) / n
    t = sum(r["totals"] for r in rows) / n
    c = sum(r["completion"] for r in rows)
    s = {"queries": n, "installations": len({r["scene"] for r in rows}), "methods": {}}
    for i, name in enumerate(methods):
        s["methods"][name] = {
            "source_axis_hit": p[i, 0].tolist(),
            "source_axis_mae": p[i, 1].tolist(),
            "source_axis_rms": np.sqrt(p[i, 2]).tolist(),
            "position_source_hit": p[i, 0, :, :3].mean(1).tolist(),
            "position_source_rms": np.sqrt(p[i, 2, :, :3].sum(1)).tolist(),
            "orientation_source_vector_rms": np.sqrt(p[i, 2, :, 3:].sum(1)).tolist(),
            "total_latent_axis_mae": t[i, 0].tolist(),
            "total_observed_axis_mae": t[i, 2].tolist(),
            "total_latent_position_angular_rms": np.sqrt(t[i, 1].reshape(2, 3).sum(1)).tolist(),
            "total_observed_position_angular_rms": np.sqrt(t[i, 3].reshape(2, 3).sum(1)).tolist(),
            "completion_missing_counts": c[i, 0].astype(int).tolist(),
            "completion_missing_mae": [float(err / count) if count else None for count, err in zip(*c[i, :2])],
            "completion_missing_rms": [float(np.sqrt(err / count)) if count else None for count, err in zip(c[i, 0], c[i, 2])],
        }
    if calibrated:
        s["intervals"] = {}
        for name, row in zip(("adaptive", "constant_same_center"), sum(r["intervals"] for r in rows) / n):
            s["intervals"][name] = {"axis_coverage": row[0].tolist(), "joint_xyz_coverage": row[1, 0].item(),
                                     "axis_width_mm": row[2].tolist(), "axis_interval_score_mm": row[3].tolist()}
        s["mean_model_shape_variance_mm2"] = sum(r["shape"] for r in rows) / (3 * n)
        s["mean_model_mechanical_ambiguity_variance_mm2"] = sum(r["ambiguity"] for r in rows) / (3 * n)
    return s


def summarize(rows, mode=None, calibrated=False):
    methods = MODES if mode is None else ("v8", "v9")
    summarize_cut = partial(summarize_one, methods=methods, calibrated=calibrated)
    return dict(all=summarize_cut(rows), **{
        "by_" + key: {str(k): summarize_cut([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}
        for key in ("profile", "budget", "model")
    }, by_budget_profile={str(b): {p: summarize_cut([r for r in rows if r["budget"] == b and r["profile"] == p])
                                  for p in sorted({r["profile"] for r in rows if r["budget"] == b})}
                          for b in sorted({r["budget"] for r in rows})})


def select_variant(m):
    base = m["v8"]
    # Guard aggregate observed position RMS and the three mechanical position hit rates.
    # Rank by the weakest mandatory source's fixed-tolerance hit rate before unknown RMS.
    eligible = [name for name, obs in m.items()
                if obs["total_observed_position_angular_rms"][0] <= 1.01 * base["total_observed_position_angular_rms"][0]
                and np.all(np.asarray(obs["position_source_hit"][:3]) >= np.asarray(base["position_source_hit"][:3]) - 0.01)]
    return max(eligible, key=lambda name: (min(m[name]["position_source_hit"]), -m[name]["position_source_rms"][3]))


def calibrate(rows):
    result = {}
    for b in sorted({r["budget"] for r in rows}):
        result[str(b)] = {}
        for p in sorted({r["profile"] for r in rows if r["budget"] == b}):
            scores = np.sort([r["calibrate"] for r in rows if r["budget"] == b and r["profile"] == p], axis=0)
            rank = int(np.ceil((len(scores) + 1) * LEVEL))
            if rank > len(scores):
                raise ValueError(f"Too few calibration installations for {p}/{b}")
            result[str(b)][p] = {"adaptive": scores[rank - 1, 0].item(),
                                 "constant": scores[rank - 1, 1].item(), "installations": len(scores)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--checkpoint", type=Path, default=data.T / "best.pt")
    parser.add_argument("--train-limit-per-model", type=int, default=12)
    parser.add_argument("--point-only", action="store_true")
    parser.add_argument("--development-limit-per-model", type=int)
    args = parser.parse_args()
    out = args.output
    if not (out / "prior.json").exists():
        per_model = {}
        for row in sorted(data.split("train"), key=lambda r: stable(r["scene_id"], "V9 train sampling")):
            per_model.setdefault(row["model"], []).append(row)
        training = [row for group in per_model.values() for row in group[:args.train_limit_per_model]]
        prior = fit(args.workers, training)
        prior["training_scene_ids"] = [r["scene_id"] for r in training]
        data.save(out / "prior.json", prior)
    prior = data.read(out / "prior.json")
    if not (out / "development.json").exists():
        records = data.split("development")
        if args.development_limit_per_model:
            by_model = {}
            for r in sorted(records, key=lambda r: stable(r["scene_id"], "V9 pilot")):
                by_model.setdefault(r["model"], []).append(r)
            records = [r for group in by_model.values() for r in group[:args.development_limit_per_model]]
        development = summarize(score(records, args.checkpoint, prior, BUDGETS, args.workers))
        data.save(out / "development.json", development)
    development = data.read(out / "development.json")
    if args.point_only:
        return
    if development["all"]["installations"] != len(data.split("development")):
        raise ValueError("Calibration requires the full development split")
    chosen = {name: select_variant(cut["methods"]) for name, cut in development["by_profile"].items()}
    print("Selected on development", chosen, flush=True)
    path = out / "calibration.json"
    if not path.exists():
        rows = score(data.split("calibration"), args.checkpoint, prior, BUDGETS, args.workers, chosen)
        scales = calibrate(rows)
        data.save(path, {"variant": "v8", "variants_by_profile": chosen, "multipliers": scales, "prior": prior, "level": LEVEL,
                         "checkpoint_sha256": data.sha(args.checkpoint), "split_plan_sha256": data.PLAN_SHA,
                         "calibration_unit": "one uniform query per installation and support budget"})
    package = data.read(path)
    if package["variants_by_profile"] != chosen or package["checkpoint_sha256"] != data.sha(args.checkpoint) or package["prior"] != prior:
        raise ValueError("Calibration provenance mismatch")
    for role in ("test", "heldout_model"):
        if (out / (role + ".json")).exists():
            continue
        rows = score(data.split(role), args.checkpoint, prior, BUDGETS, args.workers, chosen, package["multipliers"])
        data.save(out / (role + ".json"), summarize(rows, chosen, calibrated=True))


if __name__ == "__main__":
    main()
