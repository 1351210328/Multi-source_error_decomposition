"""Calibrate a geometry-dependent interval for position-only joint attitude."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from V8.training import data
from V8.training.bridge import BUDGETS, episode, stable, subsets
from V8.training.mechanics import terms
from V8.training.model import group_mass, kernel
from V8.training.public_api import adapt, released
from .field import forward


ALPHA = 0.1


def initialize(prior_path, variant):
    global model, point_prior, point_variant
    torch.set_num_threads(1)
    model = released()
    point_prior = data.read(prior_path)
    point_variant = variant


def prior_hash(prior):
    parameters = {name: prior[name] for name in ("weights", "scale")}
    payload = json.dumps(parameters, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def position_only(packed):
    support, query = packed["support"], packed["query"]
    return not (
        packed["mask"].bool().any()
        or packed["angle_mask"].bool().any()
        or any(
            rows["kg_mask"].bool().any() or rows["com_mask"].bool().any() or (rows["group"] >= 0).any()
            for rows in (support, query)
        )
    )


@torch.inference_mode()
def joint_scale(net, packed):
    """Propagate the linearized joint posterior covariance into world rotation."""
    support, query = packed["support"], packed["query"]
    reach, rating = packed["reach"], packed["rating"]
    observed = packed["observed"][:, :3]
    geo = observed.new_tensor([1.0, np.log(reach / 1000.0), np.log(rating)])
    width = (geo @ net.spread_coef).clamp(-7, 6).exp()
    amplitude = (geo @ net.amplitude_coef).clamp(-5, 5).exp()
    mass, _ = group_mass(net, support, query, observed, rating)
    com = net.com_prior.expand(len(mass), -1)
    support_design, _ = terms(support, reach, rating, mass, com)
    noise = packed.get("support_extra_variance_mm2", observed.new_zeros(len(mass)))
    kernel_scale = observed.new_tensor([0.28, 0.52, 0.15, 0.8, 0.1, 1.0])
    covariance = amplitude.square() * kernel(support, support, kernel_scale, mass, mass)
    covariance = covariance + torch.diag(0.063 * amplitude.square() + noise)
    lower = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(
        lower, support_design[:, :3].reshape(len(mass), -1), upper=False
    ).reshape(-1, 15) * width
    normal = torch.linalg.cholesky(
        torch.eye(15, dtype=observed.dtype, device=observed.device) + whitened.T @ whitened
    )
    rotation_design = observed.new_zeros(len(query["axes"]), 3, 15)
    rotation_design[:, :, 3:9] = query["axes"].transpose(1, 2)
    rotation_design = (rotation_design.reshape(-1, 15) * width).T
    propagated = torch.linalg.solve_triangular(normal, rotation_design, upper=False)
    return torch.rad2deg(propagated.square().sum(0).sqrt().reshape(-1, 3) / reach).clamp_min(1e-5)


@torch.inference_mode()
def public_interval(net, public, joint_point, factors, variant, prior):
    budget = str(len(public["support"]))
    if (
        budget not in factors["multipliers"]
        or factors.get("point_variant") != variant
        or factors.get("prior_sha256") != prior_hash(prior)
    ):
        return None
    packed = adapt(public)
    if not position_only(packed):
        return None
    center = packed["observed"].new_tensor(joint_point)
    halfwidth = joint_scale(net, packed) * factors["multipliers"][budget]
    return {
        "target": "effective_joint_bias_world_rotation_vector",
        "scope": "one held-out query in a comparable position-only simulation installation",
        "nominal_joint_coverage": 1 - factors["alpha"],
        "calibration_installations": factors["installations"],
        "interval_deg": torch.stack((center - halfwidth, center + halfwidth), dim=-1).tolist(),
    }


@torch.inference_mode()
def scene_scores(record):
    scene_id = record["scene_id"]
    scene = data.load(record)
    n = len(scene["pose"])
    score = np.empty((len(BUDGETS), n), dtype=np.float64)
    width = np.empty((len(BUDGETS), n, 3), dtype=np.float64)
    raw_score = np.empty((len(BUDGETS), n), dtype=np.float64)
    selected = stable(scene_id, "V9 joint attitude representative query") % n
    for bi, budget in enumerate(BUDGETS):
        visited = np.zeros(n, dtype=np.uint8)
        for support, query in subsets(scene, budget, stable(scene_id, "evaluation")):
            packed, label = episode(
                scene, support, query, "position_only", stable(scene_id, "evalmask")
            )
            point = forward(model, packed, point_prior, point_variant)["parts"][:, 1, 3:]
            scale = joint_scale(model, packed)
            absolute = (point - label[:, 1, 3:]).abs()
            score[bi, query] = (absolute / scale).amax(1).numpy()
            raw_score[bi, query] = absolute.amax(1).numpy()
            width[bi, query] = scale.numpy()
            visited[query] += 1
        if not np.all(visited == 1):
            raise ValueError(f"Incomplete query coverage in {scene_id}")
    return scene_id, selected, score, raw_score, width


def quantile(scores):
    values = np.sort(np.asarray(scores))
    rank = int(np.ceil((len(values) + 1) * (1 - ALPHA)))
    if rank > len(values):
        raise ValueError("Too few calibration installations")
    return float(values[rank - 1])


def summary(outputs, calibration):
    result = {
        "installations": len(outputs),
        "scene_ids": [item[0] for item in outputs],
        "queries_per_budget": sum(x[2].shape[1] for x in outputs),
        "per_budget": {},
    }
    for bi, budget in enumerate(BUDGETS):
        key = str(budget)
        factor = calibration["multipliers"][key]
        constant = calibration["uniform_halfwidth_deg"][key]
        result["per_budget"][key] = {
            "joint_coverage_query_weighted": float(np.concatenate([x[2][bi] <= factor for x in outputs]).mean()),
            "joint_coverage_one_query_per_installation": float(np.mean([x[2][bi, x[1]] <= factor for x in outputs])),
            "mean_full_width_deg": float(2 * factor * np.concatenate([x[4][bi] for x in outputs]).mean()),
            "uniform_joint_coverage_query_weighted": float(np.concatenate([x[3][bi] <= constant for x in outputs]).mean()),
            "uniform_full_width_deg": 2 * constant,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--field-prior", type=Path, required=True)
    parser.add_argument("--point-variant", default="joint_blend")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    with ProcessPoolExecutor(
        args.workers, initializer=initialize, initargs=(args.field_prior, args.point_variant)
    ) as pool:
        result = {}
        for role in ("calibration", "test", "heldout_model"):
            records = [r for r in data.split(role) if data.profile(r) == "position_only"]
            print(f"{role}: evaluating {len(records)} installations", flush=True)
            outputs = list(pool.map(scene_scores, records))
            if role == "calibration":
                calibration = {
                    "alpha": ALPHA,
                    "installations": len(outputs),
                    "point_variant": args.point_variant,
                    "prior_sha256": prior_hash(data.read(args.field_prior)),
                    "multipliers": {
                        str(b): quantile([x[2][i, x[1]] for x in outputs])
                        for i, b in enumerate(BUDGETS)
                    },
                    "uniform_halfwidth_deg": {
                        str(b): quantile([x[3][i, x[1]] for x in outputs])
                        for i, b in enumerate(BUDGETS)
                    },
                }
                data.save(args.calibration, calibration)
            result[role] = summary(outputs, calibration)
            data.save(args.results, result)


if __name__ == "__main__":
    main()
