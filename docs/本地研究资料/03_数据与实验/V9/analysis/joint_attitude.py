"""Evaluate regularization of joint-bias attitude in position-only episodes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from V8.training import data
from V8.training.bridge import BUDGETS, episode, stable, subsets
from V8.training.mechanics import exact
from V8.training.model import predict
from V8.training.public_api import released


TOLERANCE_DEG = 0.0035938768489664867
VARIANTS = (
    "v8",
    "bounded",
    "bounded_half",
    "prior_quarter",
    "prior_half",
    "prior_three_quarters",
    "prior",
)


def initialize():
    global model
    torch.set_num_threads(1)
    model = released()


@torch.inference_mode()
def joint_attitude_views(net, packed, baseline):
    """Compare two mechanically interpretable directions of regularization."""
    reach = packed["reach"]
    rating = packed["rating"]
    query = packed["query"]
    fraction = baseline["mass_fraction"]
    com = baseline["com_mm"]
    theta = baseline["theta"]
    bounded = exact(query, theta, reach, rating, fraction, com)
    orientation = baseline["parts"][:, 1, 3:]
    bounded = torch.rad2deg(bounded[:, 1, 3:] / reach)
    geo = theta.new_tensor([1.0, np.log(reach / 1000.0), np.log(rating)])
    center = geo @ net.center_coef
    prior = theta.clone()
    prior[3:9] = center[3:9]
    prior = exact(query, prior, reach, rating, fraction, com)
    prior = torch.rad2deg(prior[:, 1, 3:] / reach)
    return torch.stack(
        (
            orientation,
            bounded,
            orientation.lerp(bounded, 0.5),
            orientation.lerp(prior, 0.25),
            orientation.lerp(prior, 0.5),
            orientation.lerp(prior, 0.75),
            prior,
        )
    )


@torch.inference_mode()
def evaluate_scene(record):
    scene_id = record["scene_id"]
    scene = data.load(record)
    hits = np.zeros((len(BUDGETS), len(VARIANTS), 3), dtype=np.int64)
    squared = np.zeros_like(hits, dtype=float)
    total_squared = np.zeros_like(squared)
    n_query = len(scene["pose"])
    for budget_index, budget in enumerate(BUDGETS):
        visited = np.zeros(n_query, np.uint8)
        for support_ids, query_ids in subsets(scene, budget, stable(scene_id, "evaluation")):
            packed, labels = episode(
                scene, support_ids, query_ids, "position_only", stable(scene_id, "evalmask")
            )
            baseline = predict(model, packed)
            estimates = joint_attitude_views(model, packed, baseline)
            joint_error = estimates - labels[:, 1, 3:]
            total_error = (
                baseline["total"][:, 3:]
                - baseline["parts"][:, 1, 3:]
                + estimates
                - labels.sum(1)[:, 3:]
            )
            hits[budget_index] += (joint_error.abs() <= TOLERANCE_DEG).sum(1).numpy()
            squared[budget_index] += joint_error.square().sum(1).numpy()
            total_squared[budget_index] += total_error.square().sum(1).numpy()
            visited[query_ids] += 1
        if not np.all(visited == 1):
            raise ValueError(f"Incomplete query coverage in {scene_id}")
    return scene_id, n_query, hits, squared, total_squared


def summarize(scene_results):
    rows = sum(result[1] for result in scene_results)
    hit = sum(result[2] for result in scene_results) / rows
    rms = np.sqrt(sum(result[3] for result in scene_results).sum(2) / rows)
    total_rms = np.sqrt(sum(result[4] for result in scene_results).sum(2) / rows)
    return {
        "installations": len(scene_results),
        "scene_ids": [result[0] for result in scene_results],
        "queries_per_budget": rows,
        "per_budget": {
            str(budget): {
                variant: {
                    "joint_attitude_axis_hit": hit[b, v].tolist(),
                    "joint_attitude_hit": float(hit[b, v].mean()),
                    "joint_attitude_vector_rms_deg": float(rms[b, v]),
                    "total_attitude_vector_rms_deg": float(total_rms[b, v]),
                }
                for v, variant in enumerate(VARIANTS)
            }
            for b, budget in enumerate(BUDGETS)
        },
    }


def select(development):
    choices = {}
    for budget, results in development["per_budget"].items():
        baseline = results["v8"]
        admissible = {
            name: result
            for name, result in results.items()
            if result["joint_attitude_vector_rms_deg"] <= baseline["joint_attitude_vector_rms_deg"]
            and result["total_attitude_vector_rms_deg"] <= baseline["total_attitude_vector_rms_deg"]
        }
        choices[budget] = max(
            admissible,
            key=lambda name: (
                min(admissible[name]["joint_attitude_axis_hit"]),
                admissible[name]["joint_attitude_hit"],
                -admissible[name]["joint_attitude_vector_rms_deg"],
            ),
        )
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    result = {"tolerance_degree": TOLERANCE_DEG, "profiles": ["position_only"]}
    with ProcessPoolExecutor(args.workers, initializer=initialize) as pool:
        for role in ("development", "test", "heldout_model"):
            records = [r for r in data.split(role) if data.profile(r) == "position_only"]
            print(f"{role}: evaluating {len(records)} installations", flush=True)
            result[role] = summarize(list(pool.map(evaluate_scene, records)))
            if role == "development":
                result["development_selection"] = select(result[role])
            data.save(args.output, result)


if __name__ == "__main__":
    main()
