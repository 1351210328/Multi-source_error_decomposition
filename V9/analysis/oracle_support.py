"""Development-only paired diagnostic for the unknown position field.

Run from the server project root:
    V8/scripts/network_python -m V9.analysis.oracle_support --workers 8
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from V8.training import data
from V8.training.bridge import episode, stable, subsets
from V8.training.model import kernel


BUDGETS = (16, 64, 128)
MODELS = ("zero", "oracle_clean", "oracle_noisy")
KERNEL = (0.28, 0.52, 0.15, 0.8, 0.1, 1.0)
NUGGET = 0.063
TOLERANCE_MM = 0.158004
PER_ROBOT = 2
ROLE = "development"


def selected_scenes():
    by_model = defaultdict(list)
    for record in data.split(ROLE):
        by_model[record["model"]].append(record)
    return [
        row
        for model in sorted(by_model)
        for row in sorted(
            by_model[model], key=lambda rec: stable(rec["scene_id"], "v9-oracle")
        )[:PER_ROBOT]
    ]


def initialize():
    torch.set_num_threads(1)


@torch.inference_mode()
def run_scene(record):
    scene = data.load(record)
    seed = stable(record["scene_id"], "evaluation")
    y = scene["observation"][:, :3]
    source_truth = scene["truth"][scene["pose"], scene["mass"], :, :3]
    mechanical = source_truth[:, :3].sum(1)
    latent = source_truth[:, 3]
    noisy = y - mechanical
    scores = []
    for budget in BUDGETS:
        visited = np.zeros(len(latent), dtype=int)
        sse = np.zeros((len(MODELS), 3))
        hits = np.zeros_like(sse, dtype=int)
        for support_ids, query_ids in subsets(scene, budget, seed):
            packed, _ = episode(scene, support_ids, query_ids, "full")
            support, query = packed["support"], packed["query"]
            h = support["q"].new_tensor(KERNEL)
            support_mass = support["kg"] / packed["rating"]
            query_mass = query["kg"] / packed["rating"]
            covariance = kernel(support, support, h, support_mass, support_mass)
            covariance.diagonal().add_(NUGGET)
            cross_covariance = kernel(query, support, h, query_mass, support_mass)
            observed = h.new_tensor(
                np.concatenate((latent[support_ids], noisy[support_ids]), axis=1)
            )
            weights = torch.cholesky_solve(observed, torch.linalg.cholesky(covariance))
            clean_center, noisy_center = np.split(
                (cross_covariance @ weights).numpy(), 2, axis=1
            )
            target = latent[query_ids]
            residual = np.stack((-target, clean_center - target, noisy_center - target))
            sse += np.square(residual).sum(axis=1)
            hits += (np.abs(residual) <= TOLERANCE_MM).sum(axis=1)
            visited[query_ids] += 1
        if not np.all(visited == 1) or not np.isfinite(sse).all():
            raise ArithmeticError(f"Invalid query coverage for {record['scene_id']}")
        scores.append({"sse": sse.tolist(), "hits": hits.tolist()})
    return {
        "scene_id": record["scene_id"],
        "model": record["model"],
        "rows": len(latent),
        "single_measurement_noise_sse": float(np.square(noisy - latent).sum()),
        "budget_scores": dict(zip(map(str, BUDGETS), scores)),
    }


def summarize(rows, budget):
    scores = [row["budget_scores"][str(budget)] for row in rows]
    n = np.asarray([row["rows"] for row in rows])
    sse = np.asarray([score["sse"] for score in scores])
    hits = np.asarray([score["hits"] for score in scores])
    point = {}
    for which, name in enumerate(MODELS):
        point[name] = {
            "vector_rms_mm": float(np.sqrt(sse[:, which, :].sum() / n.sum())),
            "axis_hit": (hits[:, which, :].sum(0) / n.sum()).tolist(),
            "all_axis_hit": float(hits[:, which, :].sum() / (3 * n.sum())),
        }
    rng = np.random.default_rng(785741)
    robot_names = np.asarray([row["model"] for row in rows])
    robot_rows = np.stack([
        np.flatnonzero(robot_names == model) for model in np.unique(robot_names)
    ])
    robots = rng.integers(len(robot_rows), size=(5000, len(robot_rows)))
    sampled = robot_rows[robots].reshape(5000, -1)
    total_rows = n[sampled].sum(axis=1)
    paired_rms = np.sqrt(sse[sampled].sum(axis=(1, 3)) / total_rows[:, None])
    paired_hit = hits[sampled].sum(axis=(1, 3)) / (3 * total_rows[:, None])
    return {
        "metrics": point,
        "noisy_minus_clean_vector_rms_mm_ci95": np.quantile(
            paired_rms[:, 2] - paired_rms[:, 1], (0.025, 0.975)
        ).tolist(),
        "clean_minus_noisy_hit_ci95": np.quantile(
            paired_hit[:, 1] - paired_hit[:, 2], (0.025, 0.975)
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with ProcessPoolExecutor(args.workers, initializer=initialize) as executor:
        rows = list(executor.map(run_scene, selected_scenes()))
    n_rows = sum(row["rows"] for row in rows)
    report = {
        "role": ROLE,
        "models": len({row["model"] for row in rows}),
        "installations": len(rows),
        "unique_query_records": n_rows,
        "target": "simulator unknown position conditional mean, world XYZ in mm",
        "kernel_h": KERNEL,
        "common_kernel_nugget": NUGGET,
        "axis_hit_tolerance_mm": TOLERANCE_MM,
        "seed": "V8 evaluation split; deterministic selection of two scenes per model",
        "single_measurement_noise_vector_rms_mm": float(
            np.sqrt(sum(row["single_measurement_noise_sse"] for row in rows) / n_rows)
        ),
        "paired_ci": "5000 robot-cluster bootstrap draws over this development panel",
        "fingerprints_sha256": {
            path.name: data.sha(path)
            for path in (
                Path(__file__), data.role_lock(ROLE), data.T / "model.py", data.T / "bridge.py"
            )
        },
        "by_budget": {str(budget): summarize(rows, budget) for budget in BUDGETS},
        "installations_detail": rows,
    }
    output = Path(__file__).with_name("oracle_support.json")
    data.save(output, report)
    print(output)


if __name__ == "__main__":
    main()
