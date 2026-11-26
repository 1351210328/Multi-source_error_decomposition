"""Replay locked V8 position-only shifts and single-source interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from V8.geometry_addback.candidate import forward as deployed
from V8.studies.conditions import KINDS, pack, panel, scene_bank
from V8.training import data
from V8.training.bridge import BUDGETS, stable, subsets
from V8.training.public_api import released
from V9.sim.field import posterior, variants


TARGETS = ("installation", "joint", "payload", "unknown")


def initialize(path):
    global net, calibration
    torch.set_num_threads(1)
    net = released()
    calibration = data.read(path)


@torch.inference_mode()
def evaluate(case):
    panel_name, record = case
    scene_id = record["scene_id"]
    worlds = scene_bank(panel_name, record)
    original = worlds["nominal"]
    counts = np.zeros((len(KINDS[panel_name]), 2, 5))
    response = np.zeros((4, 2, 3))
    candidate = calibration["variants_by_profile"]["position_only"]
    for budget in BUDGETS:
        multiplier = calibration["multipliers"][str(budget)]["position_only"]["adaptive"]
        for fold, (support, query) in enumerate(
            subsets(original, budget, stable(scene_id, "V8-study-folds"))
        ):
            mask_seed = stable(scene_id, "position_only", fold, "V8-study-mask")
            for k, variant in enumerate(KINDS[panel_name]):
                scene = worlds[variant]
                packed, truth = pack(scene, support, query, "position_only", mask_seed)
                truth = truth[:, :, :3]
                base = deployed(net, packed)
                field = posterior(net, packed, calibration["prior"])
                output = variants(base, field)[candidate]
                points = np.stack((base["parts"].numpy()[:, :, :3], output.numpy()[:, :, :3]))
                error = points - truth
                observed = scene["observation"][query, :3]
                counts[k, :, 0] += len(query)
                counts[k, :, 1] += (np.abs(error) <= 0.158004).sum((1, 2, 3))
                counts[k, :, 2] += np.square(points.sum(2) - observed).sum((1, 2))
                counts[k, :, 3] += (np.abs(error[:, :, 3]) <= 0.158004).sum((1, 2))
                counts[k, 1, 4] += (
                    np.abs(error[1, :, 3]) <= multiplier * field["scale"].numpy()
                ).all(1).sum()
                if variant == "nominal":
                    reference, reference_truth = points, truth
                if variant.startswith("off"):
                    cut = int(variant[-1])
                    effect = reference_truth - truth
                    residual = reference - points - effect
                    energy = np.square(residual).sum((1, 3))
                    response[cut, :, 0] += np.square(effect[:, cut]).sum()
                    response[cut, :, 1] += energy[:, cut]
                    response[cut, :, 2] += energy[:, np.arange(4) != cut].sum(1)
    return record["role"], scene_id, len(original["pose"]), counts, response


def report(panel_name, rows):
    counts = sum(row[3] for row in rows)
    energy = sum(row[4] for row in rows)
    return {
        "installations": len(rows),
        "unique_observations": sum(row[2] for row in rows),
        "scene_ids": [row[1] for row in rows],
        "conditions": {
            variant: {
                model: {
                    "queries": int(n),
                    "four_source_hit": h / (12 * n),
                    "observed_position_vector_rms_mm": np.sqrt(sse / n),
                    "unknown_position_hit": uh / (3 * n),
                    "unknown_position_joint_coverage": covered / n if model == "v9" else None,
                }
                for model, (n, h, sse, uh, covered) in zip(("v8", "v9"), values)
            }
            for variant, values in zip(KINDS[panel_name], counts)
        },
        "source_interventions": {
            source: {
                model: {"own_error_ratio": np.sqrt(own / denom), "other_error_ratio": np.sqrt(other / denom)}
                for model, (denom, own, other) in zip(("v8", "v9"), values)
            }
            for source, values in zip(TARGETS, energy)
            if values[0, 0] > 0
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    result = {"profile": "position_only", "budgets": BUDGETS}
    with ProcessPoolExecutor(
        args.workers, initializer=initialize, initargs=(args.calibration,)
    ) as pool:
        for panel_name in ("studies", "external_m800"):
            cases = panel(panel_name)
            rows = list(pool.map(evaluate, [(panel_name, r) for r in cases]))
            result[panel_name] = {"pooled": report(panel_name, rows)}
            roles = sorted({row[0] for row in rows})
            if len(roles) > 1:
                for role in roles:
                    result[panel_name][role] = report(panel_name, [row for row in rows if row[0] == role])
            data.save(args.output, result)
            print(f"{panel_name}: scored {len(rows)} installations", flush=True)


if __name__ == "__main__":
    main()
