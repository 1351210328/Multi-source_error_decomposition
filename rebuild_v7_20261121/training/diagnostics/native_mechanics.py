"""Check the fully visible mechanical operator on one preselected TRAIN case per robot."""

from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from training import data
from training.bridge import select, ten
from training.mechanics import exact, scale_flex


def physical_case(rec):
    scene = data.load(rec)
    g = scene["geom"]
    pose = np.repeat(np.arange(len(g["q"])), len(scene["masses"]))
    load = np.tile(np.arange(len(scene["masses"])), len(g["q"]))
    mass = scene["masses"][load]
    com = scene["com"][load]
    rows = select(g, pose, load, mass, np.ones(len(load)), com, np.ones_like(com))
    theta = scene["theta"].copy()
    theta[3:9] = np.deg2rad(theta[3:9]) * g["reach"]
    theta[9:] *= scale_flex(g["reach"], g["rating"])
    with torch.no_grad():
        result = exact(
            rows, ten(theta), g["reach"], g["rating"], ten(mass / g["rating"]), ten(com)
        ).numpy()
    result[:, :, 3:] *= 180.0 / (np.pi * g["reach"])
    residual = result - scene["truth"][pose, load, :3]
    assert np.isfinite(residual).all()
    return {
        "robot": rec["model"],
        "training_scene": rec["scene_id"],
        "conditions": len(pose),
        "geometry_sha256": data.sha(data.G / "models" / (rec["model"] + ".json")),
        "receipt_sha256": data.sha(data.G / "receipts" / (rec["scene_id"] + ".json")),
        "source_order": ["translation", "effective_joint_bias", "load"],
        "max_axis_mm": np.abs(residual[:, :, :3]).max((0, 2)).tolist(),
        "max_axis_deg": np.abs(residual[:, :, 3:]).max((0, 2)).tolist(),
        "vector_rms_mm": np.sqrt(
            np.mean(np.sum(residual[:, :, :3] ** 2, axis=2), axis=0)
        ).tolist(),
        "vector_rms_deg": np.sqrt(
            np.mean(np.sum(residual[:, :, 3:] ** 2, axis=2), axis=0)
        ).tolist(),
    }


def main():
    torch.set_num_threads(1)
    train = data.split("train")
    by_robot = {}
    for row in sorted(train, key=lambda r: (r["instance_index"], r["scene_id"])):
        by_robot.setdefault(row["model"], row)
    out = HERE / "native_cases"
    out.mkdir(exist_ok=True)
    while True:
        for model, row in by_robot.items():
            report = out / (model + ".json")
            if (
                report.exists()
                or not (data.G / "receipts" / (row["scene_id"] + ".json")).exists()
            ):
                continue
            result = physical_case(row)
            data.save(report, result)
            print(model, row["scene_id"], result["max_axis_mm"], flush=True)
        if len(list(out.glob("*.json"))) == len(by_robot):
            break
        time.sleep(45)
    rows = [data.read(out / (m + ".json")) for m in sorted(by_robot)]
    data.save(
        HERE / "native_mechanics.json",
        dict(
            purpose="Fully visible physics fidelity before learning; one prespecified first training installation for each of 37 familiar models",
            models=len(rows),
            cases=rows,
        ),
    )


if __name__ == "__main__":
    main()
