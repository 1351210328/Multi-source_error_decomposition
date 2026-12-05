"""Fit Train-only neural input statistics and GP prerequisites, never baseline contenders."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback

import numpy as np
import scipy
from scipy.spatial.distance import pdist

from src.models.ger_v0.data import ROOT, Production, digest, json_read
from src.models.ger_v0.model import FeatureMoments, Model
from src.models.ger_v0.probability import fit_kernel
from src.models.ger_v0.train import TRAIN_VIEWS, normalize_scale, revision, write_json
from .panels import FitScope, panels, partition

CONFIG = ROOT / "configs/deep_learning_competition/protocol.json"


def key_hash(records):
    return hashlib.sha256("\n".join(r.directory for r in records).encode()).hexdigest()


def fit_inputs(scope):
    features, joints = FeatureMoments(), FeatureMoments()
    squares = {name: np.zeros(6) for name in "GERY"}
    rng = np.random.default_rng(731)
    samples, distances, hidden_distances = [], [], []
    for record in scope.train:
        grid = scope.grid(record)
        ge, r = scope.train_labels(record)
        g, e = np.split(ge, 2, axis=-1)
        for name, values in (("G", g), ("E", e), ("R", r),
                             ("Y", (g+e)[:, :, None] + r[:, None])):
            squares[name] += np.mean(values.reshape(-1, 6)**2, axis=0)
        joints.add(grid.q)
        for view in TRAIN_VIEWS:
            features.add(grid.feature_rows(view))
        selected = rng.choice(len(grid.q), 64, replace=False)
        span = np.ptp(grid.robot["joint_limits_rad"]["value"], axis=1)
        samples.append((grid.q, r[selected], selected, span))
        distances.append(pdist(grid.q / span))
    scales = {k: normalize_scale(v / len(samples)) for k, v in squares.items()}
    joint_scale = joints.freeze().scale
    kernels, report = [], {}
    for group in ("visible", "hidden"):
        inputs = []
        for q, field, ids, span in samples:
            normalized = q / (span if group == "visible" else joint_scale)
            if group == "hidden":
                hidden_distances.append(pdist(normalized))
            inputs.append((normalized[ids], field))
        kernel, info = fit_kernel(inputs, max_iterations=60)
        report[group] = dict(info, estimated_eta=kernel.eta, eta=.3, length=kernel.length,
                             scale=kernel.scale.tolist())
        kernels.append(replace(kernel, eta=.3))
    # This container exposes only the neural scales and kernels. Ridge ablations
    # require an independently verified reference, never this empty coefficient array.
    frozen = features.freeze()
    bundle = Model(frozen, np.empty((0, 12)), joint_scale, *kernels, np.zeros(6), np.zeros(6))
    cuts = {name: np.quantile(np.concatenate(values), [1/3, 2/3], overwrite_input=True).tolist()
            for name, values in (("visible", distances), ("hidden", hidden_distances))}
    return bundle, scales, report, cuts


def prepare_one(job):
    dataset, output, fold = job
    start = perf_counter()
    data = Production(dataset)
    train, monitor = panels(data, pilot=True)
    fit, held = partition(train, fold)
    folder = output / ("main" if fold == -1 else f"shadow{fold}")
    folder.mkdir()
    scope = FitScope(data, fit)
    bundle, scales, kernels, cuts = fit_inputs(scope)
    path = folder / "inputs.npz"
    before = perf_counter()
    bundle.save(path)
    elapsed = perf_counter() - before
    result = dict(fold=fold, fit=len(fit), held=len(held), fit_hash=key_hash(fit),
                  held_hash=key_hash(held), monitor_hash=key_hash(monitor),
                  samples_per_field=64, repetitions=3, kernel=kernels, cuts=cuts,
                  scales={k: v.tolist() for k,v in scales.items()}, input_sha256=digest(path),
                  write_seconds=elapsed, bytes=path.stat().st_size, seconds=perf_counter()-start)
    write_json(folder / "metadata.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(ROOT) or out.is_relative_to(args.dataset.resolve()):
        raise ValueError("Use a fresh run outside the dataset and release")
    out.mkdir(parents=True, exist_ok=False)
    receipt = dict(commit=revision(), command=sys.argv, seed=731, config_sha256=digest(CONFIG),
                   python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                   device="cpu", run_id=out.name)
    try:
        data = Production(args.dataset)
        receipt["fingerprint"] = data.fingerprint
        train, monitor = panels(data, pilot=True)
        write_json(out / "started.json", receipt)
        write_json(out / "panels.json", {"train": [r.directory for r in train],
                                         "monitor": [r.directory for r in monitor]})
        start = perf_counter()
        byte_count = 0
        for row in train:
            for name in ("episodes.npz", "observations.npz", "truth.npz"):
                byte_count += data._path(row, name).stat().st_size
        receipt["verified_bytes"] = byte_count
        receipt["read_and_hash_seconds"] = perf_counter() - start
        with ProcessPoolExecutor(max_workers=4) as pool:
            receipt["fits"] = list(pool.map(prepare_one, [(args.dataset, out, i) for i in range(-1, 3)]))
        receipt["status"] = "complete"
    except BaseException:
        receipt.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        write_json(out / "receipt.json", receipt)


if __name__ == "__main__":
    main()
