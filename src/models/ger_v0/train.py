"""Fit V0 on Train and choose a frozen artifact on combined Validation."""
import argparse
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import numpy as np
import scipy
from scipy.spatial.distance import pdist

from .data import BUDGETS, ROOT, VIEWS, Production, json_read
from .model import FeatureMoments, Model, RidgeMoments, design
from .probability import fit_kernel
from .validation import select

TRAIN_VIEWS = ("full", "no_physical", "no_load", "native")


@dataclass(frozen=True)
class Settings:
    ridge_alphas: tuple = (.001, .01, .1)
    gp_installations: int = 128
    gp_configurations: int = 64
    gp_iterations: int = 60
    seed: int = 731
    validation_budgets: tuple = BUDGETS
    validation_views: tuple = ("full",)

    def __post_init__(self):
        if (not self.ridge_alphas or any(not np.isfinite(a) or a <= 0 for a in self.ridge_alphas)
                or len(set(self.ridge_alphas)) != len(self.ridge_alphas)
                or self.gp_installations < 1 or self.gp_configurations < 2 or self.gp_iterations < 1
                or self.seed < 0 or not self.validation_budgets or not self.validation_views
                or set(self.validation_budgets) - set(BUDGETS)
                or set(self.validation_views) - set(VIEWS)
                or len(set(self.validation_budgets)) != len(self.validation_budgets)
                or len(set(self.validation_views)) != len(self.validation_views)):
            raise ValueError("Invalid V0 fitting or evaluation configuration")


def normalize_scale(squared):
    if not np.isfinite(squared).all() or np.any(squared < 0):
        raise ValueError("Invalid Training label/reference scale")
    return np.where(squared > 0, np.sqrt(squared), 1.)


def gp_panel(records, limit, rng):
    """Sample balanced model groups, with installation keys used only for offline routing."""
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[record.model].append(index)
    queues = deque(deque(rng.permutation(indices)) for indices in groups.values())
    selected = set()
    while queues and len(selected) < limit:
        group = queues.popleft()
        selected.add(group.popleft())
        if group:
            queues.append(group)
    return selected


def fit(dataset, settings, *, competition=None):
    """Train-only estimation of all coefficients, scales and observation discrepancy."""
    records = dataset.records("Train")
    if len(records) < 3 or any(record.role != "Train" for record in records):
        raise ValueError("Fitting requires at least three Train installations")
    rng = np.random.default_rng(settings.seed)
    selected = gp_panel(records, settings.gp_installations, rng)
    gp_data = []
    scales = {name: np.zeros(6) for name in ("G", "E", "R", "Y")}
    q_moments = FeatureMoments()
    feature_moments = FeatureMoments()
    # Hold out complete Train installations to estimate system model discrepancy.
    fold_ids = np.empty(len(records), dtype=int)
    fold_ids[rng.permutation(len(records))] = np.arange(len(records)) % 3
    distances = []
    for index, record in enumerate(records):
        grid = dataset.grid(record)
        source, r = dataset.train_labels(record)
        if (source.shape != (*grid.nominal.shape[:2], 12) or r.shape != (len(grid.q), 3, 6)
                or not np.isfinite(source).all() or not np.isfinite(r).all()):
            raise ValueError("Invalid Train source label tensor")
        q_moments.add(grid.q)
        scales["G"] += np.mean(source[..., :6]**2, axis=(0, 1))
        scales["E"] += np.mean(source[..., 6:]**2, axis=(0, 1))
        scales["R"] += np.mean(r**2, axis=(0, 1))
        y = (source[..., :6] + source[..., 6:])[:, :, None, :] + r[:, None, :, :]
        scales["Y"] += np.mean(y**2, axis=(0, 1, 2))
        for view in TRAIN_VIEWS:
            feature_moments.add(grid.feature_rows(view))
        if index in selected:
            ids = rng.choice(len(grid.q), min(len(grid.q), settings.gp_configurations), replace=False)
            span = np.ptp(grid.robot["joint_limits_rad"]["value"], axis=1)
            gp_data.append((grid.q[ids], r[ids], span))
            if competition is not None:
                distances.append(pdist(grid.q / span))
        if competition is not None and index % 250 == 0:
            print("train moments", index, flush=True)
    scales = {name: normalize_scale(value / len(records)) for name, value in scales.items()}
    joint_scale = q_moments.freeze().scale
    feature_scale = feature_moments.freeze()
    kernels = {}
    diagnostics = {}
    for view in ("visible", "hidden"):
        if competition is not None:
            print("GP", view, len(gp_data), flush=True)
        fields = [(q / (span if view == "visible" else joint_scale), r) for q, r, span in gp_data]
        kernels[view], diagnostics[view] = fit_kernel(fields, max_iterations=settings.gp_iterations)
    cuts = np.quantile(np.concatenate(distances or [pdist(q/span) for q, _, span in gp_data]),
                       [1/3, 2/3], overwrite_input=True)
    distances.clear()

    moments = [RidgeMoments.empty(len(feature_scale.center) + 1) for _ in range(3)]
    y_cross = np.zeros((len(feature_scale.center) + 1, 6))
    for record, fold in zip(records, fold_ids, strict=True):
        grid = dataset.grid(record)
        source, r = dataset.train_labels(record)
        if competition is not None:
            target = source[..., :6] + source[..., 6:] + r.mean(axis=1)[:, None, :]
        for view in TRAIN_VIEWS:
            x = design(feature_scale, grid.feature_rows(view))
            moments[fold].add(x, source.reshape(-1, 12))
            if competition is not None:
                y_cross += x.T @ target.reshape(-1, 6)
    total = RidgeMoments(sum(item.gram for item in moments), sum(item.cross for item in moments))
    if competition is not None:
        competition["B0"] = RidgeMoments(total.gram, y_cross).coefficients(
            settings.ridge_alphas[0], scales["Y"])
        print("train crossfit", flush=True)
    target_scale = np.r_[scales["G"], scales["E"]]
    crossfit = [
        {alpha: RidgeMoments(total.gram - moment.gram, total.cross - moment.cross).coefficients(
            alpha, target_scale) for alpha in settings.ridge_alphas}
        for moment in moments
    ]
    discrepancy = {alpha: np.zeros((2, 6)) for alpha in settings.ridge_alphas}
    for record, fold in zip(records, fold_ids, strict=True):
        grid = dataset.grid(record)
        source, _ = dataset.train_labels(record)
        for view in TRAIN_VIEWS:
            x = design(feature_scale, grid.feature_rows(view))
            for alpha in settings.ridge_alphas:
                error = (x @ crossfit[fold][alpha]).reshape(source.shape) - source
                system = error[..., :6] + error[..., 6:]
                center = system.mean(axis=1, keepdims=True)
                loads = system.shape[1]
                local = ((system-center)**2).mean(axis=(0, 1)) * loads / max(loads-1, 1)
                shared = np.mean(center[:, 0]**2, axis=0) - local / loads
                discrepancy[alpha] += np.stack((shared, local))
    models = {}
    for alpha in settings.ridge_alphas:
        shared, row = discrepancy[alpha] / (len(records) * len(TRAIN_VIEWS))
        models[alpha] = Model(feature_scale, total.coefficients(alpha, target_scale),
                              joint_scale, kernels["visible"], kernels["hidden"],
                              np.maximum(shared, 0.), np.maximum(row, (1e-3*scales["R"])**2))
    for view, kernel in kernels.items():
        diagnostics[view].update(length=kernel.length, repeat_correlation=kernel.eta,
                                 standard_deviation_mm_rad=kernel.scale.tolist())
    return models, scales, cuts, {"train_installations": len(records), "gp": diagnostics,
                                  "gp_configurations_per_installation": settings.gp_configurations}


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, ensure_ascii=False, indent=2)
        stream.write("\n")


def revision():
    release = ROOT / "DEPLOYMENT_MANIFEST.json"
    if release.is_file():
        return json_read(release)["commit"]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def run(dataset, settings, output, *, provenance):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "started.json", {"when_utc": datetime.now(timezone.utc).isoformat(),
                                        "settings": asdict(settings), "numpy": np.__version__,
                                        "scipy": scipy.__version__, **provenance})
    try:
        models, scales, cuts, report = fit(dataset, settings)
        chosen, selection = select(dataset, models, scales, cuts, settings.validation_views,
                                    settings.validation_budgets, settings.seed)
        models[chosen].save(output / "model.npz")
        write_json(output / "summary.json",
                   {"status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "selected_ridge_alpha": chosen, "train": report, "validation": selection,
                    "training_label_scales": {k: v.tolist() for k, v in scales.items()},
                    "configuration_distance_cuts": cuts.tolist()})
        return chosen
    except Exception as exc:
        write_json(output / "failure.json", {"status": "failed",
                                            "finished_utc": datetime.now(timezone.utc).isoformat(),
                                            "error": repr(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    source = Production(args.dataset)
    output = args.output.resolve()
    if output == source.root or source.root in output.parents:
        raise ValueError("Training artifacts must be kept outside the frozen dataset")
    settings = Settings(**json_read(args.config))
    run(source, settings, output, provenance={"commit": revision(), "dataset": str(source.root),
                                              "dataset_fingerprint": source.fingerprint})


if __name__ == "__main__":
    main()
