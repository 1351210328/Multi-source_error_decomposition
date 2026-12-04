"""Paired, robot-stratified Validation summaries, selection and V2 contrasts."""
import csv
from collections import defaultdict
from itertools import combinations
import json

import numpy as np
from scipy.stats import rankdata

from src.models.ger_v0.data import ROOT, BUDGETS, json_read
from .evaluation_scores import Z, LEVELS

POINT = ("G", "E", "Y", "R")
METRICS = ("G", "E", "Y", "R", "position_mm", "rotation_rad", "marginal_nll",
           "joint_nll", "es", "vs", "coverage_error", "covariance_error", "width_std",
           "marginal_cov_error", "cross_cov_error", "Y_pooled_AB")


def weights(labels, seed, replicates=2000):
    """First row is the estimand. Each later row resamples whole installations."""
    rng = np.random.default_rng(seed)
    groups = np.unique(labels)
    result = np.empty((replicates+1, len(labels)))
    for label in groups:
        selected = np.flatnonzero(np.asarray(labels) == label)
        n = len(selected)
        result[0, selected] = 1 / (n * len(groups))
        result[1:, selected] = rng.multinomial(n, np.full(n, 1/n), size=replicates) / (n*len(groups))
    return result


def normalized(values, counts):
    return np.divide(values, counts, out=np.full_like(values, np.nan), where=counts > 0)


def scores(data, w, scales):
    """Reduce sufficient statistics before nonlinear operations. Batch bootstrap rows."""
    keys = [k+"_mse" for k in POINT if k+"_mse" in data] + ["pose_mse"]
    if "joint" in data:
        keys += ["joint", "marginal_nll", "coverage", "width", "cov", "available"]
    shapes = {k: data[k].shape[1:] for k in keys}
    source = np.column_stack([data[k].reshape(len(w.T), -1) for k in keys])
    pooled = w @ source
    offset = 0
    values = {}
    for k, shape in shapes.items():
        end = offset + int(np.prod(shape))
        values[k] = pooled[:, offset:end].reshape(len(w), *shape)
        offset = end
    result = {k: np.mean(np.sqrt(np.maximum(values[k+"_mse"], 0)) / scales[k], axis=-1)
              for k in POINT if k+"_mse" in data}
    result["position_mm"], result["rotation_rad"] = np.moveaxis(np.sqrt(values["pose_mse"]), -1, 0)
    y = np.mean(np.sqrt(values["Y_mse"].mean(axis=1)) / scales["Y"], axis=-1)
    result["Y_pooled_AB"] = np.repeat(y[:, None], 2, axis=1)
    if "joint" in data:
        norm = normalized(np.linalg.norm(values["cov"], axis=(-2, -1)), values["available"])
        result.update(zip(("joint_nll", "es", "vs"), np.moveaxis(values["joint"], -1, 0), strict=True))
        result.update(marginal_nll=values["marginal_nll"],
                      coverage_error=np.abs(values["coverage"] - LEVELS[:, None]).mean((-2, -1)),
                      covariance_error=np.nanmean(norm, -1), marginal_cov_error=norm[..., 0],
                      cross_cov_error=np.nanmean(norm[..., 1:], -1),
                      width_std=(values["width"]/scales["R"]).mean((-2, -1)))
    return result


def rank(candidates):
    """Array layout is budget × task × metric. Rank columns equally at each budget."""
    columns, widths = [], []
    for row in candidates.values():
        probability = row[..., [6, 7, 8, 9, 10, 13, 14]]
        columns.append(np.column_stack([row[..., [0, 1, 15]].mean(1), probability.reshape(len(row), -1)]))
        widths.append(row[..., 12].mean())
    matrix = np.stack(columns)
    if not np.isfinite(matrix).all():
        raise ValueError("Incomplete primary ranking columns")
    ranks = rankdata(matrix, axis=0).mean(axis=(1, 2))
    values = matrix.mean(axis=1)
    pareto = [not np.any(np.all(values <= v, axis=1) & np.any(values < v, axis=1)) for v in values]
    order = sorted(range(len(ranks)), key=lambda i: (ranks[i], widths[i]))
    names = list(candidates)
    return {"order": [names[i] for i in order],
            "columns": ["G", "E", "Y_pooled_AB"] + [
                task+"_"+METRICS[i] for task in "AB" for i in (6, 7, 8, 9, 10, 13, 14)],
            "mean_rank": dict(zip(names, ranks.tolist(), strict=True)),
            "pareto": dict(zip(names, pareto, strict=True)),
            "column_means": dict(zip(names, values.tolist(), strict=True))}


def cdf_bounds(knots, w, level):
    # Quantile of each mixture lies between mixtures of the enclosing endpoints.
    bounds = []
    for portion in (knots[:, :-1], knots[:, 1:]):
        ordered = portion.reshape(-1, portion.shape[-1])
        mass = np.repeat(w / portion.shape[1], portion.shape[1])
        target = []
        for col in ordered.T:
            order = np.argsort(col)
            index = np.searchsorted(mass[order].cumsum(), level-1e-12)
            target.append(col[order[index]])
        bounds.append(target)
    return np.array(bounds)


def details(data, w, task):
    results = {}
    for k, rows in data.items():
        if k == "knots":
            results["pose_p95_bounds"] = cdf_bounds(rows[:, task, :, :2], w, .95)
            if rows.shape[-1] > 2:
                results["width_p90_bounds"] = 2 * Z[:, None, None] * cdf_bounds(rows[:, task, :, 2:], w, .9)
            continue
        x = rows[:, task]
        if k == "closure_max":
            results[k] = x.max(0)
        else:
            results[k] = np.tensordot(w, x, axes=1)
    for k in list(results):
        if k.endswith("_mse"):
            results[k[:-4]+"_rmse"] = np.sqrt(results.pop(k))
    for k in (*POINT, "GE"):
        if k+"_rmse" in results:
            results[k+"_vector_rms"] = np.linalg.norm(results[k+"_rmse"].reshape(2, 3), axis=1)
    if "cov" in results:
        results["coverage_minus_nominal"] = results["coverage"] - LEVELS[:, None]
        results["cov"] = normalized(results["cov"], results["available"][:, None, None])
        results["spatial"] = normalized(results["spatial"], results["available"][1:, None, None])
        results["r1_r2_moments"] = normalized(
            results["r1_r2_moments"], results["available"][1:, None, None])
        results["oracle_cov"] = normalized(results["oracle_cov"], results["available"])
        results["vs_bins"] = normalized(results["vs_bins"], results["vs_available"][:, None])
    for key in ("delta_e_direction", "delta_g_direction"):
        if key in results:
            results[key][0] = normalized(*results[key])
    if "strata" in results:
        strata = results["strata"]
        strata[..., 1:] = normalized(strata[..., 1:], strata[..., :1])
        strata[..., 1:5] = np.sqrt(strata[..., 1:5])
    if "torque_error" in results:
        results["torque_rmse"] = np.sqrt(normalized(
            results.pop("torque_error"), results["torque_fraction"][..., None]))
    return {key: value.tolist() for key, value in results.items()}


def clean(obj):
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    return obj


def publish(path, content):
    if path.exists():
        if path.read_bytes() != content.encode("utf8"):
            raise FileExistsError(path)
        return
    with path.open("x", encoding="utf8", newline="") as stream:
        stream.write(content)


def write_json(path, content):
    publish(path, json.dumps(clean(content), allow_nan=False, separators=(",", ":")) + "\n")


def write_table(path, rows):
    import io
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    for row in rows:
        writer.writerow([format(x, ".10g") if isinstance(x, float) and np.isfinite(x)
                         else "" if isinstance(x, float) else x for x in row])
    publish(path, stream.getvalue())


def intervals(rows, prefix, values):
    present = np.isfinite(values[0])
    lower, upper = np.full((2, *present.shape), np.nan)
    lower[present], upper[present] = np.nanquantile(values[1:, present], [.025, .975], axis=0)
    for t, task in enumerate("AB"):
        for j, metric in enumerate(METRICS):
            if np.isfinite(values[0, t, j]):
                rows.append([*prefix, task, metric, values[0, t, j], lower[t, j], upper[t, j]])


def group_names(names):
    groups = defaultdict(list)
    for name in names:
        groups["B" if name in ("B_17", "B_29", "B_43") else name].append(name)
    return groups


def group_weights(labels):
    return np.array([(labels == m)/np.count_nonzero(labels == m) for m in np.unique(labels)])


def read_budget(paths, offset, dtype, b):
    # One file handle at a time: many Linux workers have a 1024-file soft limit.
    budget = np.empty(len(paths), dtype=dtype)
    for i, path in enumerate(paths):
        if path.stat().st_size != offset + len(BUDGETS)*dtype.itemsize:
            raise ValueError(f"Installation statistic layout changed in {path}")
        with path.open("rb") as stream:
            stream.seek(offset+b*dtype.itemsize)
            if stream.readinto(budget[i:i+1]) != dtype.itemsize:
                raise EOFError(path)
    return budget


def compare(output, records, names, scales, seed, thresholds):
    from .evaluation import CELLS
    groups = group_names(names)
    labels = np.array([r.model for r in records])
    manifest = json_read(ROOT / "configs/split_manifest_v531.json")
    clusters = {row["model"]: row["structure"] for row in manifest["models"]}
    models = np.unique(labels)
    structures = np.array([clusters[m] for m in models])
    pending = {}
    summary = [["view", "budget", "model", "task", "installations", "robots", *METRICS]]
    geometry = [["method", "budget", "robot", "structure", "length_m", "size_bin", "G_true_mm",
                 "G_pred_mm", "G_true_rad", "G_pred_rad", "delta_G_rmse_mm", "delta_G_rmse_rad"]]
    variation = [["view", "budget", "model", "task", "metric", "minimum", "maximum", "sd"]]
    interval_header = ["comparison", "budget", "model", "task", "metric", "estimate", "lo95", "hi95"]
    primary = {}
    meta = [json_read(output/"detail"/r.directory/"complete.json") for r in records]
    for cell in CELLS:
        print(f"Reducing {cell}", flush=True)
        files = [output/"detail"/record.directory/f"{cell}.npy" for record in records]
        first = np.load(files[0], mmap_mode="r", allow_pickle=False, max_header_size=65536)
        tables = {name: [] for name in names}
        comparisons = [interval_header]
        stratum = [["budget", "task", "method", "level", "group", "n", *METRICS]]
        runs = defaultdict(list)
        for b, budget in enumerate(BUDGETS):
            block = read_budget(files, first.offset, first.dtype, b)
            valid = np.flatnonzero(np.isfinite(block["support"][:, 0]))
            if not len(valid):
                continue
            if len(valid) < len(records):
                block = block[valid]
            robots = labels[valid]
            w = weights(robots, seed)
            per_model = group_weights(robots)
            cluster = group_weights(np.array([clusters[m] for m in np.unique(robots)])) @ per_model
            all_w = np.vstack((w, per_model, cluster))
            trials = {}
            for name in names:
                data = {key.split("/")[1]: block[key] for key in block.dtype.names
                        if key.startswith(name+"/")}
                values = scores(data, all_w, scales)
                if cell == "full" and "g_power" in data and "segments_m" in thresholds:
                    power = per_model @ data["g_power"][:, 0].reshape(len(robots), 12)
                    amplitude = np.sqrt(power.reshape(-1, 2, 2, 3).sum(-1))
                    delta = np.sqrt((per_model @ data["delta_g_mse"][:, 0]).reshape(-1, 2, 3).sum(-1))
                    for i, robot in enumerate(np.unique(robots)):
                        length = sum(thresholds["segments_m"][robot])
                        geometry.append([name, budget, robot, clusters[robot], length,
                                         np.searchsorted(thresholds["length_m"], length),
                                         *amplitude[i].T.ravel(), *delta[i]])
                full = np.stack([values.get(key, np.full((len(all_w), 2), np.nan))
                                 for key in METRICS], axis=-1)
                trials[name] = full[:len(w)]
                if name in ("B_17", "B_29", "B_43"):
                    for t, task in enumerate("AB"):
                        summary.append([cell, budget, name, task, len(valid), len(per_model), *full[0, t]])
                for t, task in enumerate("AB"):
                    tables[name].append(dict(budget=budget, task=task, installations=len(valid),
                                             support=(w[0] @ block["support"]).tolist(),
                                             **details(data, w[0], t)))
                if name != "B0":
                    for i, group in enumerate([*np.unique(robots), *np.unique([clusters[m] for m in robots])]):
                        is_model = i < len(per_model)
                        count = np.count_nonzero(all_w[len(w)+i])
                        for t, task in enumerate("AB"):
                            stratum.append([budget, task, name, "model" if is_model else "structure",
                                            group, count, *full[len(w)+i, t]])
            merged = {}
            for group, members in groups.items():
                first_trial = trials[members[0]]
                # Center before averaging to preserve exact ties between identical predictions.
                merged[group] = first_trial + np.mean([trials[n]-first_trial for n in members], axis=0)
            for group, members in groups.items():
                if len(members) > 1:
                    values = np.stack([trials[n][0] for n in members])
                    for t, task in enumerate("AB"):
                        for j, metric in enumerate(METRICS):
                            x = values[:, t, j]
                            variation.append([cell, budget, group, task, metric, x.min(), x.max(), x.std(ddof=1)])
            for group, values in merged.items():
                runs[group].append(values)
                for t, task in enumerate("AB"):
                    summary.append([cell, budget, group, task, len(valid), len(per_model), *values[0, t]])
                intervals(comparisons, [cell, budget, group], values)
                if cell == "full" and b:
                    intervals(comparisons, ["adjacent", budget, group], values-runs[group][-2])
                if cell != "full" and len(valid) == len(records):
                    intervals(comparisons, [cell+"-full", budget, group], values-primary[group][b])
            if cell == "full":
                for a, other in combinations(merged, 2):
                    intervals(comparisons, [cell, budget, f"{a}-{other}"], merged[a]-merged[other])
        for name, table in tables.items():
            write_json(output/f"details_{name}_{cell}.json", table)
        if cell == "full":
            primary = {name: np.stack(rows) for name, rows in runs.items()}
            for a, other in combinations(primary, 2):
                intervals(comparisons, [cell, "mean", f"{a}-{other}"], (primary[a]-primary[other]).mean(0))
        elif cell.startswith(("spread", "clustered")):
            pending[cell] = runs
        write_table(output/("intervals.csv" if cell == "full" else f"intervals_{cell}.csv"), comparisons)
        for level in ("model", "structure"):
            write_table(output/f"{level}_{cell}.csv", [stratum[0]]+[r for r in stratum[1:] if r[3] == level])
        del files
    contrasts = [interval_header]
    for name in groups:
        sw, sn, cw, cn = (pending[cell][name] for cell in CELLS[-4:])
        for b, (x, y, z, u) in enumerate(zip(sw, sn, cw, cn, strict=True)):
            for label, change in (("spread-clustered_wide", x-z), ("spread-clustered_narrow", y-u),
                                  ("wide-narrow_spread", x-y), ("wide-narrow_clustered", z-u),
                                  ("interaction", x-y-z+u)):
                intervals(contrasts, [label, BUDGETS[b], name], change)
            if b:
                intervals(contrasts, ["small_wide-large_narrow", BUDGETS[b], name], sw[b-1]-u)
    write_table(output/"v2_contrasts.csv", contrasts)
    write_table(output/"validation_metrics.csv", summary)
    write_table(output/"seed_variation.csv", variation)
    write_table(output/"geometry.csv", geometry)
    selected = rank({name: primary[name][:, 0] for name in ("A", "B", "C", "D")})
    selected.update(validation_installations=len(records), models=len(models),
                    structures=len(np.unique(structures)), bootstrap=2000, seed=seed,
                    thresholds=thresholds, workers_peak_rss_kib=max(x["worker_peak_rss_kib"] for x in meta),
                    unavailable_count=sum(len(x["unavailable"]) for x in meta))
    write_json(output/"model_comparison.json", selected)
    return selected
