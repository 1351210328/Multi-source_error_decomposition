"""Validation-only selection from audit-aligned, fixed joint scoring panels."""
from collections import defaultdict

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata

from docs.geu_v5.geu_v5.physics import chart_exp, log_rot


def panel(coordinates, cuts, seed):
    rng = np.random.default_rng(seed)
    n = len(coordinates)
    if n < 2:
        raise ValueError("A joint evaluation requires at least two queries")
    size = min(n, 8)
    distances = cdist(coordinates, coordinates)
    anchors = rng.choice(n, min(n, 4), replace=False)
    nearest = [np.argsort(distances[i], kind="stable")[:size] for i in anchors]
    blocks = nearest + [rng.choice(n, size, replace=False) for _ in range(4)]
    upper = np.column_stack(np.triu_indices(n, 1))
    distance_bin = np.searchsorted(cuts, distances[upper[:, 0], upper[:, 1]], side="right")
    pairs = []
    for level in range(3):
        available = upper[distance_bin == level]
        pairs.append(available[rng.choice(len(available), min(64, len(available)), replace=False)])
    return blocks, pairs


def point_pose_error(episode, repeat, predicted):
    q, load = episode.query.T
    nominal = episode.grid.nominal[q, load]
    actual = episode.grid.actual[q, load, repeat]
    fitted = chart_exp(predicted) @ nominal
    position = 1000 * (actual[:, :3, 3] - fitted[:, :3, 3])
    relative = fitted[:, :3, :3].transpose(0, 2, 1) @ actual[:, :3, :3]
    angle = np.rad2deg(np.linalg.norm(log_rot(relative), axis=1))
    return np.r_[np.mean(np.sum(position**2, axis=1)), np.mean(angle**2)]


def evaluate(prediction, episode, truth, scales, cuts, blocks, pairs, seed):
    task = prediction.task
    repeat = int(task == "B")
    q, load = episode.query.T
    true_r = truth["R"][episode.configs, repeat]
    true_y = truth["total"][q, load, repeat]
    wy = prediction.y_hat
    delta = np.vstack(((prediction.g_hat - truth["G"][q, load]) / scales["G"],
                       (prediction.e_hat - truth["E"][q, load]) / scales["E"],
                       (wy - true_y) / scales["Y"])).reshape(3, -1, 6)
    errors = np.mean(delta**2, axis=1)
    field = prediction.field
    r_scale = scales["R"]
    u = (true_r - field.mean) / r_scale
    std_block = field.marginal / np.outer(r_scale, r_scale)
    factor = np.linalg.cholesky(std_block)
    whitened = np.linalg.solve(factor, u[..., None])[..., 0]
    point_ll = ((whitened**2).sum(axis=1) + 2*np.log(np.diagonal(factor, axis1=-2, axis2=-1)).sum(axis=1)
                + 6*np.log(2*np.pi)).mean() / 12
    covariance = [np.mean(u[:, :, None] * u[:, None, :] - std_block, axis=0)]
    covariance_available = np.array([1., *(float(len(subset) != 0) for subset in pairs)])
    for subset in pairs:
        if len(subset) == 0:
            covariance.append(np.zeros((6, 6)))
            continue
        left, right = subset.T
        covariance.append(np.mean(u[left, :, None] * u[right, None, :] -
                                  field.covariance_pairs(subset) / np.outer(r_scale, r_scale), axis=0))

    rng = np.random.default_rng(seed)
    probabilities = (.5, .8, .95)
    coverage, width = [], []
    site_sd = np.sqrt(np.diagonal(field.marginal, axis1=-2, axis2=-1))
    noise = rng.standard_normal((6, 128))
    joint_radius = np.max(np.abs(factor @ noise / np.sqrt(
        np.diagonal(std_block, axis1=-2, axis2=-1))[..., None]), axis=1)
    observed_radius = np.max(np.abs(true_r - field.mean) / site_sd, axis=1)
    joint_coverage, joint_width = [], []
    for probability in probabilities:
        lo = field.quantile((1-probability)/2)
        hi = field.quantile((1+probability)/2)
        coverage.append(np.mean((true_r >= lo) & (true_r <= hi), axis=0))
        width.append(np.mean(hi - lo, axis=0))
        radius = np.quantile(joint_radius, probability, axis=1)
        joint_coverage.append(np.mean(observed_radius <= radius))
        joint_width.append(np.mean(2 * radius[:, None] * site_sd, axis=0))

    scores = []
    for block in blocks:
        r = true_r[block] / r_scale
        draws = field.sample(rng, 64, block) / r_scale
        energy = np.linalg.norm(draws - r, axis=(1, 2)).mean() - .5 * pdist(draws.reshape(64, -1)).mean()
        i, j = np.triu_indices(len(block), 1)
        squared = (np.sqrt(np.abs(r[i] - r[j])) - np.sqrt(np.abs(draws[:, i] - draws[:, j])).mean(0))**2
        distances = np.linalg.norm(episode.coordinates[block[i]] - episode.coordinates[block[j]], axis=1)
        bins = np.searchsorted(cuts, distances, side="right")
        variogram = np.mean([squared[bins == level].mean() for level in np.unique(bins)])
        nll = -field.logpdf(true_r[block], block, units_scale=r_scale) / (6 * len(block))
        scores.append([nll, energy, variogram])
    return {
        "source_squared": errors, "pose_squared": point_pose_error(episode, repeat, wy),
        "joint_scores": np.mean(scores, axis=0), "marginal_nll": np.asarray(point_ll),
        "r_mean_squared": (u**2).mean(axis=0), "covariance_residual": np.stack(covariance),
        "covariance_available": covariance_available,
        "coverage": np.array(coverage), "interval_width_mm_rad": np.array(width),
        "joint_coverage": np.array(joint_coverage), "joint_width_mm_rad": np.array(joint_width),
    }


class Average:
    def __init__(self):
        self.total = None
        self.count = 0

    def add(self, values):
        if self.total is None:
            self.total = {key: value.copy() for key, value in values.items()}
        else:
            for key, value in values.items():
                self.total[key] += value
        self.count += 1

    def mean(self):
        return {key: value / self.count for key, value in self.total.items()}


def select(dataset, candidates, scales, cuts, views, budgets, seed):
    """Scan the merged physical roles once, keeping labels strictly in the scorer."""
    groups = defaultdict(Average)
    records = dataset.records("Validation")
    if any(record.role != "Validation" for record in records) or not records:
        raise ValueError("Selection requires only combined Validation records")
    for index, record in enumerate(records):
        grid = dataset.grid(record, observations=True)
        episodes = dataset.episodes(record, grid)
        truth = dataset.validation_labels(record)
        for view in views:
            for budget in budgets:
                install = {(alpha, task): Average() for alpha in candidates for task in ("A", "B")}
                for episode in episodes:
                    panel_seed = np.random.SeedSequence([seed, index, episode.fold])
                    blocks, pairs = panel(episode.coordinates, cuts, panel_seed)
                    request = episode.request(budget, "A", view)
                    for alpha, model in candidates.items():
                        context = model.condition(request)
                        for task in ("A", "B"):
                            values = evaluate(context.predict(task), episode, truth, scales, cuts,
                                              blocks, pairs, panel_seed)
                            install[alpha, task].add(values)
                for (alpha, task), average in install.items():
                    groups[alpha, task, view, budget, record.model].add(average.mean())

    per_group = defaultdict(Average)
    for (alpha, task, view, budget, _), average in groups.items():
        per_group[alpha, task, view, budget].add(average.mean())
    tables, selection = {}, {}
    for alpha in candidates:
        rows, task_columns = [], {}
        for task in ("A", "B"):
            aggregate = Average()
            for view in views:
                for budget in budgets:
                    mean = per_group[alpha, task, view, budget].mean()
                    aggregate.add(mean)
                    rows.append({"task": task, "view": view, "budget": budget,
                                 **{key: val.tolist() for key, val in mean.items()},
                                 "position_rmse_mm": float(np.sqrt(mean["pose_squared"][0])),
                                 "rotation_rmse_deg": float(np.sqrt(mean["pose_squared"][1]))})
            task_columns[task] = aggregate.mean()
        a, b = task_columns["A"], task_columns["B"]
        point = np.sqrt((a["source_squared"] + b["source_squared"]) / 2).mean(axis=1)
        columns = dict(zip(("G_rmse", "E_rmse", "Y_rmse"), map(float, point), strict=True))
        for task, entry in task_columns.items():
            for key, value in zip(("NLL", "ES", "VS"), entry["joint_scores"], strict=True):
                columns[f"{task}_{key}"] = float(value)
            columns[f"{task}_coverage_error"] = float(np.abs(
                entry["coverage"] - np.array([.5, .8, .95])[:, None]).mean())
            available = entry["covariance_available"] > 0
            cov = entry["covariance_residual"][available] / entry["covariance_available"][available, None, None]
            columns[f"{task}_covariance_error"] = float(np.linalg.norm(cov, axis=(1, 2)).mean())
        tables[str(alpha)], selection[alpha] = rows, columns
    options = list(candidates)
    ranks = rankdata(np.array([list(selection[alpha].values()) for alpha in options]), axis=0)
    width = {alpha: float(np.mean([np.mean(np.array(row["interval_width_mm_rad"]) / scales["R"]) for row in tables[str(alpha)]]))
             for alpha in options}
    chosen = min(range(len(options)),
                 key=lambda i: (ranks[i].mean(), ranks[i].max(), width[options[i]], -options[i]))
    return options[chosen], {"validation_installations": len(records), "metrics": tables,
                            "selection_columns": selection,
                            "average_ranks": dict(zip(options, ranks.mean(axis=1).tolist(), strict=True))}
