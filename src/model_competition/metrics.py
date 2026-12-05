"""Validation-only block scores. Store squares until after macro aggregation."""
import numpy as np
from scipy.spatial.distance import pdist

from src.models.ger_v0.validation import point_pose_error
from .evaluation_scores import LEVELS, Z

COORDINATES = ("G_t", "G_r", "E_t", "E_r") + tuple(
    f"{task}_{metric}" for task in "AB"
    for metric in ("position_mm", "rotation_deg", "R_t", "R_r", "joint_nll"))
SQUARED = np.array([not key.endswith("nll") for key in COORDINATES])


def train_reference(data, cuts=None):
    """Use all Train only. Supplied cutpoints must come from the frozen V0 fit."""
    records = data.records("Train")
    if len(records) != 7419 or any(record.role != "Train" for record in records):
        raise ValueError("Scoring scales require complete Train")
    by_model = {}
    distances = None if cuts is not None else np.empty((len(records), 400 * 399 // 2))
    for i, record in enumerate(records):
        ge, r = data.train_labels(record)
        if ge.shape != (400, 6, 12) or r.shape != (400, 3, 6):
            raise ValueError("Invalid Train reference")
        moments = np.r_[(ge**2).mean((0, 1)), (r**2).mean((0, 1))]
        by_model.setdefault(record.model, []).append(moments)
        if distances is not None:
            grid = data.grid(record)
            span = np.ptp(grid.robot["joint_limits_rad"]["value"], axis=1)
            distances[i] = pdist(grid.q / span)
    if len(by_model) != 53:
        raise ValueError("Expected 53 Train models")
    if cuts is None:
        cuts = np.quantile(distances, [1/3, 2/3], overwrite_input=True)
    pooled = np.mean([np.mean(x, axis=0) for x in by_model.values()], axis=0)
    if not np.isfinite(pooled).all() or np.any(pooled <= 0):
        raise ValueError("Invalid Train scales")
    scales = np.sqrt(pooled.reshape(6, 3).sum(1))
    return dict(ge=scales[:4].tolist(), r=scales[4:].tolist(),
                axis=np.sqrt(pooled[12:]).tolist(), ge_axis=np.sqrt(pooled[:12]).tolist(),
                cuts=np.asarray(cuts).tolist())


def _block_mse(error, scales):
    axis_mse = np.mean(error**2, axis=0)
    return axis_mse.reshape(-1, 3).sum(1) / np.square(scales)


def system_es(episode, error, panel, scales, factor=None, independent=False):
    """Score G/E jointly on the same spatial blocks, all six load rows per site."""
    order = np.argsort(episode.indices, kind="stable").reshape(len(episode.configs), 6)
    rows = order[panel.blocks]
    target = (error[rows] / scales).reshape(len(rows), -1)
    if factor is None:
        return np.linalg.norm(target, axis=1).mean()
    if factor.ndim != 3 or factor.shape[:2] != error.shape:
        raise ValueError("Expected G/E latent factor [query row,12,z]")
    # One latent draw is shared by every query row within a joint sample.
    rng = np.random.default_rng(731)
    rank = factor.shape[-1]
    factors = factor[rows] / np.asarray(scales)[:, None]
    if independent:
        noise = rng.normal(size=(*rows.shape, 64, rank))
        draws = (noise @ factors.swapaxes(-1, -2)).transpose(0, 3, 1, 2, 4)
        draws = draws.reshape(len(rows), 64, -1)
    else:
        noise = rng.normal(size=(len(rows), 64, rank))
        draws = noise @ factors.reshape(len(rows), -1, rank).transpose(0, 2, 1)
    energy = np.linalg.norm(draws - target[:, None], axis=-1).mean()
    return energy - .5 * np.mean([pdist(sample).mean() for sample in draws])


def _probability(field, truth, panel, scale):
    residual = (truth - field.mean) / scale
    units = np.outer(scale, scale)
    covariance = field.marginal / units
    root = np.linalg.cholesky(covariance)
    white = np.linalg.solve(root, residual[..., None])
    log_det = 2*np.log(np.diagonal(root, axis1=1, axis2=2)).sum(1)
    nll = .5 * ((np.sum(white**2, axis=(1, 2)) + log_det) / 6 + np.log(2*np.pi))
    sd = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
    radius = np.max(np.abs(root @ panel.point_noise) / sd[..., None], axis=1)
    simultaneous = np.quantile(radius, LEVELS, axis=1)
    z = np.abs(residual) / sd
    second = np.zeros((4, 6, 6))
    second[0] = residual.T @ residual / len(residual) - covariance.mean(0)
    cross = field.covariance_pairs(panel.indices) / units
    for b in np.flatnonzero(panel.count):
        mask = panel.bins == b
        i, j = panel.indices[mask].T
        second[b+1] = residual[i].T @ residual[j] / len(i) - cross[mask].mean(0)
    return dict(**panel.joint(field, residual, scale), marginal_nll=nll.mean(),
                cov=second, available=np.r_[1., panel.count > 0], pairs=panel.count,
                coverage=np.mean(z <= Z[:, None, None], axis=1),
                width=2 * Z[:, None] * (sd * scale).mean(0),
                joint_coverage=np.mean(z.max(axis=1) <= simultaneous, axis=1),
                joint_width=(2*simultaneous[..., None]*sd*scale).mean(1))


def score_pair(episode, truth, pair, panel, reference, *, independent=False):
    """One installation-fold-budget. Prediction producers never receive truth."""
    a, b, *extra = pair
    if (len(extra) > 1 or (a.task, b.task) != ("A", "B")
            or not np.array_equal(a.g_hat, b.g_hat) or not np.array_equal(a.e_hat, b.e_hat)
            or any(not np.array_equal(p.indices, episode.indices) for p in (a, b))):
        raise ValueError("Mismatched A/B episode")
    q, load = episode.query.T
    ge = np.column_stack((truth["G"][q, load] - a.g_hat, truth["E"][q, load] - a.e_hat))
    core = list(_block_mse(ge, reference["ge"]))
    aux = []
    for repeat, prediction in enumerate((a, b)):
        actual = truth["R"][episode.configs, repeat]
        if actual.shape != prediction.field.mean.shape:
            raise ValueError("R must be indexed by unique query configuration")
        prob = _probability(prediction.field, actual, panel, np.asarray(reference["axis"]))
        core.extend(point_pose_error(episode, repeat, prediction.y_hat))
        core.extend(_block_mse(actual - prediction.field.mean, reference["r"]))
        core.append(prob["joint"][0])
        aux.append(prob)
    result = {name: np.stack([p[name] for p in aux]) for name in aux[0]}
    result["system_es"] = system_es(episode, ge, panel, reference["ge_axis"],
                                    extra[0] if extra else None, independent)
    if not all(np.isfinite(x).all() for x in [core, *result.values()]):
        raise ValueError("Nonfinite per-request statistic")
    return np.asarray(core), result
