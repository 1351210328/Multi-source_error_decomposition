"""Batched V0 conditioning for validated competition episodes."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from docs.geu_v5.geu_v5.physics import chart_log
from .model import Prediction
from .probability import ConditionalField, ConditionedSupport, matern32
from .public import BUDGETS, Observation


class AxisField(ConditionalField):
    """Independent axes, with reduction stored as [axis, support, query]."""

    @property
    def marginal(self):
        variance = 1 - np.einsum("asq,asq->qa", self.reduction, self.reduction)
        return (variance * self.kernel.scale**2)[:, :, None] * np.eye(6)

    def _normalized_covariance(self, indices):
        q = self.coordinates[indices]
        root = self.reduction[:, :, indices]
        values = self.kernel.spatial(q, q) - root.transpose(0, 2, 1) @ root
        blocks = values.transpose(1, 0, 2)[..., None] * np.eye(6)[:, None, :]
        return blocks.reshape(6*len(indices), 6*len(indices))

    def covariance_pairs(self, pairs):
        i, j = pairs.T
        correlation = self.kernel.paired(self.coordinates[i], self.coordinates[j])
        reduction = np.einsum("asi,asi->ia", self.reduction[:, :, i], self.reduction[:, :, j])
        values = correlation[:, None] - reduction
        return (values * self.kernel.scale**2)[:, :, None] * np.eye(6)


def full_field(base, kernel, q, query, residual):
    # Identical q share R and the shared discrepancy. Given their average,
    # orthogonal within-q differences carry no R information.
    unique, inverse, count = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    average = np.zeros((len(unique), 6))
    np.add.at(average, inverse, residual)
    average /= count[:, None] * kernel.scale
    noise = (base.shared_error + base.row_error / count[:, None]) / kernel.scale**2
    prior = kernel.spatial(unique, unique)
    cross = kernel.spatial(unique, query)
    mean = np.empty((len(query), 6))
    root = np.empty((6, len(unique), len(query)))
    for axis in range(6):
        gram = prior.copy()
        gram.flat[::len(gram) + 1] += noise[:, axis]
        factor = cholesky(gram, lower=True)
        root[axis] = solve_triangular(factor, cross, lower=True)
        white = solve_triangular(factor, average[:, axis], lower=True)
        mean[:, axis] = white @ root[axis]
    return AxisField(kernel, query, mean, root)


@dataclass
class ConditionedEpisode:
    indices: np.ndarray
    system: np.ndarray
    field: ConditionalField

    def predict(self, task):
        field = self.field
        if task == "B":
            eta = field.kernel.eta
            field = type(field)(field.kernel, field.coordinates, eta * field.normalized_mean,
                                eta * field.reduction)
        elif task != "A":
            raise ValueError("Unknown R task")
        return Prediction(task, self.indices, self.system[:, :6], self.system[:, 6:], field)


def condition(base, grid, view, episode, support, system_s, system_q):
    if (len(support) not in BUDGETS or support.shape != (len(support), 3)
            or support.dtype.kind not in "iu" or np.any(support < 0)
            or np.any(support[:, 2] != 0) or np.intersect1d(support[:, 0], episode.configs).size
            or len(np.unique(support, axis=0)) != len(support)):
        raise ValueError("Invalid support keys for conditioning")
    q, load, repeat = support.T
    limits = grid.robot_view(view).get("joint_limits_rad", {})
    span, kernel = base.joint_scale, base.hidden_kernel
    if limits.get("mask"):
        span, kernel = np.ptp(limits["value"], axis=1), base.visible_kernel
    from src.models.ger_v0.public import Robot
    from src.models.ger_probability.geometry import canonical_law, is_canonical
    if is_canonical(base):
        kernel, span = canonical_law(base, Robot.from_public(grid.robot_view(view)), grid.q[q])
    elif getattr(base, "geometry", None) is not None:
        from src.models.ger_probability.geometry import specialize
        rows = np.union1d(q, episode.configs)
        kernel, span = specialize(base, limits["value"] if limits.get("mask") else None,
                                  grid.q[rows], grid.nominal[rows, 0, :3, 3])
    coordinates = grid.q[q] / span
    query = grid.q[episode.configs] / span
    nominal = grid.nominal[q, load]
    centers = system_s[:, :6] + system_s[:, 6:]
    if view == "no_orientation":
        xyz = grid.actual[q, load, repeat, :3, 3]
        observations = [Observation(p, None).local_model(t, m)
                        for p, t, m in zip(xyz, nominal, centers, strict=True)]
        posterior = ConditionedSupport(kernel, coordinates, observations,
                                       base.shared_error, base.row_error)
        field = posterior.predict(query, "A")
    else:
        actual = grid.actual[q, load, repeat]
        residual = chart_log(actual @ np.linalg.inv(nominal)) - centers
        field = full_field(base, kernel, coordinates, query, residual)
    return ConditionedEpisode(episode.indices, system_q, field)
