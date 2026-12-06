"""Fit a repeat-shared separable GP and condition it on linear observations."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import ndtri


def matern32(distance, length):
    u = np.sqrt(3) * distance / length
    return (1 + u) * np.exp(-u)


@dataclass(frozen=True)
class Kernel:
    length: float | np.ndarray
    eta: float
    scale: np.ndarray  # six positive standard deviations in mm/rad

    spread: float = 0.

    def __post_init__(self):
        length = np.asarray(self.length, dtype=float)
        if (length.shape not in ((), (6,)) or not np.isfinite(length).all() or np.any(length <= 0)
                or not np.isfinite(self.spread) or self.spread < 0 or not 0 <= self.eta < 1 or
                self.scale.shape != (6,) or not np.isfinite(self.scale).all() or
                np.any(self.scale <= 0)):
            raise ValueError("Invalid learned GP parameters")

    def spatial(self, a, b):
        return self.correlation(cdist(a/self.length, b/self.length))

    def correlation(self, distance):
        if self.spread:
            return .5*(matern32(distance, np.exp(self.spread))+matern32(distance, np.exp(-self.spread)))
        return matern32(distance, 1.)

    def paired(self, a, b):
        return self.correlation(np.linalg.norm((a-b)/self.length, axis=-1))


def fit_kernel(fields, *, max_iterations=60, fixed_eta=None):
    """Profile likelihood in length and eta, estimating both output variances."""
    samples = []
    for q, r in fields:
        if r.shape != (len(q), 3, 6) or len(q) < 2 or not np.isfinite(r).all():
            raise ValueError("Expected unique training configurations with all three repeats")
        if len(np.unique(q, axis=0)) != len(q):
            raise ValueError("GP training grids must be unique")
        samples.append((cdist(q, q), r.reshape(len(q), 18)))
    if not samples:
        raise ValueError("No training fields")

    # Each field likelihood is divided by its configuration count, not by the
    # number of load rows. Repeat means and contrasts diagonalize C(eta).
    @lru_cache(maxsize=8)
    def spatial_statistics(length):
        # Eta and its finite differences reuse both spatial sufficient statistics.
        shared_energy = np.zeros(6)
        private_energy = np.zeros(6)
        volume = 0.
        for distances, field in samples:
            spatial = matern32(distances, length)
            spatial.flat[::len(field) + 1] += 1e-9
            factor = cholesky(spatial, lower=True)
            z = solve_triangular(factor, field, lower=True).reshape(-1, 3, 6)
            mean = z.mean(axis=1, keepdims=True)
            shared_energy += 3 * (mean[:, 0] ** 2).sum(axis=0) / len(field)
            private_energy += ((z - mean) ** 2).sum(axis=(0, 1)) / len(field)
            volume += 36 * np.log(factor.diagonal()).sum() / len(field)
        return shared_energy, private_energy, volume

    def profile(parameters):
        length, eta = np.exp(parameters[0]), parameters[1]
        common, private = 1 + 2 * eta, 1 - eta
        shared, residual, volume = spatial_statistics(length)
        totals = (shared / common + residual / private).reshape(2, 3).sum(axis=1)
        volume += len(samples) * 6 * (np.log(common) + 2 * np.log(private))
        variances = totals / (9 * len(samples))
        if np.any(variances <= 0):
            raise ValueError("Cannot fit GP to a zero-variance training output group")
        loss = .5 * (volume / len(samples) + 9 * np.log(variances).sum() + 18)
        return float(loss), variances

    if fixed_eta is not None and not 0 <= fixed_eta < 1:
        raise ValueError("Invalid fixed repeat correlation")
    initial = .15 if fixed_eta is None else fixed_eta
    # Equal bounds remove eta from the finite-difference search.
    limits = (0., .995) if fixed_eta is None else (fixed_eta, fixed_eta)
    result = minimize(lambda parameters: profile(parameters)[0], [np.log(.5), initial],
                      bounds=[(np.log(.005), np.log(50.)), limits],
                      method="L-BFGS-B", options={"maxiter": max_iterations})
    loss, variances = profile(result.x)
    kernel = Kernel(float(np.exp(result.x[0])), float(result.x[1]),
                    np.repeat(np.sqrt(variances), 3))
    return kernel, {"objective": loss, "installations": len(samples),
                    "converged": bool(result.success), "iterations": int(result.nit),
                    "message": str(result.message)}


class ConditionalField:
    """A joint Gaussian in normalized six-axis coordinates, exposed in physical units."""

    def __init__(self, kernel, coordinates, normalized_mean, reduction):
        self.kernel = kernel
        self.coordinates = coordinates
        self.normalized_mean = normalized_mean
        self.reduction = reduction  # [conditioning rank, query config, output axis]

    @property
    def mean(self):
        return self.normalized_mean * self.kernel.scale

    @property
    def marginal(self):
        blocks = np.eye(6) - np.einsum("rqa,rqb->qab", self.reduction, self.reduction)
        return blocks * np.outer(self.kernel.scale, self.kernel.scale)

    def _indices(self, indices):
        if indices is None:
            return np.arange(len(self.coordinates))
        result = np.asarray(indices)
        if (result.ndim != 1 or result.dtype.kind not in "iu" or len(result) == 0 or
                (result < 0).any() or (result >= len(self.coordinates)).any() or
                len(np.unique(result)) != len(result)):
            raise ValueError("Expected distinct valid query configuration indices")
        return result

    def _normalized_covariance(self, indices):
        q = self.coordinates[indices]
        reduction = self.reduction[:, indices].reshape(self.reduction.shape[0], 6 * len(q))
        covariance = np.kron(self.kernel.spatial(q, q), np.eye(6)) - reduction.T @ reduction
        return (covariance + covariance.T) / 2

    def covariance(self, indices=None):
        indices = self._indices(indices)
        scale = np.tile(self.kernel.scale, len(indices))
        return self._normalized_covariance(indices) * np.outer(scale, scale)

    def covariance_pairs(self, pairs):
        """Extract cross-point 6x6 blocks without constructing the full grid covariance."""
        left, right = pairs.T
        correlation = self.kernel.paired(self.coordinates[left], self.coordinates[right])
        normalized = (correlation[:, None, None] * np.eye(6) -
                      np.einsum("rpa,rpb->pab", self.reduction[:, left], self.reduction[:, right]))
        return normalized * np.outer(self.kernel.scale, self.kernel.scale)

    def logpdf(self, truth, indices=None, *, units_scale=None):
        indices = self._indices(indices)
        truth = np.asarray(truth)
        if truth.shape != (len(indices), 6):
            raise ValueError("Expected one six-axis truth per requested configuration")
        factor = cholesky(self._normalized_covariance(indices), lower=True)
        error = truth / self.kernel.scale - self.normalized_mean[indices]
        normalized = solve_triangular(factor, error.ravel(), lower=True)
        scale = self.kernel.scale if units_scale is None else self.kernel.scale / units_scale
        logdet = np.log(factor.diagonal()).sum() + len(indices) * np.log(scale).sum()
        return float(-.5 * (normalized @ normalized + 2 * logdet + len(normalized) * np.log(2*np.pi)))

    def sample(self, rng, count, indices=None):
        indices = self._indices(indices)
        factor = cholesky(self._normalized_covariance(indices), lower=True)
        values = rng.standard_normal((count, len(factor))) @ factor.T
        return self.mean[indices] + values.reshape(count, len(indices), 6) * self.kernel.scale

    def quantile(self, probability):
        return self.mean + ndtri(probability) * np.sqrt(np.diagonal(self.marginal, axis1=-2, axis2=-1))


class ConditionedSupport:
    """Compress all rows at a configuration into a rank-at-most-six likelihood."""

    def __init__(self, kernel, support_q, observations, shared_variance, row_variance):
        self.kernel = kernel
        self.support_q, inverse = np.unique(support_q, axis=0, return_inverse=True)
        count = len(self.support_q)
        gram = np.zeros((count, 6, 6))
        rhs = np.zeros((count, 6))
        for index, (innovation, h) in zip(inverse, observations, strict=True):
            projected = h * np.sqrt(row_variance)
            noise_factor = cholesky(projected @ projected.T, lower=True)
            whitened = solve_triangular(noise_factor, h * kernel.scale, lower=True)
            observed = solve_triangular(noise_factor, innovation, lower=True)
            gram[index] += whitened.T @ whitened
            rhs[index] += whitened.T @ observed
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        configs, ranks = np.nonzero(eigenvalues > eigenvalues[:, -1:] * 1e-12)
        scale = np.sqrt(eigenvalues[configs, ranks])
        vectors = eigenvectors[configs, :, ranks]
        root = vectors * scale[:, None]
        data = np.einsum("ra,ra->r", vectors, rhs[configs]) / scale
        # Covariance of the compressed observations T(r + discordance).
        spatial = kernel.spatial(self.support_q, self.support_q)
        matrix = spatial[np.ix_(configs, configs)] * (root @ root.T)
        shared = root * np.sqrt(shared_variance) / kernel.scale
        matrix += (configs[:, None] == configs) * (shared @ shared.T)
        matrix.flat[::len(matrix) + 1] += 1
        self.factor = cholesky(matrix, lower=True)
        self.solved = cho_solve((self.factor, True), data)
        self.configs, self.root = configs, root

    def predict(self, query_q, task):
        if task not in ("A", "B"):
            raise ValueError("Unknown R task")
        cross = self.kernel.spatial(self.support_q, query_q)[self.configs]
        if task == "B":
            cross *= self.kernel.eta
        cross = cross[:, :, None] * self.root[:, None, :]
        mean = np.einsum("r,rqa->qa", self.solved, cross)
        flat = cross.reshape(len(self.root), 6 * len(query_q))
        reduction = solve_triangular(self.factor, flat, lower=True).reshape(cross.shape)
        return ConditionalField(self.kernel, query_q, mean, reduction)
