"""One separable joint-space Gaussian field per arrival sweep."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
from scipy.linalg import cholesky, eigh
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class Field:
    kernel: str
    length: tuple
    covariance: tuple

    repeat_shared_fraction: float = 0.0

    def __post_init__(self):
        rho = self.repeat_shared_fraction
        if type(rho) not in (int, float) or not 0 <= rho <= 1:
            raise ValueError("repeat_shared_fraction must be a finite number in [0, 1]")
        length = np.asarray(self.length, dtype=float)
        cov = np.asarray(self.covariance, dtype=float)
        if self.kernel not in {"matern32", "matern52", "rbf"}:
            raise ValueError("Unsupported R kernel")
        if length.shape != (6,) or not np.isfinite(length).all() or np.any(length <= 0):
            raise ValueError("Six positive, finite ARD length scales are required")
        if (cov.shape != (6, 6) or not np.isfinite(cov).all()
                or np.any(np.diag(cov) <= 0)):
            raise ValueError("Six-dimensional covariance with positive marginal scales required")
        sigma = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sigma, sigma)
        if not np.allclose(corr, corr.T, rtol=0, atol=1e-13):
            raise ValueError("Output covariance must be symmetric")
        factor(corr)  # Validate on a dimensionless scale.


def coordinates(q, bounds, modes):
    q = np.asarray(q, dtype=float)
    bounds = np.asarray(bounds, dtype=float)
    if (q.ndim != 2 or not len(q) or q.shape[1] != 6 or not np.isfinite(q).all()
            or bounds.shape != (6, 2) or len(modes) != 6):
        raise ValueError("R requires a nonempty matrix of six ordered joints")
    normalized = q.copy()
    for i, mode in enumerate(modes):
        if mode == "periodic":
            # Snap at sub-picoradian precision to canonically coalesce floating
            # point representations of equivalent angles.
            normalized[:, i] = np.round(np.remainder(q[:, i] / (2*np.pi), 1), 13) % 1
        elif mode in {"finite", "multi_turn"}:
            lo, hi = bounds[i]
            if not np.isfinite([lo, hi]).all() or lo >= hi or np.any((q[:, i] < lo) | (q[:, i] > hi)):
                raise ValueError(f"Invalid finite work window at joint {i+1}")
            normalized[:, i] = (q[:, i] - lo) / (hi - lo)
        else:
            raise ValueError(f"Unverified joint mode: {mode}")
    return normalized


def embedding(normalized, modes, lengths):
    embeddings = []
    for i, (mode, length) in enumerate(zip(modes, lengths, strict=True)):
        u = normalized[:, i]
        if mode == "periodic":
            phase = 2*np.pi*u
            embeddings.extend((np.cos(phase)/(2*np.pi*length), np.sin(phase)/(2*np.pi*length)))
        else:
            embeddings.append(u/length)
    return np.array(embeddings).T


def kernel_matrix(normalized, modes, spec):
    points = embedding(normalized,modes,spec.length)
    d = cdist(points,points)
    if spec.kernel == "rbf":
        return np.exp(-d*d/2)
    if spec.kernel == "matern32":
        a = np.sqrt(3.)*d
        return (1+a)*np.exp(-a)
    a = np.sqrt(5.)*d
    return (1+a+a*a/3)*np.exp(-a)


def factor(matrix):
    """PSD square root without introducing a nugget or an extra noise source."""
    try:
        return cholesky(matrix, lower=True, check_finite=True)
    except np.linalg.LinAlgError:
        values, vectors = eigh(matrix)
        tol = 32*np.finfo(float).eps*len(values)*max(1., float(values[-1]))
        if values[0] < -tol:
            raise ValueError("Covariance is not positive semidefinite") from None
        return vectors * np.sqrt(np.maximum(values, 0))


def seed(global_seed, representative, slot, sweep):
    if any(type(x) is not int or x < 0 for x in (global_seed, slot, sweep)):
        raise ValueError("Seed, installation slot and sweep must be nonnegative integers")
    if not isinstance(representative, str) or not representative:
        raise ValueError("Representative identity required")
    key = json.dumps(["geu-v5.2", "R", global_seed, representative, slot, sweep],
                     ensure_ascii=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "big")


def shared_seed(global_seed, representative, slot):
    key = json.dumps(["ger-repeat-shared-v1", global_seed, representative, slot],
                     ensure_ascii=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "big")


def sample(q, bounds, modes, spec, *, global_seed, representative, slot, sweeps=3):
    """Draw [configuration, sweep, component] from the full installation grid."""
    if type(sweeps) is not int or sweeps < 1:
        raise ValueError("At least one independent sweep required")
    normalized = coordinates(q, bounds, modes)
    grid, inverse = np.unique(normalized, axis=0, return_inverse=True)
    spatial = factor(kernel_matrix(grid, modes, spec))
    cov = np.asarray(spec.covariance, dtype=float)
    sigma = np.sqrt(np.diag(cov))
    output = sigma[:, None]*factor(cov / np.outer(sigma, sigma))
    def draw(stream_seed):
        rng = np.random.default_rng(stream_seed)
        return ((spatial @ rng.standard_normal((len(grid),6))) @ output.T)[inverse]

    # Existing integer sweep IDs keep exactly their historical RNG streams.
    draws = np.stack([draw(seed(global_seed, representative, slot, k))
                      for k in range(sweeps)], axis=1)
    rho = spec.repeat_shared_fraction
    if rho == 0:
        return draws
    shared = draw(shared_seed(global_seed, representative, slot))[:, None, :]
    if rho == 1:
        return np.repeat(shared, sweeps, axis=1)
    return np.sqrt(rho) * shared + np.sqrt(1 - rho) * draws
