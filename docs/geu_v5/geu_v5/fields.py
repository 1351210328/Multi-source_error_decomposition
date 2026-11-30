"""Load-invariant configuration fields and fixed-reference overlap diagnostics."""
from __future__ import annotations

import itertools
import numpy as np


def coordinates(q, lower, upper, axis_modes):
    q = np.asarray(q, dtype=float)
    if q.shape[-1] != 6 or len(axis_modes) != 6:
        raise ValueError("Six ordered joint coordinates required")
    result = np.empty_like(q)
    for i, mode in enumerate(axis_modes):
        if mode == "periodic":
            result[..., i] = ((q[..., i] + np.pi) % (2 * np.pi) - np.pi) / np.pi
        elif mode in ("finite", "multi_turn"):
            if not np.isfinite([lower[i], upper[i]]).all() or not lower[i] < upper[i]:
                raise ValueError("Finite and multi-turn axes require a verified finite window")
            result[..., i] = 2 * (q[..., i] - lower[i]) / (upper[i] - lower[i]) - 1
        else:
            raise ValueError(f"Unverified axis mode: {mode}")
    return result


def basis(u, axis_modes, centers, widths, *, single=(1, 2), pair=(1,), constant=False):
    """A shared low-frequency family with all four products at each (h, l)."""
    u = np.asarray(u, dtype=float)
    phases = np.pi * u
    blocks = [np.ones(u.shape[:-1])] if constant else []
    for i in range(6):
        for h in single:
            blocks.extend((np.cos(h * phases[..., i]), np.sin(h * phases[..., i])))
    for i, j in itertools.combinations(range(6), 2):
        for h, l in itertools.product(pair, repeat=2):
            a, b = h * phases[..., i], l * phases[..., j]
            blocks.extend((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b),
                           np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)))
    widths = np.asarray(widths, dtype=float)
    if np.any(widths <= 0):
        raise ValueError("RBF widths must be positive")
    diff = u[..., None, :] - np.asarray(centers, dtype=float)
    for i, mode in enumerate(axis_modes):
        if mode == "periodic":
            diff[..., i] = 2 * np.sin(np.pi * diff[..., i] / 2) / np.pi
    radial = np.exp(-0.5 * np.sum((diff / widths) ** 2, axis=-1))
    return np.concatenate((np.stack(blocks, axis=-1), radial), axis=-1)


def normalize_coefficients(design, coefs, target_rms, *, min_rms=1e-12):
    rms = np.sqrt(np.mean((design @ coefs) ** 2, axis=0))
    target = np.asarray(target_rms, dtype=float)
    if np.any(rms < min_rms) or np.any(target <= 0):
        raise ValueError("Degenerate reference field or invalid target RMS")
    return coefs * (target / rms)


def weighted_load_average(jacobian, load_weights):
    """Adjoint of lifting a q-only field to all load rows, for separable weights."""
    jacobian = np.asarray(jacobian, dtype=float)
    weights = np.asarray(load_weights, dtype=float)
    if np.any(weights <= 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Load weights must be positive and sum to one")
    return np.einsum("qldk,l->qdk", jacobian, weights)


def subspace(matrix, relative_threshold=1e-7):
    left, values, right = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.sum(values > relative_threshold * values[0])) if len(values) else 0
    cond = float(values[0] / values[rank - 1]) if rank else None
    return left[:, :rank], values[:rank], right[:rank], cond


def overlap(ref_jacobian, ref_design, raw_coef, query_jacobian, query_design):
    """Compare pointwise fit and coefficient-space null projection of one draw.

    Input is whitened, with equally weighted reference configurations. Fields
    returned here are diagnostics. Centering uses reference means only.
    """
    j_mean = ref_jacobian.mean(axis=0)
    b_mean = ref_design.mean(axis=0)
    j_ref = ref_jacobian - j_mean[None]
    j_query = query_jacobian - j_mean[None]
    b_ref = ref_design - b_mean[None]
    b_query = query_design - b_mean[None]
    ref_field = b_ref @ raw_coef
    query_field = b_query @ raw_coef
    j_dim = j_ref.shape[-1]
    left, singular, right, _ = subspace(j_ref.reshape(-1, j_dim))
    component = left.T @ ref_field.ravel()
    fitted = right.T @ (component / singular)
    raw_norm = np.linalg.norm(ref_field)
    point_ref = ref_field - j_ref @ fitted
    point_query = query_field - j_query @ fitted

    # Coefficient null projection preserves the stated Fourier/RBF span.
    constraint = np.einsum("qdk,qj->kjd", j_ref, b_ref).reshape(j_dim, -1)
    _, _, directions, _ = subspace(constraint)
    coef = raw_coef.ravel()
    coef_null = (coef - directions.T @ (directions @ coef)).reshape(raw_coef.shape)
    return {
        "centered_reference": ref_field,
        "centered_query": query_field,
        "point_reference": point_ref,
        "point_query": point_query,
        "coefficient_reference": b_ref @ coef_null,
        "coefficient_query": b_query @ coef_null,
        "centered_energy_in_ge_fraction": float(np.linalg.norm(component)**2 / raw_norm**2),
        "constraint_rank": len(directions),
    }

