"""One innovation likelihood for both repeat tasks, in normalized R coordinates."""
from dataclasses import replace

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from docs.geu_v5.geu_v5.physics import chart_log
from src.models.ger_v0.fast import AxisField, ConditionedEpisode, full_field
from src.models.ger_v0.probability import ConditionalField, ConditionedSupport
from src.models.ger_v0.public import BUDGETS, numeric
from .crossfit import command_groups, kernel_for, neighbors


def local_innovations(request, support_ge):
    """The uncentered support innovations and linear maps for an isolated ledger."""
    means = support_ge[:, :6] + support_ge[:, 6:]
    if all(obs.position is not None and obs.orientation is not None for obs in request.observations):
        nominal = np.stack([row.tcp for row in request.support])
        actual = np.tile(np.eye(4), (len(means), 1, 1))
        actual[:, :3, 3] = np.stack([obs.position for obs in request.observations])
        actual[:, :3, :3] = np.stack([obs.orientation for obs in request.observations])
        # Rigid inverse, without forming a general matrix inverse.
        relative = actual
        relative[:, :3, :3] = actual[:, :3, :3] @ nominal[:, :3, :3].swapaxes(1, 2)
        relative[:, :3, 3] -= (relative[:, :3, :3] @ nominal[:, :3, 3:4])[..., 0]
        return chart_log(relative) - means, None  # All H_i = I.
    observations = [obs.local_model(row.tcp, mean) for obs, row, mean in
                    zip(request.observations, request.support, means, strict=True)]
    return tuple(zip(*observations, strict=True))


def _moments(stats, kernel, unique, support, query):
    spatial = kernel.spatial(support, support)
    cross = kernel.spatial(support, query)
    p = neighbors(unique, spatial, stats.mode)
    neighbor_prior = p @ spatial
    neighbor_cross = p @ cross
    neighbor_both = neighbor_prior @ p.T
    for (alpha, beta), v, scale in zip(stats.feedback, stats.variance, kernel.scale[::3], strict=True):
        # W before row noise and H. The shared latent field accounts for
        # the two cross terms in (I + A) K (I + A)^T.
        install, smooth, shared, row = v / scale**2
        gain = 1. + alpha
        gram = ((gain**2 + smooth) * spatial + install
                + gain * beta * (neighbor_prior + neighbor_prior.T) + beta**2 * neighbor_both)
        gram.flat[::len(gram) + 1] += shared
        yield gram, gain * cross + beta * neighbor_cross, row


def _full(kernel, query, moments, inverse, count, residual):
    average = np.zeros((len(count), 6))
    np.add.at(average, inverse, residual)
    average /= count[:, None] * kernel.scale
    mean = np.empty((len(query), 6))
    root = np.empty((6, len(count), len(query)))
    for group, (gram, cross, row) in enumerate(moments):
        axes = slice(3*group, 3*group + 3)
        gram.flat[::len(gram) + 1] += row / count
        factor = cholesky(gram, lower=True)
        solved = solve_triangular(factor, np.column_stack((average[:, axes], cross)), lower=True)
        root[axes] = solved[:, 3:]
        mean[:, axes] = solved[:, 3:].T @ solved[:, :3]
    return AxisField(kernel, query, mean, root)


def _partial(kernel, query, moments, inverse, count, residual, operators):
    # Whiten independent row errors, then compress each configuration to
    # at most six informative directions, preserving its likelihood on R.
    moments = list(moments)
    row_sd = np.repeat(np.sqrt([row for _, _, row in moments]), 3)
    gram = np.zeros((len(count), 6, 6))
    rhs = np.zeros((len(count), 6))
    for index, innovation, h in zip(inverse, residual, operators, strict=True):
        projection = h * kernel.scale
        noise = projection * row_sd
        factor = cholesky(noise @ noise.T, lower=True)
        data = solve_triangular(factor, np.column_stack((projection, innovation)), lower=True)
        gram[index] += data[:, :6].T @ data[:, :6]
        rhs[index] += data[:, :6].T @ data[:, 6]
    values, vectors = np.linalg.eigh(gram)
    configs, columns = np.nonzero(values > values[:, -1:] * 1e-12)
    magnitude = np.sqrt(values[configs, columns])
    axes = vectors[configs, :, columns]
    projection = magnitude[:, None] * axes
    observed = np.einsum("ia,ia->i", axes, rhs[configs]) / magnitude
    matrix = np.eye(len(configs))
    cross = np.empty((len(configs), len(query), 6))
    for group, (prior, cov, _) in enumerate(moments):
        block = slice(3*group, 3*group + 3)
        loading = projection[:, block]
        matrix += prior[np.ix_(configs, configs)] * (loading @ loading.T)
        cross[:, :, block] = cov[configs, :, None] * loading[:, None, :]
    factor = cholesky(matrix, lower=True)
    root = solve_triangular(factor, cross.reshape(len(configs), -1), lower=True).reshape(cross.shape)
    data = solve_triangular(factor, observed, lower=True)
    return ConditionalField(kernel, query, np.einsum("r,rqa->qa", data, root), root)


def condition(base, request, support_ge, query_ge, stats, mode="X6a", scheme="C"):
    """Return a V0-compatible episode. Only statistical control A uses ridge discrepancy."""
    n = len(request.support)
    if mode not in ("X6a", "X6b") or scheme not in ("A", "B", "C") or n not in BUDGETS:
        raise ValueError("Invalid conditional specification")
    support_ge = numeric(support_ge, (n, 12))
    query_ge = numeric(query_ge, (len(request.query), 12))
    fitted, span = kernel_for(base, request)
    kernel = replace(fitted, eta=.3)
    unique, inverse, count = command_groups(request)
    if mode == "X6b" and len(unique) < 2:
        raise ValueError("Single-command X6b unavailable")
    support, query = unique / span, request.query_q / span
    innovations, operators = local_innovations(request, support_ge)
    if scheme == "A":
        if stats is not None:
            raise ValueError("Statistical control A uses only the historical ridge discrepancy")
        if operators is None:
            field = full_field(base, kernel, support[inverse], query, innovations)
        else:
            posterior = ConditionedSupport(kernel, support[inverse],
                                           zip(innovations, operators, strict=True),
                                           base.shared_error, base.row_error)
            field = posterior.predict(query, "A")
    else:
        if stats is None or (stats.mode, stats.scheme, stats.budget, stats.visible_limits) != (
                mode, scheme, n, request.robot.limits is not None):
            raise ValueError("Mismatched center-error statistics")
        if stats.normalized != (getattr(base, "geometry", None) is not None):
            raise ValueError("Incompatible innovation-statistics units")
        if stats.normalized:
            stats = replace(stats, normalized=False, bias=stats.bias*kernel.scale,
                            variance=stats.variance*kernel.scale[::3, None]**2)
        moments = _moments(stats, kernel, unique, support, query)
        if operators is None:
            field = _full(kernel, query, moments, inverse, count, innovations - stats.bias)
        else:
            residual = [d - h @ stats.bias for d, h in zip(innovations, operators, strict=True)]
            field = _partial(kernel, query, moments, inverse, count, residual, operators)
    marginal = field.marginal
    if (not np.isfinite(field.mean).all() or not np.isfinite(marginal).all()
            or not np.allclose(marginal, marginal.swapaxes(1, 2), rtol=1e-10, atol=1e-15)):
        raise FloatingPointError("Invalid Gaussian field")
    np.linalg.cholesky(marginal)
    return ConditionedEpisode(request.indices, query_ge, field)
