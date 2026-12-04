"""Marginalize latent response uncertainty without materializing the query covariance."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from src.models.ger_v0.probability import ConditionalField, matern32


class ResponseField(ConditionalField):
    def __init__(self, kernel, coordinates, mean, reduction, correction):
        super().__init__(kernel, coordinates, mean, reduction)
        # [latent rank, query, axis]. The plug-in model uses zero latent rank.
        self.correction = correction

    def _normalized_covariance(self, indices):
        if self.reduction.ndim == 3:
            matrix = super()._normalized_covariance(indices)
        else:
            q = self.coordinates[indices]
            matrix = np.kron(self.kernel.spatial(q, q), np.eye(6))
            for axis, root in enumerate(self.reduction):
                sub = root[:, indices, 0]
                matrix[axis::6, axis::6] -= sub.T @ sub
        update = self.correction[:, indices].reshape(len(self.correction), 6 * len(indices))
        return matrix + update.T @ update

    def covariance_pairs(self, pairs):
        left, right = pairs.T
        if self.reduction.ndim == 3:
            blocks = super().covariance_pairs(pairs)
        else:
            distance = np.linalg.norm(self.coordinates[left] - self.coordinates[right], axis=1)
            diagonal = matern32(distance, self.kernel.length)[:, None] - np.einsum(
                "arp,arp->pa", self.reduction[:, :, left, 0], self.reduction[:, :, right, 0])
            blocks = (diagonal * self.kernel.scale**2)[:, None, :] * np.eye(6)
        extra = np.einsum("rpa,rpb->pab", self.correction[:, left], self.correction[:, right])
        return blocks + extra * np.outer(self.kernel.scale, self.kernel.scale)

    @property
    def marginal(self):
        index = np.arange(len(self.coordinates))
        return self.covariance_pairs(np.column_stack((index, index)))


def _full(kernel, q, values, shared, row, query):
    """Independent axis solves. Within-config load contrasts carry z but no R."""
    sites, ids, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    means = np.zeros((len(sites), *values.shape[1:]))
    np.add.at(means, ids, values)
    means /= counts[:, None, None]
    deviations = (values - means[ids]) / np.sqrt(row)[None, :, None]
    deviations = deviations.reshape(-1, values.shape[-1])
    information = deviations.T @ deviations
    spatial = kernel.spatial(sites, sites)
    cross = kernel.spatial(sites, query) if query is not None else None
    roots, products = [], []
    for axis, scale in enumerate(kernel.scale):
        v = spatial * scale**2
        v.flat[::len(v) + 1] += shared[axis] + row[axis] / counts
        factor = cholesky(v, lower=True)
        white = solve_triangular(factor, means[:, axis], lower=True)
        information += white.T @ white
        if query is not None:
            root = solve_triangular(factor, scale * cross, lower=True)
            roots.append(root)
            products.append(white.T @ root)
    if query is None:
        return information, None, None
    return information, np.stack(roots)[..., None], np.stack(products, axis=-1)


def _partial(kernel, q, observed, design, shared, row, query):
    """Retain up to six field directions per site and all orthogonal z contrasts."""
    sites, ids = np.unique(q, axis=0, return_inverse=True)
    groups = [[] for _ in sites]
    for site, (d, h), response in zip(ids, observed, design, strict=True):
        noise = h * np.sqrt(row)
        factor = cholesky(noise @ noise.T, lower=True)
        values = np.column_stack((h * kernel.scale, d, h @ response))
        groups[site].append(solve_triangular(factor, values, lower=True))
    configs, roots, data = [], [], []
    info = np.zeros((design.shape[-1]+1, design.shape[-1]+1))
    for site, group in enumerate(groups):
        values = np.vstack(group)
        u, singular, vt = np.linalg.svd(values[:, :6], full_matrices=False)
        rank = np.count_nonzero(singular > singular[0]*1e-12)
        projected = u[:, :rank].T @ values[:, 6:]
        residual = values[:, 6:] - u[:, :rank] @ projected
        info += residual.T @ residual
        roots.append(singular[:rank, None] * vt[:rank])
        data.append(projected)
        configs.extend([site]*rank)
    configs = np.asarray(configs)
    root = np.vstack(roots)
    prior = kernel.spatial(sites, sites)[np.ix_(configs, configs)] * (root @ root.T)
    nuisance = root * (np.sqrt(shared) / kernel.scale)
    prior += (configs[:, None] == configs) * (nuisance @ nuisance.T)
    prior.flat[::len(prior) + 1] += 1.
    factor = cholesky(prior, lower=True)
    white = solve_triangular(factor, np.vstack(data), lower=True)
    info += white.T @ white
    if query is None:
        return info, None, None
    cross = kernel.spatial(sites, query)[configs, :, None] * root[:, None, :]
    reduction = solve_triangular(factor, cross.reshape(len(root), -1), lower=True)
    return info, reduction.reshape(cross.shape), (white.T @ reduction).reshape(len(info), -1, 6)


class Posterior:
    """z = prior_mean + prior_chol @ u. The standard-normal u is inferred once."""
    def __init__(self, kernel, q, observed, design, prior_mean, prior_chol, shared, row, query):
        self.kernel = kernel
        self.query = query
        projected = design @ prior_chol
        if all(len(d) == 6 for d, _ in observed):
            data = np.stack([d for d, _ in observed])
            values = np.concatenate((data[..., None], projected), axis=2)
            info, self.root, products = _full(kernel, q, values, shared, row, query)
        else:
            info, self.root, products = _partial(kernel, q, observed, projected, shared, row, query)
        precision = info[1:, 1:] + np.eye(len(prior_mean))
        inverse_root = solve_triangular(cholesky(precision, lower=True), np.eye(len(precision)), lower=True)
        u = inverse_root.T @ (inverse_root @ info[1:, 0])
        self.mean = prior_mean + prior_chol @ u
        self.z_root = prior_chol @ inverse_root.T
        if query is not None:
            # K_QS V_R^-1 (d-D z_MAP), then integrate the conditional linear response.
            self.r_mean = products[0] - np.einsum("i,iqa->qa", u, products[1:])
            self.update = (inverse_root @ products[1:].reshape(len(u), -1)).reshape(products[1:].shape)

    def field(self, task, joint):
        if task not in ("A", "B"):
            raise ValueError("Unknown repeat")
        scale = 1. if task == "A" else self.kernel.eta
        correction = self.update if joint else self.update[:0]
        return ResponseField(self.kernel, self.query, scale*self.r_mean,
                             scale*self.root, scale*correction)
