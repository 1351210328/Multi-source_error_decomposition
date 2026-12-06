"""Train-only cross moment estimator. No installation labels enter prediction."""
from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.optimize import nnls
from scipy.spatial.distance import pdist

from src.models.ger_v0.public import BUDGETS, numeric
from .crossfit import command_groups, kernel_for, neighbors


@dataclass(frozen=True)
class Stats:
    mode: str
    scheme: str
    budget: int
    visible_limits: bool
    bias: np.ndarray  # six physical units
    feedback: np.ndarray  # [translation/rotation, self/neighbor]
    variance: np.ndarray  # [translation/rotation, installation/spatial/configuration/row]
    audit: dict = field(default_factory=dict)

    normalized: bool = False

    def __post_init__(self):
        if self.mode not in ("X6a", "X6b") or self.scheme not in ("B", "C"):
            raise ValueError("Invalid center-error specification")
        for name, shape in (("bias", (6,)), ("feedback", (2, 2)), ("variance", (2, 4))):
            value = numeric(getattr(self, name), shape).copy()
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if np.any(self.variance < 0) or np.any(self.variance[:, -1] <= 0):
            raise ValueError("Invalid variance components")
        if ((self.scheme == "B" and self.feedback.any())
                or (self.mode == "X6b" and self.feedback[:, 0].any())):
            raise ValueError("Forbidden self or cross feedback")

    def to_dict(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(self).items()}

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def _pair_keys(unique, left, right):
    # Command indices already in lexicographic q order. Hash each command once,
    # then apply a vectorized SplitMix64 finalizer to each canonical pair.
    q = np.where(unique == 0, 0., unique).astype("<f8")
    hashes = np.array([int.from_bytes(sha256(b"731:" + row.tobytes()).digest()[:8], "little")
                       for row in q], dtype=np.uint64)
    x = hashes[left] ^ (hashes[right] * np.uint64(0x9E3779B97F4A7C15))
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def _pair_groups(unique, span, inverse, counts, edges):
    # Each yield is one equally weighted class of pairs. Cross-configuration
    # classes use means over loads before forming products.
    rows = np.arange(len(inverse))
    yield 0, rows, rows
    order = np.argsort(inverse, kind="stable")
    for offset in range(1, int(counts.max())):
        pairs = np.flatnonzero(inverse[order[:-offset]] == inverse[order[offset:]])
        if offset == 1:
            same_i, same_j = [], []
        same_i.append(order[pairs])
        same_j.append(order[pairs + offset])
    if counts.max() > 1:
        yield 1, np.concatenate(same_i), np.concatenate(same_j)
    if len(unique) < 2:
        return
    distances = pdist(unique / span)
    if edges is None:
        edges = np.quantile(distances, [1/3, 2/3])
    bins = np.searchsorted(edges, distances, side="right")
    left, right = np.triu_indices(len(unique), 1)
    ranks = _pair_keys(unique, left, right)
    for k in range(3):
        ids = np.flatnonzero(bins == k)
        if len(ids) > 64:
            ids = ids[np.argpartition(ranks[ids], 63)[:64]]
        if len(ids):
            yield k + 2, left[ids], right[ids]


class _Moments:
    def __init__(self):
        self.weight = 0.
        self.count = np.zeros(5, dtype=int)
        self.regression = np.zeros((2, 6, 6))
        self.gram = np.zeros((4, 4))
        self.cross = np.zeros((2, 4, 6, 6))

    def merge(self, other, factor=1.):
        self.weight += factor * other.weight
        self.count += other.count
        self.regression += factor * other.regression
        self.gram += factor * other.gram
        self.cross += factor * other.cross

    def add(self, design, inverse, counts, spatial, groups, weight):
        # Last column holds delta. A quadratic form in the augmented design
        # recovers every residual product after ridge fitting without replay.
        self.weight += weight
        row_weights = weight / (len(counts) * counts[inverse] * 3)
        self.regression += np.einsum("igae,igaf,i->gef", design, design, row_weights)
        means = np.zeros((len(counts), *design.shape[1:]))
        np.add.at(means, inverse, design)
        means /= counts[:, None, None, None]
        for k, left, right in groups:
            self.count[k] += len(left)
            source = design if k < 2 else means
            corr = np.ones(len(left)) if k < 2 else spatial[left, right]
            z = np.stack([np.ones(len(left)), corr, np.full(len(left), k < 2),
                          np.full(len(left), k == 0)], axis=1)
            w = weight / (len(groups) * len(left))
            self.gram += w * (z.T @ z)
            product = np.einsum("igae,igaf->igef", source[left], source[right])
            self.cross += (w/3 * z.T @ product.reshape(len(left), -1)).reshape(4, 2, 6, 6).swapaxes(0, 1)

    def solve(self, penalty):
        regression = self.regression / self.weight
        gram = self.gram / self.weight
        columns = [0, 1, 2, 3]
        # Remove only non-identifiable variance components. Give priority
        # to row noise over a redundant same-configuration effect.
        for index in (2, 1, 0):
            if np.linalg.matrix_rank(gram[np.ix_(columns, columns)]) == len(columns):
                break
            reduced = [i for i in columns if i != index]
            if np.linalg.matrix_rank(gram[np.ix_(reduced, reduced)]) == np.linalg.matrix_rank(gram[np.ix_(columns, columns)]):
                columns = reduced
        vgram = gram[np.ix_(columns, columns)] + penalty * np.eye(len(columns))
        root = cholesky(vgram, lower=True)
        values = np.zeros((2, 4))
        coefficients = np.zeros((2, 5))
        audit = dict(requests_weight=self.weight, pairs=self.count.tolist(),
                     variance_columns=columns, rank=[], condition=[], penalty=penalty)
        for group, matrix in enumerate(regression):
            design = matrix[:5, :5]
            rank = int(np.linalg.matrix_rank(design))
            audit["rank"].append(rank)
            audit["condition"].append(float(np.linalg.cond(design)) if rank == 5 else None)
            coeff = solve(design + np.diag([0., 0., 0., penalty, penalty]),
                          matrix[:5, 5], assume_a="pos")
            coefficients[group] = coeff
            residual = np.r_[-coeff, 1.]
            rhs = residual @ self.cross[group, columns] @ residual / self.weight
            values[group, columns] = nnls(root.T, solve_triangular(root, rhs, lower=True))[0]
        values[:, -1] = np.maximum(values[:, -1], 1e-6)
        return coefficients, values, audit


class Estimator:
    """One scope (model/configuration, seed, epoch, mode, visibility, composition)."""

    def __init__(self, mode="X6a", scheme="C", *, penalty=1e-3):
        if mode not in ("X6a", "X6b") or scheme not in ("B", "C") or not 0 < penalty < np.inf:
            raise ValueError("Invalid estimator specification")
        self.mode, self.scheme, self.penalty = mode, scheme, penalty
        self.cells = {}
        self.visible = None
        self.scale = None

    def _check(self, visible, scale):
        if self.visible is None:
            self.visible, self.scale = visible, scale
        if self.visible != visible:
            raise ValueError("Visible and hidden kernel branches require distinct estimators")
        if not np.array_equal(self.scale, scale):
            self.scale = None  # Require an explicit target base after combining folds.

    def merge(self, other):
        if (self.mode, self.scheme, self.penalty) != (other.mode, other.scheme, other.penalty):
            raise ValueError("Incompatible estimator scopes")
        if other.cells:
            self._check(other.visible, other.scale)
        for budget, cell in other.cells.items():
            self.cells.setdefault(budget, _Moments()).merge(cell)

    def add(self, base, request, support_ge, true_ge, true_r, weight=1., distance_edges=None):
        """Add an out-of-installation prediction, with truths from the opposite query fold."""
        n = len(request.support)
        if n not in BUDGETS or not 0 < weight < np.inf:
            raise ValueError("Invalid OOF prefix or weight")
        delta = numeric(true_ge, (n, 12)) - numeric(support_ge, (n, 12))
        r = numeric(true_r, (n, 6))
        if distance_edges is not None:
            distance_edges = numeric(distance_edges, (2,))
            if distance_edges[0] > distance_edges[1] or distance_edges[0] < 0:
                raise ValueError("Invalid Train distance cuts")
        kernel, span = kernel_for(base, request)
        unique, inverse, counts = command_groups(request)
        spatial = kernel.spatial(unique / span, unique / span)
        neighbor = neighbors(unique, spatial, self.mode)
        unique_r = np.empty((len(unique), 6))
        unique_r[inverse] = r
        if not np.array_equal(unique_r[inverse], r):
            raise ValueError("First-repeat R must be shared across loads")
        self._check(request.robot.limits is not None, kernel.scale)
        design = np.zeros((n, 2, 3, 6))
        design[..., :3] = np.eye(3)
        if self.scheme == "C":
            if self.mode == "X6a":
                design[..., 3] = (r / kernel.scale).reshape(n, 2, 3)
            design[..., 4] = ((neighbor @ unique_r)[inverse] / kernel.scale).reshape(n, 2, 3)
        design[..., 5] = ((delta[:, :6] + delta[:, 6:]) / kernel.scale).reshape(n, 2, 3)
        groups = list(_pair_groups(unique, span, inverse, counts, distance_edges))
        self.cells.setdefault(n, _Moments()).add(design, inverse, counts, spatial, groups, weight)

    def fit(self, base=None):
        if not self.cells:
            raise ValueError("No eligible Train predictions")
        scale = self.scale
        if base is not None:
            scale = (base.visible_kernel if self.visible else base.hidden_kernel).scale
        if scale is None:
            raise ValueError("Supply the target base to combine different fold scales")
        if not np.all(scale.reshape(2, 3) == scale[::3, None]):
            raise ValueError("Expected grouped translation/rotation scales")
        normalized = base is not None and getattr(base, "geometry", None) is not None
        if normalized:
            scale = np.ones(6)
        pooled = _Moments()
        for cell in self.cells.values():
            pooled.merge(cell, 1. / cell.weight)
        _, parent_variance, parent_audit = pooled.solve(self.penalty)
        result = {}
        for budget, cell in self.cells.items():
            coeff, variance, audit = cell.solve(self.penalty)
            audit["pooled"] = bool(np.any(cell.count == 0) or np.linalg.matrix_rank(cell.gram) < 4)
            if audit["pooled"]:
                variance = parent_variance
                audit["parent"] = parent_audit
            result[budget] = Stats(self.mode, self.scheme, budget, self.visible,
                                   coeff[:, :3].ravel() * scale, coeff[:, 3:],
                                   variance * scale[::3, None]**2, audit, normalized)
        return result
