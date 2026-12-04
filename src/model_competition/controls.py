"""Prepared V0, total-only ridge and an independent-field control."""
from dataclasses import dataclass

import numpy as np
from docs.geu_v5.geu_v5.physics import chart_log
from src.models.ger_v0.fast import condition, ConditionedEpisode
from src.models.ger_v0.model import design
from src.models.ger_v0.probability import ConditionalField, Kernel
from src.models.ger_v0.public import Observation


class Independent(Kernel):
    def spatial(self, a, b):
        return (a[:, None] == b).all(axis=2).astype(float)


class WhiteField(ConditionalField):
    def covariance_pairs(self, pairs):
        return (pairs[:, 0] == pairs[:, 1])[:, None, None] * np.diag(self.kernel.scale**2)


@dataclass
class Total:
    y_hat: np.ndarray

    def predict(self, task):
        return self


@dataclass
class Control:
    base: object
    name: str
    coefficients: np.ndarray
    scales: dict

    def prepare(self, grid, view):
        x = design(self.base.feature_scale, grid.feature_rows(view))
        centers = (x @ self.coefficients).reshape(*grid.nominal.shape[:2], -1)
        return Prepared(self, grid, view, centers)


@dataclass
class Prepared:
    control: Control
    grid: object
    view: str
    centers: np.ndarray

    def condition(self, episode, budget, support=None):
        keys = episode.support[:budget] if support is None else support
        query = self.centers[tuple(episode.query.T)]
        if self.control.name == "B0":
            return Total(query)
        q, load, repeat = keys.T
        values = self.centers[q, load]
        base = self.control.base
        if self.control.name == "A":
            return condition(base, self.grid, self.view, episode, keys, values, query)
        # B1 learns two multiplicative changes to the trained G/E coefficient
        # blocks by ridge regression on observable channels only.
        basis = values.reshape(-1, 2, 6).transpose(0, 2, 1)
        center = basis.sum(axis=2)
        nominal = self.grid.nominal[q, load]
        if self.view == "no_orientation":
            xyz = self.grid.actual[q, load, repeat, :3, 3]
            d, h = zip(*(Observation(p, None).local_model(t, c)
                         for p, t, c in zip(xyz, nominal, center, strict=True)), strict=True)
            h = np.array(h)
            noise = np.linalg.norm(h * self.control.scales["Y"], axis=2)
            x = h @ basis
        else:
            actual = self.grid.actual[q, load, repeat]
            d = chart_log(actual @ np.linalg.inv(nominal)) - center
            noise = self.control.scales["Y"]
            x = basis
        x = (x / noise[..., None]).reshape(-1, 2)
        delta = np.linalg.solve(x.T @ x + np.eye(2), x.T @ (np.asarray(d) / noise).ravel())
        adjusted = query * np.repeat(1 + delta, 6)
        coords = self.grid.q[episode.configs]
        kernel = Independent(1., 0., self.control.scales["R"])
        field = WhiteField(kernel, coords, np.zeros((len(coords), 6)), np.empty((0, len(coords), 6)))
        return ConditionedEpisode(episode.indices, adjusted, field)
