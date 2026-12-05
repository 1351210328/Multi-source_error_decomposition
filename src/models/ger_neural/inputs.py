"""Typed public requests and an equivalent vectorized grid adapter."""
from dataclasses import dataclass

import numpy as np

from src.models.ger_set.model import observed_rows, public_observations
from src.models.ger_probability import local_innovations
from src.models.ger_v0.model import features
from src.models.ger_v0.public import Observation, Request, Robot


@dataclass
class Inputs:
    robot: Robot
    raw: np.ndarray
    obs: np.ndarray
    q: np.ndarray
    nominal: np.ndarray
    observations: tuple

    @property
    def mass(self):
        return self.raw[:, 267]

    @property
    def com(self):
        return self.raw[:, 269:272]

    @classmethod
    def public(cls, request, y_scale):
        if not isinstance(request, Request):
            request = Request.parse(request)
        rows = request.support + request.query
        nominal = np.stack([row.tcp for row in request.support])
        obs = np.zeros((len(nominal), 8))
        if all(m.position is not None and m.orientation is not None for m in request.observations):
            obs[:, :6] = local_innovations(request, np.zeros((len(nominal), 12)))[0] / y_scale
            obs[:, 6:] = 1.
        elif all(m.orientation is None for m in request.observations):
            positions = np.stack([m.position for m in request.observations])
            obs[:, :3] = 1000 * (positions - nominal[:, :3, 3]) / y_scale[:3]
            obs[:, 6] = 1.
        else:
            obs = public_observations(request, y_scale)
        return cls(request.robot, features(rows, request.robot), obs,
                   np.stack([row.q for row in rows]), nominal, request.observations)

    @classmethod
    def fold(cls, episode, support, view, y_scale):
        if np.isin(support[:, 0], episode.configs).any() or np.any(support < 0):
            raise ValueError("Overlapping or invalid support")
        grid = episode.grid
        raw = grid.feature_rows(view).reshape(*grid.nominal.shape[:2], -1)
        rows = np.vstack((support[:, :2], episode.query))
        obs = observed_rows(grid, support, view, y_scale)
        nominal = grid.nominal[tuple(support[:, :2].T)]
        observations = ()
        if view == "no_orientation":
            positions = grid.actual[(*support.T, slice(None, 3), 3)]
            observations = tuple(Observation(pos, None) for pos in positions)
        return cls(Robot.from_public(grid.robot_view(view)), raw[tuple(rows.T)], obs,
                   grid.q[rows[:, 0]], nominal, observations)

    def innovations(self, center, scale):
        n = len(center)
        if not self.observations:
            d = self.obs[:n, :6] * scale - center
            return list(zip(d, [np.eye(6)]*n, strict=True))
        return [obs.local_model(tcp, mean) for obs, tcp, mean in
                zip(self.observations[:n], self.nominal[:n], center, strict=True)]
