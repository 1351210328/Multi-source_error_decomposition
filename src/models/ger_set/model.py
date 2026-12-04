"""Support-conditioned G/E decoders and a plug-in shared-repeat Matérn process."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from docs.geu_v5.geu_v5.physics import chart_log
from src.models.ger_v0.model import EpisodePrediction, features
from src.models.ger_v0.probability import ConditionedSupport
from src.models.ger_v0.public import BUDGETS, Request


class DeepSets(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.hidden = hidden
        self.encode = nn.Sequential(nn.Linear(width, hidden), nn.SiLU(),
                                    nn.Linear(hidden, hidden), nn.SiLU())
        self.phi = nn.Sequential(nn.Linear(hidden + 8, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden))
        self.rho = nn.Sequential(nn.Linear(hidden + 9, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden))
        self.psi = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 12))

    def contexts(self, encoded, observed, budgets):
        # All nested tasks share the row encoder. Concatenating observations
        # supplies a direct path for their masked means and visible fractions.
        values = torch.cat((self.phi(torch.cat((encoded, observed), -1)), observed), -1)
        count = torch.as_tensor(budgets, device=values.device, dtype=torch.long)
        sums = values.cumsum(0, dtype=torch.float64)[count - 1].to(values.dtype)
        n = count[:, None].to(values.dtype)
        return self.rho(torch.cat((sums / n, n.log() / np.log(512.)), -1))

    def decode(self, encoded, contexts):
        rows = encoded[None].expand(len(contexts), -1, -1)
        codes = contexts[:, None].expand(-1, len(encoded), -1)
        return self.psi(torch.cat((rows, codes), -1))


def observed_rows(grid, support, view, scale):
    q, load, sweep = support.T
    if np.any(sweep != 0):
        raise ValueError("Expected first-repeat support")
    nominal = grid.nominal[q, load]
    obs = np.zeros((len(q), 8))
    obs[:, 6] = 1.
    if view == "no_orientation":
        position = grid.actual[q, load, sweep, :3, 3]
        obs[:, :3] = 1000 * (position - nominal[:, :3, 3])
    else:
        obs[:, :6] = chart_log(grid.actual[q, load, sweep] @ np.linalg.inv(nominal))
        obs[:, 7] = 1.
    obs[:, :6] /= scale
    return obs


def public_observations(request, scale):
    obs = np.zeros((len(request.support), 8))
    for i, (row, measurement) in enumerate(zip(request.support, request.observations, strict=True)):
        obs[i, 6:] = [measurement.position is not None, measurement.orientation is not None]
        if measurement.orientation is None:
            obs[i, :3] = 1000 * (measurement.position - row.tcp[:3, 3])
        else:
            value, _ = measurement.local_model(row.tcp, np.zeros(6))
            obs[i, 6-len(value):6] = value
    obs[:, :6] /= scale
    return obs


@dataclass
class SetModel:
    base: object
    network: DeepSets
    ge_scale: np.ndarray
    y_scale: np.ndarray

    def save(self, path):
        with path.open("xb") as stream:
            torch.save(dict(schema=1, state=self.network.state_dict(), hidden=self.network.hidden,
                            ge_scale=self.ge_scale.tolist(), y_scale=self.y_scale.tolist()), stream)

    @classmethod
    def load(cls, path, base):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["schema"] != 1:
            raise ValueError("Unknown SetModel checkpoint")
        network = DeepSets(len(base.feature_scale.center), data["hidden"])
        network.load_state_dict(data["state"])
        return cls(base, network.eval(), np.array(data["ge_scale"]), np.array(data["y_scale"]))

    def encode(self, raw):
        scaled = self.base.feature_scale.transform(raw)
        return self.network.encode(torch.as_tensor(scaled, dtype=torch.float32))

    @torch.inference_mode()
    def centers(self, support, query, observed):
        context = self.network.contexts(support, torch.as_tensor(observed, dtype=torch.float32),
                                        [len(support)])
        output = self.network.decode(torch.cat((support, query)), context)[0].numpy() * self.ge_scale
        return output[:len(support)], output[len(support):]

    @torch.inference_mode()
    def condition(self, request):
        parsed = request if isinstance(request, Request) else Request.parse(request)
        x = self.encode(features(parsed.support, parsed.robot))
        query = self.encode(features(parsed.query, parsed.robot))
        centers, system = self.centers(x, query, public_observations(parsed, self.y_scale))
        means = centers[:, :6] + centers[:, 6:]
        observations = [obs.local_model(row.tcp, mean) for obs, row, mean in
                        zip(parsed.observations, parsed.support, means, strict=True)]
        kernel, span = self.base.hidden_kernel, self.base.joint_scale
        if parsed.robot.limits is not None:
            kernel, span = self.base.visible_kernel, np.ptp(parsed.robot.limits, axis=1)
        q = np.stack([row.q for row in parsed.support]) / span
        posterior = ConditionedSupport(kernel, q, observations, self.base.shared_error, self.base.row_error)
        return EpisodePrediction(parsed, system, posterior, span)

    def predict(self, request):
        episode = self.condition(request)
        return episode.predict(episode.request.task)

    @torch.inference_mode()
    def prepare(self, grid, view):
        x = self.encode(grid.feature_rows(view))
        return Prepared(self, grid, view, x.reshape(*grid.nominal.shape[:2], -1))


@dataclass
class Prepared:
    model: SetModel
    grid: object
    view: str
    x: torch.Tensor

    @torch.inference_mode()
    def condition(self, episode, budget, support=None):
        from src.models.ger_v0.fast import condition

        rows = episode.support[:budget] if support is None else support
        if (budget not in BUDGETS or rows.shape != (budget, 3)
                or np.intersect1d(rows[:, 0], episode.configs).size):
            raise ValueError("Invalid support or overlapping query")
        obs = observed_rows(self.grid, rows, self.view, self.model.y_scale)
        xs = self.x[tuple(rows[:, :2].astype(np.int64).T)]
        xq = self.x[tuple(episode.query.astype(np.int64).T)]
        centers, system = self.model.centers(xs, xq, obs)
        return condition(self.model.base, self.grid, self.view, episode, rows, centers, system)
