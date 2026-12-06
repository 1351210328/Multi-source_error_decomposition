"""Independent supervised G/E regressions and the V0 public inference entry point."""
from dataclasses import dataclass

import json

import numpy as np
from scipy.linalg import solve

from .probability import ConditionedSupport, ConditionalField, Kernel
from .public import Request, row_features


@dataclass(frozen=True)
class FeatureScale:
    center: np.ndarray
    scale: np.ndarray

    def transform(self, values):
        return np.where(np.isnan(values), 0., (values - self.center) / self.scale)


class FeatureMoments:
    def __init__(self):
        self.totals = None

    def add(self, values):
        x = np.nan_to_num(values, nan=0.)
        current = np.stack((np.isfinite(values).sum(axis=0), x.sum(axis=0), (x*x).sum(axis=0)))
        self.totals = current if self.totals is None else self.totals + current

    def freeze(self):
        count, total, squared = self.totals
        divisor = np.maximum(count, 1)
        mean = total / divisor
        variance = np.maximum(squared / divisor - mean**2, 0.)
        scale = np.where(variance > 1e-12 * np.maximum(1., mean**2), np.sqrt(variance), 1.)
        return FeatureScale(mean, scale)


def features(rows, robot):
    missing = np.full((4, 4), np.nan)
    return row_features(
        robot, np.stack([row.q for row in rows]), np.stack([row.tcp for row in rows]),
        np.stack([missing if row.flange is None else row.flange for row in rows]),
        np.asarray([np.nan if row.mass is None else row.mass.item() for row in rows]),
        np.stack([np.full(3, np.nan) if row.com is None else row.com for row in rows]),
    )


def design(feature_scale, values):
    return np.column_stack((np.ones(len(values)), feature_scale.transform(values)))


@dataclass
class RidgeMoments:
    gram: np.ndarray
    cross: np.ndarray

    @classmethod
    def empty(cls, width):
        return cls(np.zeros((width, width)), np.zeros((width, 12)))

    def add(self, x, labels):
        self.gram += x.T @ x
        self.cross += x.T @ labels

    def coefficients(self, alpha, output_scale):
        penalty = self.gram[0, 0] * alpha * np.ones(len(self.gram))
        penalty[0] = 0.
        return solve(self.gram + np.diag(penalty), self.cross / output_scale,
                     assume_a="pos") * output_scale


@dataclass(frozen=True)
class Prediction:
    task: str
    indices: np.ndarray
    g_hat: np.ndarray
    e_hat: np.ndarray
    field: ConditionalField

    @property
    def y_hat(self):
        return self.g_hat + self.e_hat + self.field.mean[self.indices]

    def covariance_block(self, config_indices):
        covariance = self.field.covariance(config_indices)
        return {"config_indices": list(map(int, config_indices)), "covariance": covariance.tolist()}

    def response(self):
        mean = self.field.mean.tolist()
        covariance = self.field.covariance().tolist()
        return {
            "r_task": self.task,
            "g_hat": self.g_hat.tolist(),
            "e_hat": self.e_hat.tolist(),
            "r_mean": mean,
            "r_cov_marginal": self.field.marginal.tolist(),
            "r_cov_joint": covariance,
            "y_hat": self.y_hat.tolist(),
            "r_distribution": {"representation": "parametric", "family": "gaussian",
                               "parameters": {"mean": mean, "covariance": covariance}},
        }


@dataclass(frozen=True)
class Model:
    feature_scale: FeatureScale
    coefficients: np.ndarray  # independent targets, columns G[6], E[6]
    joint_scale: np.ndarray
    visible_kernel: Kernel
    hidden_kernel: Kernel
    shared_error: np.ndarray
    row_error: np.ndarray
    geometry: dict | None = None

    def system(self, x):
        return design(self.feature_scale, x) @ self.coefficients

    def condition(self, request):
        """Fit the support posterior once; a second target can reuse it."""
        parsed = Request.parse(request)
        from src.models.ger_probability.crossfit import kernel_for
        kernel, span = kernel_for(self, parsed)
        centers = self.system(features(parsed.support, parsed.robot))
        means = centers[:, :6] + centers[:, 6:]
        observations = [obs.local_model(row.tcp, center)
                        for obs, row, center in zip(parsed.observations, parsed.support, means, strict=True)]
        support_q = np.stack([row.q for row in parsed.support]) / span
        support = ConditionedSupport(kernel, support_q, observations, self.shared_error, self.row_error)
        system = self.system(features(parsed.query, parsed.robot))
        return EpisodePrediction(parsed, system, support, span)

    def predict(self, request):
        episode = self.condition(request)
        return episode.predict(episode.request.task)

    def save(self, path):
        with path.open("xb") as stream:
            np.savez_compressed(
                stream, schema=2, geometry=json.dumps(self.geometry, sort_keys=True), center=self.feature_scale.center, scale=self.feature_scale.scale,
                coefficients=self.coefficients, joint_scale=self.joint_scale,
                shared_error=self.shared_error, row_error=self.row_error,
                visible=np.r_[self.visible_kernel.length, self.visible_kernel.eta, self.visible_kernel.scale],
                hidden=np.r_[self.hidden_kernel.length, self.hidden_kernel.eta, self.hidden_kernel.scale],
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if data["schema"].item() not in (1, 2):
                raise ValueError("Unknown V0 artifact format")
            visible, hidden = data["visible"], data["hidden"]
            return cls(FeatureScale(data["center"], data["scale"]), data["coefficients"],
                       data["joint_scale"], cls._kernel(visible),
                       cls._kernel(hidden), data["shared_error"], data["row_error"],
                       json.loads(data["geometry"].item()) if "geometry" in data else None)

    @staticmethod
    def _kernel(row):
        return Kernel(float(row[0]) if len(row)==8 else row[:-7], float(row[-7]), row[-6:])


@dataclass(frozen=True)
class EpisodePrediction:
    request: Request
    system: np.ndarray
    support: ConditionedSupport
    span: np.ndarray

    def predict(self, task):
        field = self.support.predict(self.request.query_q / self.span, task)
        return Prediction(task, self.request.indices, self.system[:, :6], self.system[:, 6:], field)
