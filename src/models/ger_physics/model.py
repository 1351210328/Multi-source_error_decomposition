"""C: deterministic response MAP with a residual plug-in GP."""
from dataclasses import dataclass

import numpy as np

from docs.geu_v5.geu_v5.physics import chart_log
from src.models.ger_v0.model import Prediction, features
from src.models.ger_v0.public import BUDGETS, Request, Robot, Observation
from src.models.ger_joint.posterior import Posterior
from .response import basis, grid_basis, GEOMETRY


def split(design, z, mixing):
    g = design[..., :GEOMETRY] @ z[:GEOMETRY]
    e = design[..., GEOMETRY:] @ z[GEOMETRY:]
    return np.column_stack((g, e)) @ mixing


@dataclass
class EpisodeResult:
    indices: np.ndarray
    system: np.ndarray
    posterior: Posterior
    joint: bool
    design: np.ndarray | None
    mixing: np.ndarray

    def predict(self, task):
        field = self.posterior.field(task, self.joint)
        return Prediction(task, self.indices, self.system[:, :6], self.system[:, 6:], field)


@dataclass
class PhysicsModel:
    baseline: object
    mean: np.ndarray
    chol: np.ndarray
    shared: np.ndarray
    row: np.ndarray
    mixing: np.ndarray
    joint_inference = False
    result_type = EpisodeResult

    def joint(self):
        from src.models.ger_joint.model import JointModel
        return JointModel(self.baseline, self.mean, self.chol, self.shared, self.row, self.mixing)

    def save(self, path):
        with path.open("xb") as stream:
            np.savez_compressed(stream, joint=self.joint_inference, mean=self.mean, chol=self.chol,
                                shared=self.shared, row=self.row, mixing=self.mixing)

    @classmethod
    def load(cls, path, baseline):
        with np.load(path, allow_pickle=False) as data:
            if data["joint"].item() != cls.joint_inference:
                raise ValueError("Wrong response model")
            return cls(baseline, *(data[k] for k in ("mean", "chol", "shared", "row", "mixing")))

    def prepare(self, grid, view):
        robot = Robot.from_public(grid.robot_view(view))
        design = grid_basis(grid, view)
        fallback = None if design is not None else self.baseline.system(grid.feature_rows(view))
        return Prepared(self, robot, design, fallback, view)

    def condition(self, request):
        parsed = Request.parse(request)
        rows = parsed.support + parsed.query
        q = np.stack([r.q for r in rows])
        mass = np.array([r.mass.item() if r.mass is not None else np.nan for r in rows])
        com = np.stack([r.com if r.com is not None else np.full(3, np.nan) for r in rows])
        design = basis(request["robot_nominal"], q, mass, com)
        fallback = None if design is not None else self.baseline.system(features(rows, parsed.robot))
        prepared = Prepared(self, parsed.robot, design, fallback, None)
        count = len(parsed.support)
        idx = np.arange(count)
        observed = [obs.local_model(row.tcp, center) for obs, row, center in
                    zip(parsed.observations, parsed.support, prepared.center(idx), strict=True)]
        post = prepared.infer(idx, q[:count], observed, parsed.query_q, (q, np.stack([r.tcp[:3,3] for r in rows])))
        return prepared.result(post, np.arange(count, len(rows)), parsed.indices)

    def predict(self, request):
        return self.condition(request).predict(request["r_task"])


@dataclass
class Prepared:
    model: PhysicsModel
    robot: Robot
    design: np.ndarray | None
    fallback: np.ndarray | None
    view: str | None

    def center(self, indices):
        if self.design is None:
            return self.fallback[indices, :6] + self.fallback[indices, 6:]
        return self.design[indices] @ self.model.mean

    def infer(self, indices, q, observed, query, public_geometry=None):
        base = self.model.baseline
        span, kernel = base.joint_scale, base.hidden_kernel
        if self.robot.limits is not None:
            span, kernel = np.ptp(self.robot.limits, axis=1), base.visible_kernel
        from src.models.ger_probability.geometry import canonical_law, is_canonical
        if is_canonical(base):
            kernel, span = canonical_law(base, self.robot, q)
        elif getattr(base, "geometry", None) is not None:
            from src.models.ger_probability.geometry import specialize
            if public_geometry is None:
                raise ValueError("Physics conditioning requires public query geometry")
            kernel, span = specialize(base, self.robot.limits, *public_geometry)
        if self.design is None:
            design, mean, chol = np.zeros((len(indices), 6, 1)), np.zeros(1), np.eye(1)
            shared, row = base.shared_error, base.row_error
        else:
            design, mean, chol = self.design[indices], self.model.mean, self.model.chol
            shared, row = self.model.shared, self.model.row
        return Posterior(kernel, q/span, observed, design, mean, chol, shared, row,
                         None if query is None else query/span)

    def result(self, posterior, query, indices):
        design = None if self.design is None else self.design[query]
        system = self.fallback[query] if design is None else split(design, posterior.mean, self.model.mixing)
        return self.model.result_type(indices, system, posterior, self.model.joint_inference,
                                      design, self.model.mixing)

    def condition(self, episode, budget, support=None, *, fit_only=False):
        grid = episode.grid
        rows = episode.support[:budget] if support is None else np.asarray(support)
        if (budget not in BUDGETS or rows.shape != (budget, 3) or rows.dtype.kind not in "iu"
                or np.any(rows < 0) or np.any(rows[:, 2] != 0) or len(np.unique(rows, axis=0)) != budget
                or np.isin(rows[:, 0], episode.configs).any()):
            raise ValueError("Invalid support panel")
        q, load, repeat = rows.T
        indices = q * len(grid.loads) + load
        centers = self.center(indices)
        nominal = grid.nominal[q, load]
        if self.view == "no_orientation":
            xyz = grid.actual[q, load, repeat, :3, 3]
            observed = [Observation(x, None).local_model(t, c)
                        for x, t, c in zip(xyz, nominal, centers, strict=True)]
        else:
            actual = grid.actual[q, load, repeat]
            innovation = chart_log(actual @ np.linalg.inv(nominal)) - centers
            observed = list(zip(innovation, [np.eye(6)] * budget, strict=True))
        query = None if fit_only else grid.q[episode.configs]
        visible_q = np.union1d(q, episode.configs)
        public = (grid.q[visible_q], grid.nominal[visible_q, 0, :3, 3])
        post = self.infer(indices, grid.q[q], observed, query, public)
        if fit_only:
            return post
        query_rows = episode.query[:, 0] * len(grid.loads) + episode.query[:, 1]
        return self.result(post, query_rows, episode.indices)


def fit(dataset, baseline, scales, config):
    from .train import fit_response
    return fit_response(dataset, baseline, scales, config)
