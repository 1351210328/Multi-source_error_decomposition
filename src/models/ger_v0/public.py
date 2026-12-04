"""Frozen public schema, numerical features, and observation maps."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from docs.geu_v5.geu_v5.physics import chart_exp, chart_log, log_rot, pose

BUDGETS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
ROBOT = {"nominal_chain", "joint_limits_rad", "link_mass_kg", "link_com_body_m", "payload_rating_kg"}
CHAIN = {"joint_pre_m", "joint_post_m", "joint_axis_local", "link6_to_flange_m"}
PUBLIC = {"q_cmd_rad", "nominal_tcp_pose_m", "nominal_flange_pose_m",
          "payload_mass_kg", "payload_com_flange_m", "episode_sweep"}
OBSERVATION = {"obs_tcp_position_m", "obs_tcp_rotation"}


def fields(value, allowed, required=()):
    if not isinstance(value, dict) or value.keys() - allowed or set(required) - value.keys():
        raise ValueError("Invalid public field set")


def numeric(value, shape):
    result = np.asarray(value)
    if result.shape != shape or result.dtype.kind not in "fiu" or not np.isfinite(result).all():
        raise ValueError(f"Expected a finite numeric array of shape {shape}")
    return result.astype(float, copy=False)


def masked(value):
    fields(value, {"value", "mask"}, ("value", "mask"))
    if type(value["mask"]) is not bool or (value["value"] is None) == value["mask"]:
        raise ValueError("Masked fields must have a value iff visible")
    return value["value"]


def optional(source, name, shape):
    value = masked(source[name]) if name in source else None
    return (None if value is None else numeric(value, shape))


def rotation(value):
    if (not np.allclose(value @ np.swapaxes(value, -1, -2), np.eye(3), atol=1e-8, rtol=0)
            or not np.allclose(np.linalg.det(value), 1, atol=1e-8, rtol=0)):
        raise ValueError("Invalid rotation")
    return value


def transform(value):
    if not np.allclose(value[..., 3, :], [0, 0, 0, 1], atol=1e-10, rtol=0):
        raise ValueError("Invalid homogeneous transform")
    rotation(value[..., :3, :3])
    return value


def feature_values(value, width):
    """Missing numeric features are NaN internally, with an explicit finite mask."""
    if value is None:
        return np.r_[np.full(width, np.nan), 0.]
    return np.r_[value.reshape(-1), 1.]


@dataclass(frozen=True)
class Robot:
    features: np.ndarray
    limits: np.ndarray | None

    @classmethod
    def from_public(cls, robot):
        fields(robot, ROBOT)
        chain = masked(robot["nominal_chain"]) if "nominal_chain" in robot else None
        chain_features = None
        if chain is not None:
            fields(chain, CHAIN, CHAIN)
            pre = transform(numeric(chain["joint_pre_m"], (6, 4, 4)))
            post = transform(numeric(chain["joint_post_m"], (6, 4, 4)))
            axes = numeric(chain["joint_axis_local"], (6, 3))
            if not np.allclose(np.linalg.norm(axes, axis=1), 1, atol=1e-8, rtol=0):
                raise ValueError("Joint axes must have unit length")
            flange = transform(numeric(chain["link6_to_flange_m"], (4, 4)))
            frame = np.eye(4)
            points = [np.zeros(3)]
            for first, second in zip(pre, post, strict=True):
                joint = frame @ first
                points.append(joint[:3, 3])
                frame = joint @ second
            points.append((frame @ flange)[:3, 3])
            lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
            total_length = lengths.sum()
            if total_length <= 0:
                raise ValueError("Nominal chain must have a nonzero characteristic length")
            chain_features = np.r_[pre[:, :3].ravel(), post[:, :3].ravel(), axes.ravel(),
                                   flange[:3].ravel(), lengths, lengths / total_length]
        limits = optional(robot, "joint_limits_rad", (6, 2))
        if limits is not None and (limits[:, 1] <= limits[:, 0]).any():
            raise ValueError("Invalid joint limits")
        features = [feature_values(chain_features, 188), feature_values(limits, 12)]
        for name, shape in (("link_mass_kg", (6,)), ("link_com_body_m", (6, 3)),
                            ("payload_rating_kg", ())):
            value = optional(robot, name, shape)
            if value is not None and name != "link_com_body_m" and (value <= 0).any():
                raise ValueError("Nominal masses and ratings must be positive")
            features.append(feature_values(value, int(np.prod(shape))))
        return cls(np.concatenate(features), limits)


@dataclass(frozen=True)
class Row:
    q: np.ndarray
    tcp: np.ndarray
    flange: np.ndarray | None
    mass: np.ndarray | None
    com: np.ndarray | None

    @classmethod
    def from_public(cls, row):
        q = numeric(row["q_cmd_rad"], (6,))
        tcp = transform(numeric(row["nominal_tcp_pose_m"], (4, 4)))
        flange = optional(row, "nominal_flange_pose_m", (4, 4))
        if flange is not None:
            transform(flange)
        mass = optional(row, "payload_mass_kg", ())
        if mass is not None and mass < 0:
            raise ValueError("Negative payload mass")
        return cls(q, tcp, flange, mass, optional(row, "payload_com_flange_m", (3,)))

def row_features(robot, q, tcp, flange, mass, com):
    """Shared batched dictionary. NaN denotes a whole masked field."""
    periodic = np.column_stack((np.sin(q), np.cos(q)))
    blocks = [periodic, tcp[:, :3].reshape(len(q), 12),
              np.broadcast_to(robot.features, (len(q), len(robot.features)))]
    for value in (flange[:, :3].reshape(len(q), 12), mass[:, None], com,
                  mass[:, None] * com, mass[:, None] * periodic):
        blocks.extend((value, np.isfinite(value[:, :1])))
    return np.column_stack(blocks)


@dataclass(frozen=True)
class Observation:
    position: np.ndarray | None
    orientation: np.ndarray | None

    @classmethod
    def from_public(cls, row):
        position = optional(row, "obs_tcp_position_m", (3,))
        orientation = optional(row, "obs_tcp_rotation", (3, 3))
        if orientation is not None:
            rotation(orientation)
        if position is None and orientation is None:
            raise ValueError("Support record has no observation")
        return cls(position, orientation)

    def local_model(self, nominal, mean):
        """Return innovation and derivative with respect to the six chart axes."""
        if self.position is not None and self.orientation is not None:
            relative = pose(self.position, self.orientation) @ np.linalg.inv(nominal)
            return chart_log(relative) - mean, np.eye(6)
        if self.orientation is not None:
            observed = log_rot(self.orientation @ nominal[:3, :3].T)
            return observed - mean[3:], np.eye(6)[3:]

        # Position only: T(xi)=Exp(xi) T00. Work in Cartesian mm, no measured rotation.
        def position_mm(xi):
            transformed = chart_exp(xi) @ nominal
            return 1000 * (transformed[..., :3, 3] - nominal[:3, 3])

        step = np.array([1e-3] * 3 + [1e-6] * 3)
        eye = np.diag(step)
        derivative = ((position_mm(mean + eye) - position_mm(mean - eye)) /
                      (2 * step[:, None])).T
        return 1000 * (self.position - nominal[:3, 3]) - position_mm(mean), derivative


@dataclass(frozen=True)
class Request:
    task: str
    robot: Robot
    support: tuple
    observations: tuple
    query: tuple
    indices: np.ndarray
    query_q: np.ndarray

    @classmethod
    def parse(cls, request):
        keys = {"r_task", "robot_nominal", "support_budget", "support", "query"}
        fields(request, keys, keys)
        task = request["r_task"]
        budget = request["support_budget"]
        if task not in ("A", "B") or type(budget) is not int or budget not in BUDGETS:
            raise ValueError("Unknown task or frozen support budget")
        support_rows, query_rows = request["support"], request["query"]
        if not isinstance(support_rows, list) or not isinstance(query_rows, list):
            raise ValueError("Support and query must be row arrays")
        if len(support_rows) != budget or not query_rows:
            raise ValueError("Mismatched support budget or empty query")
        robot = Robot.from_public(request["robot_nominal"])
        support, observations, query, indices = [], [], [], []
        required = ("q_cmd_rad", "nominal_tcp_pose_m", "episode_sweep")
        for raw in support_rows:
            fields(raw, PUBLIC | OBSERVATION, required)
            if type(raw["episode_sweep"]) is not int or raw["episode_sweep"] != 0:
                raise ValueError("Support must come exclusively from repeat 1")
            support.append(Row.from_public(raw))
            observations.append(Observation.from_public(raw))
        by_index, by_position = {}, {}
        for raw in query_rows:
            fields(raw, PUBLIC | {"config_index"}, (*required, "config_index"))
            if type(raw["episode_sweep"]) is not int or raw["episode_sweep"] != int(task == "B"):
                raise ValueError("Wrong target repeat for task")
            row = Row.from_public(raw)
            index = raw["config_index"]
            key = tuple(row.q)
            if (type(index) is not int or index < 0 or
                    by_index.get(index, key) != key or by_position.get(key, index) != index):
                raise ValueError("A config_index must identify exactly one query configuration")
            query.append(row)
            indices.append(index)
            by_index[index] = key
            by_position[key] = index
        if set(by_index) != set(range(len(by_index))):
            raise ValueError("Query config_index values must be contiguous")
        query_q = np.array([by_index[i] for i in range(len(by_index))])
        support_q = np.stack([row.q for row in support])
        if robot.limits is not None:
            span = robot.limits[:, 1] - robot.limits[:, 0]
            overlap = cdist(query_q / span, support_q / span, "chebyshev") <= .02
        else:
            # The shard adapter also uses the audited, unmasked limits and fold keys.
            overlap = cdist(query_q, support_q, "chebyshev") <= 1e-8
        if overlap.any():
            raise ValueError("Support and query configurations must be separated")
        return cls(task, robot, tuple(support), tuple(observations), tuple(query),
                   np.array(indices), query_q)
