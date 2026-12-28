"""V11 核心公开数据契约、统一情节对象与原子文件 I/O 原语。

提供与物理信息隔离规范严格一致的公开结构体：
- `Robot`：仅封装名义运动学链、关节限位、连杆质量/质心与额定负载；
- `Row`：单条工况的名义位姿、指令关节角与负载描述；
- `Observation`：支持集单条末端观测（位置 + 可选姿态旋转矩阵）；
- `RecordV11` / `GridV11` / `EpisodeV11` / `UnifiedRequestV11`：虚拟与真机统一请求契约；
- `digest_file` / `read_json` / `write_json_atomic` / `write_npz_exclusive`：加密哈希与原子落盘工具。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.distance import cdist

from .kinematics import chart_exp, chart_log, log_rot, pose

# 冻结支撑集预算档位、可见性视图与网格常量
BUDGETS: tuple[int, ...] = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
VIEWS: tuple[str, ...] = ("full", "no_physical", "no_load", "no_orientation", "native")
NUM_LOADS: int = 8
NUM_REPEATS: int = 3
GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)

_ROBOT_KEYS = {"nominal_chain", "joint_limits_rad", "link_mass_kg", "link_com_body_m", "payload_rating_kg"}
_CHAIN_KEYS = {"joint_pre_m", "joint_post_m", "joint_axis_local", "link6_to_flange_m"}


def digest_file(path: str | Path) -> str:
    """计算指定文件的 SHA-256 十六进制摘要。"""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: str | Path) -> dict:
    """以 UTF-8 编码读取 JSON 对象。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: Path, value: dict) -> None:
    """原子写入格式化 JSON 文件（先刷盘临时文件再替换目标路径，避免半写损坏）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_npz_exclusive(path: Path, **data: np.ndarray) -> None:
    """独占创建并同步刷盘压缩 NPZ 文件（若目标已存在则抛出 FileExistsError）。"""
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **data)
        stream.flush()
        os.fsync(stream.fileno())


def visible(value) -> dict:
    """将数值数组包装为带显式可见性掩码的公开字段字典。"""
    return {"mask": value is not None, "value": None if value is None else np.asarray(value).tolist()}


def _check_fields(value, allowed, required=()) -> None:
    if not isinstance(value, dict) or value.keys() - allowed or set(required) - value.keys():
        raise ValueError("Invalid public field set")


def _numeric(value, shape) -> np.ndarray:
    result = np.asarray(value)
    if result.shape != shape or result.dtype.kind not in "fiu" or not np.isfinite(result).all():
        raise ValueError(f"Expected a finite numeric array of shape {shape}")
    return result.astype(float, copy=False)


def _masked(value):
    _check_fields(value, {"value", "mask"}, ("value", "mask"))
    if type(value["mask"]) is not bool or (value["value"] is None) == value["mask"]:
        raise ValueError("Masked fields must have a value iff visible")
    return value["value"]


def _optional(source, name, shape):
    value = _masked(source[name]) if name in source else None
    return None if value is None else _numeric(value, shape)


def _check_rotation(value: np.ndarray) -> np.ndarray:
    if (
        not np.allclose(value @ np.swapaxes(value, -1, -2), np.eye(3), atol=1e-8, rtol=0)
        or not np.allclose(np.linalg.det(value), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("Invalid rotation")
    return value


def _check_transform(value: np.ndarray) -> np.ndarray:
    if not np.allclose(value[..., 3, :], [0, 0, 0, 1], atol=1e-10, rtol=0):
        raise ValueError("Invalid homogeneous transform")
    _check_rotation(value[..., :3, :3])
    return value


def _feature_values(value: np.ndarray | None, width: int) -> np.ndarray:
    """将可见数值拼接 1 位显式可见性标志；缺失字段以 NaN + 0 标志编码。"""
    if value is None:
        return np.r_[np.full(width, np.nan), 0.0]
    return np.r_[value.reshape(-1), 1.0]


@dataclass(frozen=True)
class Robot:
    """公开名义机器人物理参数容器（230 维扁平向量 + 6x2 关节限位）。"""

    features: np.ndarray
    limits: np.ndarray | None

    @classmethod
    def from_public(cls, robot: dict) -> "Robot":
        _check_fields(robot, _ROBOT_KEYS)
        chain = _masked(robot["nominal_chain"]) if "nominal_chain" in robot else None
        chain_features = None
        if chain is not None:
            _check_fields(chain, _CHAIN_KEYS, _CHAIN_KEYS)
            pre = _check_transform(_numeric(chain["joint_pre_m"], (6, 4, 4)))
            post = _check_transform(_numeric(chain["joint_post_m"], (6, 4, 4)))
            axes = _numeric(chain["joint_axis_local"], (6, 3))
            if not np.allclose(np.linalg.norm(axes, axis=1), 1, atol=1e-8, rtol=0):
                raise ValueError("Joint axes must have unit length")
            flange = _check_transform(_numeric(chain["link6_to_flange_m"], (4, 4)))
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
            chain_features = np.r_[
                pre[:, :3].ravel(),
                post[:, :3].ravel(),
                axes.ravel(),
                flange[:3].ravel(),
                lengths,
                lengths / total_length,
            ]
        limits = _optional(robot, "joint_limits_rad", (6, 2))
        if limits is not None and (limits[:, 1] <= limits[:, 0]).any():
            raise ValueError("Invalid joint limits")
        features = [_feature_values(chain_features, 188), _feature_values(limits, 12)]
        for name, shape in (
            ("link_mass_kg", (6,)),
            ("link_com_body_m", (6, 3)),
            ("payload_rating_kg", ()),
        ):
            value = _optional(robot, name, shape)
            if value is not None and name != "link_com_body_m" and (value <= 0).any():
                raise ValueError("Nominal masses and ratings must be positive")
            features.append(_feature_values(value, int(np.prod(shape))))
        return cls(np.concatenate(features), limits)


@dataclass(frozen=True)
class Row:
    """单条支撑或查询工况的公开输入记录。"""

    q: np.ndarray
    tcp: np.ndarray
    flange: np.ndarray | None
    mass: np.ndarray | None
    com: np.ndarray | None

    @classmethod
    def from_public(cls, row: dict) -> "Row":
        q = _numeric(row["q_cmd_rad"], (6,))
        tcp = _check_transform(_numeric(row["nominal_tcp_pose_m"], (4, 4)))
        flange = _optional(row, "nominal_flange_pose_m", (4, 4))
        if flange is not None:
            _check_transform(flange)
        mass = _optional(row, "payload_mass_kg", ())
        if mass is not None and mass < 0:
            raise ValueError("Negative payload mass")
        return cls(q, tcp, flange, mass, _optional(row, "payload_com_flange_m", (3,)))


@dataclass(frozen=True)
class Observation:
    """支撑集单条实测位姿观测（末端 3D 位置 + 可选 3x3 姿态矩阵）。"""

    position: np.ndarray | None
    orientation: np.ndarray | None

    @classmethod
    def from_public(cls, row: dict) -> "Observation":
        position = _optional(row, "obs_tcp_position_m", (3,))
        orientation = _optional(row, "obs_tcp_rotation", (3, 3))
        if orientation is not None:
            _check_rotation(orientation)
        if position is None and orientation is None:
            raise ValueError("Support record has no observation")
        return cls(position, orientation)

    def local_model(self, nominal: np.ndarray, mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回相对于当前均值的观测新息与对 6 维左图册坐标的局部雅可比。"""
        if self.position is not None and self.orientation is not None:
            relative = pose(self.position, self.orientation) @ np.linalg.inv(nominal)
            return chart_log(relative) - mean, np.eye(6)
        if self.orientation is not None:
            observed = log_rot(self.orientation @ nominal[:3, :3].T)
            return observed - mean[3:], np.eye(6)[3:]

        def position_mm(xi: np.ndarray) -> np.ndarray:
            transformed = chart_exp(xi) @ nominal
            return 1000.0 * (transformed[..., :3, 3] - nominal[:3, 3])

        step = np.array([1e-3] * 3 + [1e-6] * 3)
        eye = np.diag(step)
        derivative = ((position_mm(mean + eye) - position_mm(mean - eye)) / (2.0 * step[:, None])).T
        return 1000.0 * (self.position - nominal[:3, 3]) - position_mm(mean), derivative


@dataclass(frozen=True)
class RecordV11:
    """经哈希审计的单个安装分片元信息记录。"""

    directory: str
    model: str
    tier: str
    cluster: str
    role: str
    signature: str
    shards: dict
    sampling_regime: str = "full_workspace"


@dataclass(frozen=True)
class UnifiedRequestV11:
    """单个统一 GER-v11 情节的公开推理请求（可选携带双编码器关节输出侧实测角 obs_q_rad）。"""

    support_budget: int
    view: str
    robot: Robot
    support: tuple[Row, ...]
    observations: tuple[Observation, ...]
    query: tuple[Row, ...]
    indices: np.ndarray    # (M_cond,) 将每条查询 Row 映射到唯一查询构型 query_q [0..M_cfg-1]
    query_q: np.ndarray    # (M_cfg, 6) 唯一查询关节构型
    obs_q_rad: np.ndarray | None = None


@dataclass(frozen=True)
class GridV11:
    """单个安装实例的 400x8x3 观测与名义位姿网格。"""

    q: np.ndarray                     # (400, 6)
    nominal: np.ndarray               # (400, 8, 4, 4)
    loads: np.ndarray                 # (8,)
    com: np.ndarray                   # (8, 3)
    robot: dict
    actual: np.ndarray | None = None  # (400, 8, 3, 4, 4)

    def robot_view(self, view: str) -> dict:
        if view not in VIEWS:
            raise ValueError(f"Unrecognized visibility view: {view!r}")
        if view == "native":
            return {}
        if view == "no_physical":
            return {k: v for k, v in self.robot.items() if k == "payload_rating_kg"}
        if view == "no_load":
            return {k: v for k, v in self.robot.items() if k != "payload_rating_kg"}
        return self.robot


class EpisodeV11:
    """在 400x8x3 安装分片上构建的两折支撑/查询情节（带 0.02 切比雪夫隔离核验）。"""

    def __init__(self, grid: GridV11, tables: dict, fold: int, repeats: int = 1):
        self.grid = grid
        self.fold = int(fold)
        self.repeats = int(repeats)
        if tuple(tables["budgets"]) != BUDGETS:
            raise ValueError("Budget table does not match frozen BUDGETS")

        self.support = self._validate_triples(tables[f"fold{fold}_R{repeats}_support"])
        q_cond = np.asarray(tables[f"fold{fold}_query_conditions"], dtype=int)
        if (
            q_cond.ndim != 2
            or q_cond.shape[1] != 2
            or (q_cond < 0).any()
            or (q_cond >= [len(grid.q), len(grid.loads)]).any()
        ):
            raise ValueError("Invalid unified query_conditions table")
        self.query = q_cond

        _, first_pos = np.unique(self.query[:, 0], return_index=True)
        unique_ordered = self.query[np.sort(first_pos), 0]
        self.configs = unique_ordered
        lut = {int(c): idx for idx, c in enumerate(self.configs)}
        self.indices = np.array([lut[int(q)] for q in self.query[:, 0]], dtype=int)

        if np.intersect1d(np.unique(self.support[:, 0]), self.configs).size > 0:
            raise ValueError("Support and query configurations overlap")

        limits = np.asarray(grid.robot["joint_limits_rad"]["value"], dtype=float)
        coords = grid.q / np.ptp(limits, axis=1)
        if (cdist(coords[self.configs], coords[np.unique(self.support[:, 0])], "chebyshev") <= 0.02).any():
            raise ValueError("Near-configuration Chebyshev separation (0.02) violated")
        self.coordinates = coords[self.configs]

    def _validate_triples(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=int)
        if (
            rows.ndim != 2
            or rows.shape[1] != 3
            or (rows < 0).any()
            or (rows >= [len(self.grid.q), len(self.grid.loads), NUM_REPEATS]).any()
            or len(rows) == 0
            or len(np.unique(rows, axis=0)) != len(rows)
        ):
            raise ValueError("Invalid support triple index table")
        return rows

    def public_requests(
        self,
        view: str,
        directory: str,
        budgets: tuple[int, ...] = BUDGETS,
    ):
        """按请求预算依次生成无泄漏的 UnifiedRequestV11 对象。"""
        if self.grid.actual is None:
            raise ValueError("EpisodeV11.public_requests requires loaded actual pose observations")
        hidden_load = view in ("native", "no_load")
        robot = Robot.from_public(self.grid.robot_view(view))
        show_flange = view not in ("native", "no_physical") and self.grid.robot.get("nominal_chain", {}).get("mask")

        def make_row(q_i: int, l_i: int) -> Row:
            nom = self.grid.nominal[q_i, l_i].copy()
            return Row(
                self.grid.q[q_i].copy(),
                nom,
                nom if show_flange else None,
                None if hidden_load else np.asarray(self.grid.loads[l_i]).copy(),
                None if hidden_load else self.grid.com[l_i].copy(),
            )

        sup_pool = self.support[: max(budgets)]
        sup_rows = tuple(make_row(int(q), int(l)) for q, l, _ in sup_pool)
        sup_obs = []
        for q, l, k in sup_pool:
            pose_mat = self.grid.actual[int(q), int(l), int(k)]
            rot = None if view == "no_orientation" else pose_mat[:3, :3].copy()
            sup_obs.append(Observation(pose_mat[:3, 3].copy(), rot))

        qry_rows = tuple(make_row(int(q), int(l)) for q, l in self.query)
        base_req = UnifiedRequestV11(
            support_budget=0,
            view=view,
            robot=robot,
            support=(),
            observations=(),
            query=qry_rows,
            indices=self.indices.copy(),
            query_q=self.grid.q[self.configs].copy(),
        )

        for b in budgets:
            order = np.arange(b)
            if hidden_load:
                rng = np.random.default_rng(
                    int.from_bytes(f"{directory}|{self.fold}|b{b}".encode("utf-8"), "little") % (2**63)
                )
                order = rng.permutation(order)
            yield replace(
                base_req,
                support_budget=int(b),
                support=tuple(sup_rows[i] for i in order),
                observations=tuple(sup_obs[i] for i in order),
            )
