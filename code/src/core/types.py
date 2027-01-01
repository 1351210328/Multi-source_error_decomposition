"""V12 核心公开数据契约、双真机视图情节对象与原子文件 I/O 原语。

严格遵循 V12 v2.1 终审定稿规范：
1. 彻底移除无真机场景的 `full` 双编码器视图与 `obs_q_rad` 字段，唯一合法双视图为 `pose6d`（6D 激光跟踪仪）与 `pos3d`（3D 单靶球）；
2. 底层负载档数精简为 5 档代表性负载（`NUM_LOADS = 5`），每台安装精准锁定 `512` 个唯一支撑构型（零浪费），
   剩余构型（`128 / 256 / 384`）全部归入严格防泄漏且同工作空间均匀交错的查询集；
3. 原生支持 `b_max = 512` 下的全部预算档位 `(16, 32, 64, 128, 192, 256, 384, 512)`。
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

# V12 冻结预算档位、双真机视图与网格常量
BUDGETS_V12: tuple[int, ...] = (16, 32, 64, 128, 192, 256, 384, 512)
SUPPORT_CONFIGS_EXACT: int = 512
NUM_LOADS: int = 5
NUM_REPEATS: int = 3
POSE6D_VIEW_V12: str = "pose6d"
POS3D_VIEW_V12: str = "pos3d"
VALID_VIEWS_V12: tuple[str, ...] = (POSE6D_VIEW_V12, POS3D_VIEW_V12)
GRAVITY = np.array([0.0, 0.0, -9.81], dtype=np.float64)

_ROBOT_KEYS = {"nominal_chain", "joint_limits_rad", "link_mass_kg", "link_com_body_m", "payload_rating_kg"}
_CHAIN_KEYS = {"joint_pre_m", "joint_post_m", "joint_axis_local", "link6_to_flange_m"}


def normalize_view_v12(view: str) -> str:
    """将观测视图规范化至 V12 唯一合法双视图（`pose6d` 或 `pos3d`）。"""
    v = str(view).strip().lower()
    if v in ("pose6d", "6d", "mq", "missing_obs_q"):
        return POSE6D_VIEW_V12
    if v in ("pos3d", "3d", "no_orientation", "missing_obs", "missing_obs_q_rot"):
        return POS3D_VIEW_V12
    raise ValueError(f"非法 V12 观测视图 {view!r}，V12 仅允许 'pose6d' 或 'pos3d'（已彻底移除双编码器视图）")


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


@dataclass(frozen=True)
class Observation:
    """支撑集单条实测位姿观测（末端 3D 位置 + 可选 3x3 姿态矩阵）。"""

    position: np.ndarray | None
    orientation: np.ndarray | None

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
class RecordV12:
    """经 SHA-256 哈希审计的单个 GER-v12 安装分片元信息记录。"""

    directory: str
    model: str
    tier: str
    cluster: str
    role: str
    signature: str
    shards: dict
    sampling_regime: str = "wide_workspace"
    snr_regime: str = "high_snr"
    harmonic_regime: str = "strong_h34"
    num_configs: int = 896


@dataclass(frozen=True)
class UnifiedRequestV12:
    """单个 GER-v12 情节的公开推理请求（仅双真机视图 `pose6d` / `pos3d`，彻底移除双编码器角）。"""

    support_budget: int
    view: str
    robot: Robot
    support: tuple[Row, ...]
    observations: tuple[Observation, ...]
    query: tuple[Row, ...]
    indices: np.ndarray    # (M_cond,) 查询行到唯一查询构型索引 [0..M_cfg-1]
    query_q: np.ndarray    # (M_cfg, 6) 唯一查询关节构型


@dataclass(frozen=True)
class GridV12:
    """单个安装实例的 N_q x 5 x 3 观测与名义位姿网格（N_q in {640, 768, 896}）。"""

    q: np.ndarray                     # (N_q, 6)
    nominal: np.ndarray               # (N_q, 5, 4, 4)
    loads: np.ndarray                 # (5,)
    com: np.ndarray                   # (5, 3)
    robot: dict
    actual: np.ndarray | None = None  # (N_q, 5, 3, 4, 4)


class EpisodeV12:
    """基于精准 512 支撑池与零浪费查询集的 GER-v12 情节对象（带严格 0.02 切比雪夫隔离核验）。"""

    def __init__(self, grid: GridV12, tables: dict, repeats: int = 1, mode: str = "standard"):
        self.grid = grid
        self.repeats = int(repeats)
        self.mode = str(mode)
        if tuple(int(x) for x in tables["budgets"]) != BUDGETS_V12:
            raise ValueError(f"Budget table mismatch: {tables['budgets']} vs {BUDGETS_V12}")

        self.support_configs = np.asarray(tables["support_configs"], dtype=int)
        self.query_configs = np.asarray(tables["query_configs"], dtype=int)
        if len(self.support_configs) != SUPPORT_CONFIGS_EXACT:
            raise ValueError(f"V12 支撑池构型数须严格为 {SUPPORT_CONFIGS_EXACT}，实际 {len(self.support_configs)}")

        key = (
            "fold0_singleload_R1_support"
            if self.mode == "singleload"
            else f"fold0_R{self.repeats}_support"
        )
        self.support = self._validate_triples(tables[key])
        q_cond = np.asarray(tables["fold0_query_conditions"], dtype=int)
        if (
            q_cond.ndim != 2
            or q_cond.shape[1] != 2
            or (q_cond < 0).any()
            or (q_cond >= [len(grid.q), len(grid.loads)]).any()
        ):
            raise ValueError("Invalid V12 query_conditions table")
        self.query = q_cond

        _, first_pos = np.unique(self.query[:, 0], return_index=True)
        unique_ordered = self.query[np.sort(first_pos), 0]
        self.configs = unique_ordered
        lut = {int(c): idx for idx, c in enumerate(self.configs)}
        self.indices = np.array([lut[int(q)] for q in self.query[:, 0]], dtype=int)

        if np.intersect1d(self.support_configs, self.configs).size > 0:
            raise ValueError("Support and query configurations overlap")

        limits = np.asarray(grid.robot["joint_limits_rad"]["value"], dtype=float)
        coords = grid.q / np.ptp(limits, axis=1)
        if (cdist(coords[self.configs], coords[self.support_configs], "chebyshev") <= 0.02).any():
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
            raise ValueError("Invalid V12 support triple index table")
        return rows

    def public_requests(
        self,
        view: str,
        directory: str,
        budgets: tuple[int, ...] = BUDGETS_V12,
    ):
        """按请求预算依次生成无泄漏的 UnifiedRequestV12 对象。"""
        del directory
        if self.grid.actual is None:
            raise ValueError("EpisodeV12.public_requests requires loaded actual pose observations")
        nv = normalize_view_v12(view)
        robot = Robot.from_public(self.grid.robot)
        show_flange = bool(self.grid.robot.get("nominal_chain", {}).get("mask"))

        def make_row(q_i: int, l_i: int) -> Row:
            nom = self.grid.nominal[q_i, l_i].copy()
            return Row(
                self.grid.q[q_i].copy(),
                nom,
                nom if show_flange else None,
                np.asarray(self.grid.loads[l_i], dtype=np.float64).copy(),
                self.grid.com[l_i].copy(),
            )

        sup_pool = self.support[: max(budgets)]
        sup_rows = tuple(make_row(int(q), int(l)) for q, l, _ in sup_pool)
        sup_obs = []
        for q, l, k in sup_pool:
            pose_mat = self.grid.actual[int(q), int(l), int(k)]
            rot = None if nv == POS3D_VIEW_V12 else pose_mat[:3, :3].copy()
            sup_obs.append(Observation(pose_mat[:3, 3].copy(), rot))

        qry_rows = tuple(make_row(int(q), int(l)) for q, l in self.query)
        base_req = UnifiedRequestV12(
            support_budget=0,
            view=nv,
            robot=robot,
            support=(),
            observations=(),
            query=qry_rows,
            indices=self.indices.copy(),
            query_q=self.grid.q[self.configs].copy(),
        )

        for b in budgets:
            yield replace(
                base_req,
                support_budget=int(b),
                support=sup_rows[: int(b)],
                observations=tuple(sup_obs[: int(b)]),
            )
