"""V10 48 自由度刚体几何公差结构与特征臂长计算原语。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import truncnorm

TRUNCATION_V10: float = 2.5
TRUNC_STD_V10: float = float(truncnorm.std(-TRUNCATION_V10, TRUNCATION_V10))
JOINT_MASTERING_TAPER = np.array([1.00, 1.00, 1.00, 1.15, 1.25, 1.35], dtype=float)


@dataclass(frozen=True)
class GeometricPerturbationV10:
    """48 自由度刚体运动学与关节零位标定几何扰动对象。"""

    delta_q0_rad: np.ndarray      # (6,) 关节零位标定偏移
    before_perturbed: np.ndarray  # (6, 4, 4) 扰动后的关节前连杆变换矩阵
    tool_offset: np.ndarray       # (4, 4) 工具法兰安装偏移变换矩阵
    base_offset: np.ndarray       # (4, 4) 基座坐标系配准残差变换矩阵
    physical_vector: np.ndarray   # (48,) 物理扰动参数向量 (rad / mm)
    reach_m: float


def geometry_scales(chain: dict) -> dict:
    """计算从基座经 6 个关节原点到末端法兰的各段几何特征尺度（单位：m）。"""
    origins = np.asarray(chain["origins"], dtype=float)
    home = np.asarray(chain["zero_flange"], dtype=float)
    if origins.shape != (6, 3) or home.shape != (4, 4) or not np.all(np.isfinite(home)):
        raise ValueError("Invalid six-axis chain or home matrix")
    points = np.vstack([np.zeros(3), origins, home[:3, 3]])
    segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = segments.sum()
    if not np.isfinite(total) or total <= 1e-6:
        raise ValueError("No finite characteristic length above FK tolerance")
    resolved = segments > 1e-6
    local = []
    source = []
    for j in range(7):
        if j == 0:
            indices = [0] if resolved[0] else [1]
        elif j == 6:
            indices = [6] if resolved[6] else [5]
        else:
            indices = [j, j + 1]
        chosen = [n for n in indices if resolved[n]]
        if chosen:
            local.append(float(np.mean(segments[chosen])))
            source.append("mean(" + ",".join("d" + str(n) for n in chosen) + ")")
        else:
            neighbor = [n for n in range(7) if abs(n - j) <= 2 and resolved[n]]
            if neighbor:
                nearest = min(neighbor, key=lambda n: (abs(j - n), n))
                local.append(float(segments[nearest]))
                source.append(f"d{nearest}: adjacent coincidence, nearest local segment")
            else:
                local.append(float(total))
                source.append("sum(d): no resolved segment within two indices")
    return dict(global_m=float(total), segments_m=segments, local_m=np.array(local), source=source)


def characteristic_reach(chain: dict) -> float:
    """从名义运动学链计算有效物理臂展（单位：m）。"""
    gs = geometry_scales(chain)
    r_flange = float(np.linalg.norm(chain["zero_flange"][:3, 3]))
    r_origins = float(np.linalg.norm(chain["origins"], axis=1).max())
    return float(max(0.25, r_flange, r_origins, 0.75 * gs["global_m"]))


def sample_z48(seed: int | np.random.SeedSequence, truncation: float = TRUNCATION_V10) -> np.ndarray:
    """抽样生成 48 个相互独立的单位方差截断标准正态随机变量。"""
    rng = np.random.default_rng(seed)
    std = float(truncnorm.std(-truncation, truncation))
    return truncnorm.rvs(-truncation, truncation, size=48, random_state=rng) / std
