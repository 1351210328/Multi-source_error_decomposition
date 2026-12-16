"""GER-v6 48 自由度完整刚体运动学与关节零位标定几何误差生成器（G）。

修复 v5.3.2 的缺陷 G-1，恢复以下完整物理公差：
- 绕各关节驱动轴的 6 自由度关节零位标定偏移 Delta q_0（真实工业界首要几何误差源）
- 30 自由度完整 6 连杆几何公差：6 个连杆 x（包含轴向 Delta d_i 的 3 维平移 + 2 维正交轴线倾角）
- 6 自由度工具法兰安装偏移
- 6 自由度基座坐标系配准残差
同时严格将 G 保持在刚体运动学范畴内（将齿轮纹波交由 mu_R(q) 建模）。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.stats import truncnorm

ROOT = Path(__file__).resolve().parents[2]
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chart_exp  # noqa: E402
from geometry import geometry_scales  # noqa: E402
from .robots_v6 import TierSpec

TRUNCATION_V6 = 2.5
TRUNC_STD_V6 = float(truncnorm.std(-TRUNCATION_V6, TRUNCATION_V6))
# 从底座/肩部大直径编码器到腕部紧凑型编码器的温和几何直径锥度系数
JOINT_MASTERING_TAPER = np.array([1.00, 1.00, 1.00, 1.15, 1.25, 1.35], dtype=float)


@dataclass(frozen=True)
class GeometricPerturbationV6:
    delta_q0_rad: np.ndarray      # (6,) 关节零位标定偏移
    before_perturbed: np.ndarray  # (6, 4, 4) 扰动后的关节前连杆变换矩阵
    tool_offset: np.ndarray       # (4, 4) 扰动后的工具法兰变换矩阵
    base_offset: np.ndarray       # (4, 4) 基座配准残差变换矩阵
    physical_vector: np.ndarray   # (48,) 物理扰动参数向量 (rad / mm)
    reach_m: float


def characteristic_reach(chain: dict) -> float:
    """从名义运动学链计算有效物理臂展 (m)。"""
    gs = geometry_scales(chain)
    r_flange = float(np.linalg.norm(chain["zero_flange"][:3, 3]))
    r_origins = float(np.linalg.norm(chain["origins"], axis=1).max())
    return float(max(0.25, r_flange, r_origins, 0.75 * gs["global_m"]))


def sample_z48(seed: int | np.random.SeedSequence, truncation: float = TRUNCATION_V6) -> np.ndarray:
    """抽样生成 48 个相互独立的单位方差截断标准正态随机变量。"""
    rng = np.random.default_rng(seed)
    std = float(truncnorm.std(-truncation, truncation))
    return truncnorm.rvs(-truncation, truncation, size=48, random_state=rng) / std


def physical_scales_v6(chain: dict, tier: TierSpec, params: dict) -> np.ndarray:
    """构造与 sample_z48 布局一致的 48 维物理公差尺度向量。

    z48 布局：
      [0:6]   -> 6 个关节零位标定偏移 Delta q_0 (rad)
      [6:36]  -> 6 个连杆 x [tx_mm, ty_mm, tz_mm, tilt1_rad, tilt2_rad]（共 30 维）
      [36:42] -> 工具法兰偏移 [tx_mm, ty_mm, tz_mm, rx_rad, ry_rad, rz_rad]
      [42:48] -> 基座配准残差 [tx_mm, ty_mm, tz_mm, rx_rad, ry_rad, rz_rad]
    """
    reach_m = characteristic_reach(chain)
    gauges = geometry_scales(chain)["local_m"]  # (7,) 局部连杆特征长度 (m)

    alpha = float(params["g_link_alpha"])
    beta_rad = float(params["g_link_beta_rad"])
    mastering_mult = float(params["g_mastering_scale"])
    reach_damp = float(params["g_reach_damping"])
    base_pos_mm = float(params["g_base_pos_mm"])
    base_rot_rad = float(params["g_base_rot_rad"])

    # 大型重负载长臂展机械臂采用更精密的工装/电子测头（EMT）角度零位标定，使 TCP 精度保持在约 1.5-3 mm
    damping_factor = (1.20 / max(reach_m, 0.35)) ** reach_damp
    sigma_q0 = (tier.mastering_zero_mrad * 1e-3) * mastering_mult * damping_factor * JOINT_MASTERING_TAPER

    scales = np.empty(48, dtype=float)
    scales[0:6] = sigma_q0

    for i in range(6):
        offset = 6 + 5 * i
        scales[offset:offset + 3] = alpha * 1000.0 * gauges[i] * damping_factor
        scales[offset + 3:offset + 5] = beta_rad * damping_factor

    scales[36:39] = alpha * 1000.0 * gauges[6] * damping_factor
    scales[39:42] = beta_rad * damping_factor
    scales[42:45] = base_pos_mm
    scales[45:48] = base_rot_rad
    return scales


def perturb_chain_v6(
    chain: dict,
    z48: np.ndarray,
    tier: TierSpec,
    params: dict,
) -> GeometricPerturbationV6:
    """将完整的 48 自由度物理公差施加于名义六轴串联运动学链。"""
    z48 = np.asarray(z48, dtype=float)
    max_z = TRUNCATION_V6 / TRUNC_STD_V6 + 1e-12
    if z48.shape != (48,) or not np.isfinite(z48).all() or np.any(np.abs(z48) > max_z):
        raise ValueError("Invalid standardized 48-DoF G draw")

    axes = np.asarray(chain["axes"], dtype=float)
    if axes.shape != (6, 3) or not np.all((axes == 0) | (axes == 1)) or not np.all(axes.sum(axis=1) == 1):
        raise ValueError("Local joint axes must be canonical Cartesian unit vectors")

    scales = physical_scales_v6(chain, tier, params)
    phys = z48 * scales

    delta_q0 = phys[0:6].copy()
    before = chain["before"].copy()
    for i in range(6):
        local_axis = axes[i]
        ortho_plane = np.eye(3)[:, local_axis == 0]  # (3, 2) 正交倾角轴基底
        offset = 6 + 5 * i
        trans_mm = phys[offset:offset + 3]           # 包含轴向 Delta d_i 的完整三维连杆平移公差
        rot_rad = ortho_plane @ phys[offset + 3:offset + 5]
        before[i] = before[i] @ chart_exp(np.r_[trans_mm, rot_rad])

    tool = chart_exp(phys[36:42])
    base = chart_exp(phys[42:48])
    return GeometricPerturbationV6(
        delta_q0_rad=delta_q0,
        before_perturbed=before,
        tool_offset=tool,
        base_offset=base,
        physical_vector=phys,
        reach_m=characteristic_reach(chain),
    )
