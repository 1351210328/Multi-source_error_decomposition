"""GER-v12 参数协议加载、零断层边界校验、零 Matérn 校验与 5 档负载质心调度模块。"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from src.core.r_field_v12 import (
    HARMONIC_REGIMES_V12,
    SNR_REGIMES_V12,
    SPATIAL_FAMILIES_V12,
    WAVE_FAMILIES_V12,
)

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
DEFAULT_V12_PROTOCOL_PATH = CODE_ROOT / "configs" / "generation_parameter_protocol.v12.json"

TIER_ORDER_V12 = (
    "tier1_harmonic_cobot",
    "tier2_compact_industrial",
    "tier3_medium_hybrid_rv",
    "tier4_heavy_all_rv",
)
SAMPLING_REGIMES_V12 = (
    "ultra_narrow_cell",
    "moderate_subspace",
    "wide_workspace",
)


@dataclass(frozen=True)
class TierSpecV12:
    """单个机械架构层级的物理参数规格。"""

    name: str
    mastering_zero_mrad: float
    theta_ref_base_rad: float
    theta_ref_wrist_rad: float
    lost_motion_base_rad: float
    lost_motion_wrist_rad: float
    joint_residual_mrad: float


@dataclass(frozen=True)
class RobotProfileV12:
    """单款冻结代表机型的物理画像参数。"""

    model: str
    tier: str
    iso9283_repeatability_mm: float
    characteristic_reach_m: float
    workspace_max_xy_m: float
    workspace_median_z_m: float
    extrinsic_scale: float
    joint_residual_mrad: float
    tracker_radius_m: tuple[float, float]
    tracker_height_m: tuple[float, float]


def validate_v12_protocol(protocol: dict) -> None:
    """校验 GER-v12 参数协议的结构完整性、零断层连续性、零 Matérn 约束与物理安全边界。"""
    if protocol.get("architecture") != "GER-v12":
        raise ValueError(f"预期协议架构为 GER-v12，实际为 {protocol.get('architecture')!r}")

    recipe = protocol.get("recipe", {})
    if int(recipe.get("loads_per_configuration", 0)) != 5:
        raise ValueError(f"GER-v12 负载档数上限与配方必须为 5，实际为 {recipe.get('loads_per_configuration')}")
    if int(recipe.get("support_configurations_exact", 0)) != 512:
        raise ValueError("GER-v12 精准支撑池构型数必须为 512")

    tiers = protocol.get("tiers", {})
    for tname in TIER_ORDER_V12:
        if tname not in tiers:
            raise ValueError(f"协议缺失必要层级定义: {tname}")

    base_thetas = [float(tiers[t]["theta_ref_base_rad"]) for t in TIER_ORDER_V12]
    wrist_thetas = [float(tiers[t]["theta_ref_wrist_rad"]) for t in TIER_ORDER_V12]
    if not all(a > b > 0.0 for a, b in zip(base_thetas, base_thetas[1:])):
        raise ValueError(f"层级主轴扭转角未满足 T1>T2>T3>T4 严格单调: {base_thetas}")
    if not all(a > b > 0.0 for a, b in zip(wrist_thetas, wrist_thetas[1:])):
        raise ValueError(f"层级腕部扭转角未满足 T1>T2>T3>T4 严格单调: {wrist_thetas}")

    params = protocol.get("parameters", {})
    forbidden = [
        k for k in params
        if any(tok in k.lower() for tok in ("matern", "inducing_knots", "base_lengths", "output_encoder"))
    ]
    if forbidden:
        raise ValueError(f"GER-v12 协议严禁包含 Matérn 或双编码器参数键: {forbidden}")

    # 1) 校验采样空间体制无缝连续覆盖 [0.12, 0.90] 且绝不触及 1.00
    samp = params["sampling_regimes"]
    if tuple(samp.keys()) != SAMPLING_REGIMES_V12 and set(samp.keys()) != set(SAMPLING_REGIMES_V12):
        raise ValueError(f"sampling_regimes 键集合异常: {list(samp.keys())}")
    r_u = samp["ultra_narrow_cell"]["span_range"]
    r_m = samp["moderate_subspace"]["span_range"]
    r_w = samp["wide_workspace"]["span_range"]
    if not (abs(r_u[0] - 0.12) < 1e-6 and abs(r_u[1] - r_m[0]) < 1e-6 and abs(r_m[1] - r_w[0]) < 1e-6 and abs(r_w[1] - 0.90) < 1e-6):
        raise ValueError(f"sampling_regimes 存在断层或越界: {r_u}, {r_m}, {r_w}")

    # 2) 校验 SNR 体制无缝连续覆盖 alpha_R in [0.10, 1.25] & alpha_rep in [0.75, 3.20]
    snr = params["snr_regimes"]
    if set(snr.keys()) != set(SNR_REGIMES_V12):
        raise ValueError(f"snr_regimes 键集合异常: {list(snr.keys())}")
    ar_n = snr["noise_dominated"]["alpha_r_range"]
    ar_m = snr["moderate_snr"]["alpha_r_range"]
    ar_h = snr["high_snr"]["alpha_r_range"]
    if not (abs(ar_n[1] - ar_m[0]) < 1e-6 and abs(ar_m[1] - ar_h[0]) < 1e-6):
        raise ValueError(f"alpha_r_range 存在断层: {ar_n}, {ar_m}, {ar_h}")
    rep_h = snr["high_snr"]["alpha_rep_range"]
    rep_m = snr["moderate_snr"]["alpha_rep_range"]
    rep_n = snr["noise_dominated"]["alpha_rep_range"]
    if not (abs(rep_h[1] - rep_m[0]) < 1e-6 and abs(rep_m[1] - rep_n[0]) < 1e-6):
        raise ValueError(f"alpha_rep_range 存在断层: {rep_h}, {rep_m}, {rep_n}")
    if float(params["r_repeatability_hard_cap_mm"]) > 0.351:
        raise ValueError("r_repeatability_hard_cap_mm 不得超过 0.35 mm")

    # 3) 校验谐波体制与族集合
    harm = params["harmonic_regimes"]
    if set(harm.keys()) != set(HARMONIC_REGIMES_V12):
        raise ValueError(f"harmonic_regimes 键集合异常: {list(harm.keys())}")
    if tuple(params["r_spatial_families"]) != SPATIAL_FAMILIES_V12:
        raise ValueError(f"GER-v12 空间残差族定义不匹配: {params['r_spatial_families']}")
    if tuple(params["r_wave_families"]) != WAVE_FAMILIES_V12:
        raise ValueError(f"GER-v12 周期波族定义不匹配: {params['r_wave_families']}")

    profiles = protocol.get("robot_profiles", {})
    if len(profiles) != int(protocol.get("representatives", 65)):
        raise ValueError(f"robot_profiles 数量 ({len(profiles)}) 与 representatives 不一致")


def load_v12_protocol(
    protocol_path: Path | str = DEFAULT_V12_PROTOCOL_PATH,
) -> tuple[dict, dict[str, TierSpecV12], dict[str, RobotProfileV12]]:
    """读取并校验 GER-v12 JSON 参数协议，返回原始字典、层级规格表与机型画像表。"""
    path = Path(protocol_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    validate_v12_protocol(raw)

    tiers: dict[str, TierSpecV12] = {}
    for tname, td in raw["tiers"].items():
        tiers[tname] = TierSpecV12(
            name=tname,
            mastering_zero_mrad=float(td["mastering_zero_mrad"]),
            theta_ref_base_rad=float(td["theta_ref_base_rad"]),
            theta_ref_wrist_rad=float(td["theta_ref_wrist_rad"]),
            lost_motion_base_rad=float(td["lost_motion_base_rad"]),
            lost_motion_wrist_rad=float(td["lost_motion_wrist_rad"]),
            joint_residual_mrad=float(td["joint_residual_mrad"]),
        )

    profiles: dict[str, RobotProfileV12] = {}
    for mname, pd in raw["robot_profiles"].items():
        profiles[mname] = RobotProfileV12(
            model=mname,
            tier=str(pd["tier"]),
            iso9283_repeatability_mm=float(pd["iso9283_repeatability_mm"]),
            characteristic_reach_m=float(pd["characteristic_reach_m"]),
            workspace_max_xy_m=float(pd["workspace_max_xy_m"]),
            workspace_median_z_m=float(pd["workspace_median_z_m"]),
            extrinsic_scale=float(pd["extrinsic_scale"]),
            joint_residual_mrad=float(pd["joint_residual_mrad"]),
            tracker_radius_m=(float(pd["tracker_radius_m"][0]), float(pd["tracker_radius_m"][1])),
            tracker_height_m=(float(pd["tracker_height_m"][0]), float(pd["tracker_height_m"][1])),
        )
    return raw, tiers, profiles


def payload_com_schedule_v12(reach_m: float, params: dict) -> np.ndarray:
    """按 V12 协议显式计算臂展自适应的 5 档法兰负载质心偏移序列，形状 (5, 3)，单位 m。

    前 3 档（0%, 30%, 40%）采用同轴质心，第 4 档（60%）采用 X 向偏心，第 5 档（80%）采用 YZ 向偏心，
    确保重载下稳定激发离轴轴承倾覆力矩并与既有 16 项物理尺度门禁同口径对齐。
    """
    ref_reach = float(params["e_payload_com_scale_ref_reach_m"])
    s_lo, s_hi = params["e_payload_com_scale_clip"]
    scale = float(np.clip(float(reach_m) / ref_reach, float(s_lo), float(s_hi)))
    base = params["e_payload_com_base_m"]
    coaxial = np.asarray(base["coaxial"], dtype=np.float64) * scale
    ecc_x = np.asarray(base["eccentric_x"], dtype=np.float64) * scale
    ecc_yz = np.asarray(base["eccentric_yz"], dtype=np.float64) * scale
    return np.vstack([np.repeat(coaxial[None, :], 3, axis=0), ecc_x[None, :], ecc_yz[None, :]])
