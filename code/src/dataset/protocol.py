"""GER-v11 参数协议加载、防循环论证结构校验与显式负载质心偏移调度模块。"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from src.core.r_field_v11 import SPATIAL_FAMILIES_V11, WAVE_FAMILIES_V11

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
DEFAULT_V11_PROTOCOL_PATH = CODE_ROOT / "configs" / "generation_parameter_protocol.v11.json"

TIER_ORDER_V11 = (
    "tier1_harmonic_cobot",
    "tier2_compact_industrial",
    "tier3_medium_hybrid_rv",
    "tier4_heavy_all_rv",
)


@dataclass(frozen=True)
class TierSpecV11:
    """单个机械架构层级的物理参数规格。"""

    name: str
    mastering_zero_mrad: float
    theta_ref_base_rad: float
    theta_ref_wrist_rad: float
    lost_motion_base_rad: float
    lost_motion_wrist_rad: float
    joint_residual_mrad: float


@dataclass(frozen=True)
class RobotProfileV11:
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


def validate_v11_protocol(protocol: dict) -> None:
    """校验 GER-v11 参数协议的结构完整性、单调性、零 Matérn 约束与物理安全边界。"""
    if protocol.get("architecture") != "GER-v11":
        raise ValueError(f"预期协议架构为 GER-v11，实际为 {protocol.get('architecture')!r}")

    tiers = protocol.get("tiers", {})
    for tname in TIER_ORDER_V11:
        if tname not in tiers:
            raise ValueError(f"协议缺失必要层级定义: {tname}")

    base_thetas = [float(tiers[t]["theta_ref_base_rad"]) for t in TIER_ORDER_V11]
    wrist_thetas = [float(tiers[t]["theta_ref_wrist_rad"]) for t in TIER_ORDER_V11]
    if not all(a > b > 0.0 for a, b in zip(base_thetas, base_thetas[1:])):
        raise ValueError(f"层级主轴扭转角未满足 T1>T2>T3>T4 严格单调: {base_thetas}")
    if not all(a > b > 0.0 for a, b in zip(wrist_thetas, wrist_thetas[1:])):
        raise ValueError(f"层级腕部扭转角未满足 T1>T2>T3>T4 严格单调: {wrist_thetas}")

    params = protocol.get("parameters", {})
    forbidden = [k for k in params if any(tok in k.lower() for tok in ("matern", "inducing_knots", "base_lengths"))]
    if forbidden:
        raise ValueError(f"GER-v11 协议严禁包含 Matérn 参数键: {forbidden}")

    required_params = (
        "g_truncation",
        "g_joint_mastering_taper",
        "g_link_tol_mm_per_sqrt_m",
        "g_link_tilt_rad",
        "g_tool_pos_base_mm",
        "g_tool_rot_rad",
        "g_base_pos_base_mm",
        "g_base_lever_pos_mm",
        "g_extrinsic_mult_range",
        "g_factory_home_mastering_prob",
        "e_payload_com_scale_ref_reach_m",
        "e_payload_com_scale_clip",
        "e_payload_com_base_m",
        "e_torque_reference_percentile",
        "e_reducer_sizing_min_ratios",
        "e_offaxis_moment_anchor",
        "e_installation_common_log_half_width",
        "e_joint_log_half_width",
        "e_offaxis_bearing_compliance_ratio",
        "e_preload_torque_fraction",
        "r_harmonic_orders",
        "r_harmonic_energy_share",
        "r_tier_harmonic_weights",
        "r_spatial_families",
        "r_wave_families",
        "r_tier_spatial_probs",
        "r_tier_wave_probs",
        "r_bspline_interior_knots",
        "r_bspline_cross_energy_share",
        "r_wendland_num_centers",
        "r_wendland_radius_range",
        "r_c1_rough_interior_knots",
        "r_cartesian_bspline_energy_share",
        "r_tooth_asym_max",
        "r_tooth_crest_max",
        "r_tooth_envelope_amp",
        "r_clip_kappa_range",
        "r_amfm_phase_depth",
        "r_hysteresis_base_share",
        "r_hysteresis_zero_torque_boost",
        "r_hysteresis_torque_power",
        "r_subspace_sampling_ratio",
        "r_subspace_span_range",
        "r_torque_play_modulation",
        "r_joint_repeatability_taper",
        "r_tracker_stand_clearance_rule_m",
        "r_tracker_ifm_radial_mm",
        "r_tracker_ang_base_mm",
        "r_tracker_ang_ppm_mm_per_m",
        "r_tracker_tmac_rot_rad",
        "r_output_encoder_noise_rad",
    )
    missing = [k for k in required_params if k not in params]
    if missing:
        raise ValueError(f"协议 parameters 缺失必要键: {missing}")

    if list(params["r_harmonic_orders"]) != [1, 2, 3, 4]:
        raise ValueError(f"GER-v11 必须覆盖 1x-4x 谐波阶次，实际为 {params['r_harmonic_orders']}")
    if tuple(params["r_spatial_families"]) != SPATIAL_FAMILIES_V11:
        raise ValueError(f"GER-v11 空间残差族定义不匹配: {params['r_spatial_families']}")
    if tuple(params["r_wave_families"]) != WAVE_FAMILIES_V11:
        raise ValueError(f"GER-v11 周期波族定义不匹配: {params['r_wave_families']}")
    if not (0.0 < float(params["r_subspace_sampling_ratio"]) < 1.0):
        raise ValueError(f"r_subspace_sampling_ratio 越界: {params['r_subspace_sampling_ratio']}")
    s_lo, s_hi = params["r_subspace_span_range"]
    if not (0.20 <= float(s_lo) < float(s_hi) <= 0.85):
        raise ValueError(f"r_subspace_span_range 越界: {params['r_subspace_span_range']}")
    if float(params["r_hysteresis_base_share"]) <= 0.0 or float(params["r_hysteresis_zero_torque_boost"]) <= 0.0:
        raise ValueError("静态背隙迟滞参数必须严格为正")
    if float(params["r_output_encoder_noise_rad"]) <= 0.0:
        raise ValueError(f"r_output_encoder_noise_rad 必须严格为正，实际为 {params['r_output_encoder_noise_rad']}")

    for tname in TIER_ORDER_V11:
        hw = params["r_tier_harmonic_weights"].get(tname, [])
        if len(hw) != 4 or any(float(x) <= 0.0 for x in hw):
            raise ValueError(f"层级 {tname} 的 1x-4x 谐波权重非法: {hw}")
        sp_p = params["r_tier_spatial_probs"].get(tname, [])
        wv_p = params["r_tier_wave_probs"].get(tname, [])
        if len(sp_p) != 4 or abs(sum(sp_p) - 1.0) > 1e-6 or len(wv_p) != 4 or abs(sum(wv_p) - 1.0) > 1e-6:
            raise ValueError(f"层级 {tname} 的空间/波形族概率分布未归一化")

    profiles = protocol.get("robot_profiles", {})
    if len(profiles) != int(protocol.get("representatives", 65)):
        raise ValueError(f"robot_profiles 数量 ({len(profiles)}) 与 representatives 不一致")

    for model_name, prof in profiles.items():
        if prof["tier"] not in tiers:
            raise ValueError(f"机型 {model_name} 引用了未定义层级 {prof['tier']!r}")
        r_lo, r_hi = prof["tracker_radius_m"]
        if r_lo < float(prof["workspace_max_xy_m"]) + 0.99 or r_hi <= r_lo:
            raise ValueError(f"机型 {model_name} 外部跟踪仪安全半径越界: {prof['tracker_radius_m']}")
        if not (0.40 <= float(prof["extrinsic_scale"]) <= 1.0):
            raise ValueError(f"机型 {model_name} extrinsic_scale 越界: {prof['extrinsic_scale']}")


def load_v11_protocol(
    protocol_path: Path | str = DEFAULT_V11_PROTOCOL_PATH,
) -> tuple[dict, dict[str, TierSpecV11], dict[str, RobotProfileV11]]:
    """读取并校验 GER-v11 JSON 参数协议，返回原始字典、层级规格表与机型画像表。"""
    path = Path(protocol_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    validate_v11_protocol(raw)

    tiers: dict[str, TierSpecV11] = {}
    for tname, td in raw["tiers"].items():
        tiers[tname] = TierSpecV11(
            name=tname,
            mastering_zero_mrad=float(td["mastering_zero_mrad"]),
            theta_ref_base_rad=float(td["theta_ref_base_rad"]),
            theta_ref_wrist_rad=float(td["theta_ref_wrist_rad"]),
            lost_motion_base_rad=float(td["lost_motion_base_rad"]),
            lost_motion_wrist_rad=float(td["lost_motion_wrist_rad"]),
            joint_residual_mrad=float(td["joint_residual_mrad"]),
        )

    profiles: dict[str, RobotProfileV11] = {}
    for mname, pd in raw["robot_profiles"].items():
        profiles[mname] = RobotProfileV11(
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


def payload_com_schedule_v11(reach_m: float, params: dict) -> np.ndarray:
    """按 V11 协议显式计算臂展自适应的 8 档法兰负载质心偏移序列，形状 (8, 3)，单位 m。"""
    ref_reach = float(params["e_payload_com_scale_ref_reach_m"])
    s_lo, s_hi = params["e_payload_com_scale_clip"]
    scale = float(np.clip(float(reach_m) / ref_reach, float(s_lo), float(s_hi)))
    base = params["e_payload_com_base_m"]
    coaxial = np.asarray(base["coaxial"], dtype=np.float64) * scale
    ecc_x = np.asarray(base["eccentric_x"], dtype=np.float64) * scale
    ecc_yz = np.asarray(base["eccentric_yz"], dtype=np.float64) * scale
    return np.vstack([np.repeat(coaxial[None, :], 6, axis=0), ecc_x[None, :], ecc_yz[None, :]])
