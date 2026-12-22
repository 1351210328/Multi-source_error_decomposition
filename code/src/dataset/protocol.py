"""GER-v10 参数协议加载、结构校验与显式负载质心偏移调度模块。

严格遵循 V10 单一真实来源（Single Source of Truth）原则：
所有层级参数、全局物理参数与 65 款机型画像均直接从
`code/configs/generation_parameter_protocol.v10.json` 读取，不依赖旧版代码中的隐藏常量。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
DEFAULT_V10_PROTOCOL_PATH = CODE_ROOT / "configs" / "generation_parameter_protocol.v10.json"

TIER_ORDER_V10 = (
    "tier1_harmonic_cobot",
    "tier2_compact_industrial",
    "tier3_medium_hybrid_rv",
    "tier4_heavy_all_rv",
)


@dataclass(frozen=True)
class TierSpecV10:
    """单个机械架构层级的物理参数规格。"""

    name: str
    mastering_zero_mrad: float
    theta_ref_base_rad: float
    theta_ref_wrist_rad: float
    lost_motion_base_rad: float
    lost_motion_wrist_rad: float
    joint_residual_mrad: float


@dataclass(frozen=True)
class RobotProfileV10:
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


def validate_v10_protocol(protocol: dict) -> None:
    """校验 GER-v10 参数协议的结构完整性、单调性与物理安全边界。"""
    if protocol.get("architecture") != "GER-v10":
        raise ValueError(f"预期协议架构为 GER-v10，实际为 {protocol.get('architecture')!r}")

    tiers = protocol.get("tiers", {})
    for tname in TIER_ORDER_V10:
        if tname not in tiers:
            raise ValueError(f"协议缺失必要层级定义: {tname}")

    # 校验 T1 -> T4 特征扭转角严格单调变硬
    base_thetas = [float(tiers[t]["theta_ref_base_rad"]) for t in TIER_ORDER_V10]
    wrist_thetas = [float(tiers[t]["theta_ref_wrist_rad"]) for t in TIER_ORDER_V10]
    if not all(a > b > 0.0 for a, b in zip(base_thetas, base_thetas[1:])):
        raise ValueError(f"层级主轴扭转角未满足 T1>T2>T3>T4 严格单调: {base_thetas}")
    if not all(a > b > 0.0 for a, b in zip(wrist_thetas, wrist_thetas[1:])):
        raise ValueError(f"层级腕部扭转角未满足 T1>T2>T3>T4 严格单调: {wrist_thetas}")

    params = protocol.get("parameters", {})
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
        "r_num_inducing_knots",
        "r_harmonic_orders",
        "r_harmonic_amplitude_std",
        "r_harmonic_energy_share",
        "r_mean_base_lengths",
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

    if list(params["r_harmonic_orders"]) != [1, 2]:
        raise ValueError(f"GER-v10 仅允许输出轴 1x/2x 谐波，实际为 {params['r_harmonic_orders']}")
    if float(params["r_output_encoder_noise_rad"]) <= 0.0:
        raise ValueError(f"r_output_encoder_noise_rad 必须严格为正，实际为 {params['r_output_encoder_noise_rad']}")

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


def load_v10_protocol(
    protocol_path: Path | str = DEFAULT_V10_PROTOCOL_PATH,
) -> tuple[dict, dict[str, TierSpecV10], dict[str, RobotProfileV10]]:
    """读取并校验 GER-v10 JSON 参数协议，返回原始字典、层级规格表与机型画像表。"""
    path = Path(protocol_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    validate_v10_protocol(raw)

    tiers: dict[str, TierSpecV10] = {}
    for tname, td in raw["tiers"].items():
        tiers[tname] = TierSpecV10(
            name=tname,
            mastering_zero_mrad=float(td["mastering_zero_mrad"]),
            theta_ref_base_rad=float(td["theta_ref_base_rad"]),
            theta_ref_wrist_rad=float(td["theta_ref_wrist_rad"]),
            lost_motion_base_rad=float(td["lost_motion_base_rad"]),
            lost_motion_wrist_rad=float(td["lost_motion_wrist_rad"]),
            joint_residual_mrad=float(td["joint_residual_mrad"]),
        )

    profiles: dict[str, RobotProfileV10] = {}
    for mname, pd in raw["robot_profiles"].items():
        profiles[mname] = RobotProfileV10(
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


def payload_com_schedule_v10(reach_m: float, params: dict) -> np.ndarray:
    """按 V10 协议显式计算臂展自适应的 8 档法兰负载质心偏移序列，形状 (8, 3)，单位 m。

    前 6 档采用同轴负载质心，第 7 档为 X 向偏心，第 8 档（索引 7）为 YZ 复合最大偏心。
    """
    ref_reach = float(params["e_payload_com_scale_ref_reach_m"])
    s_lo, s_hi = params["e_payload_com_scale_clip"]
    scale = float(np.clip(float(reach_m) / ref_reach, float(s_lo), float(s_hi)))
    base = params["e_payload_com_base_m"]
    coaxial = np.asarray(base["coaxial"], dtype=np.float64) * scale
    ecc_x = np.asarray(base["eccentric_x"], dtype=np.float64) * scale
    ecc_yz = np.asarray(base["eccentric_yz"], dtype=np.float64) * scale
    return np.vstack([np.repeat(coaxial[None, :], 6, axis=0), ecc_x[None, :], ecc_yz[None, :]])
