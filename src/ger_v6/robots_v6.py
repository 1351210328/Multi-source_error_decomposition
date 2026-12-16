"""全部 65 款机器人的权威四层级机械架构与 ISO-9283 重复定位精度参数表。

文献与工程样本数据溯源：
- 第 4 层级（重型全 RV 减速器铸铁工业机械臂）：
  Dumas, Caro, Garnier & Furet (2011), RCIM 27(4): 881-888（KUKA KR240-2 关节刚度
  k1..k6 ~ 0.36e6 - 1.41e6+ Nm/rad）；Nabtesco RV-160E..500E 摆线针轮减速器产品样本
  （扭转刚度 400 - 3000+ Nm/arcmin，空程 < 1.0 arcmin）。
- 第 3 层级（中型基座 RV + 紧凑腕部混合传动工业机械臂）：
  Nubiola & Bonev (2013), RCIM 29(1): 236-245（ABB IRB 1600 激光跟踪仪标定）；
  Klimchik et al. (2014), MMT 79: 1-28；Nabtesco RV-40E..125E 产品样本。
- 第 2 层级（紧凑型高速铸铝工业机械臂）：
  FANUC LR Mate 200iD / ER-4iA 与 Yaskawa Motoman GP/NEX 技术规格书；Harmonic Drive CSG/CSF
  高转矩工业谐波减速器产品样本。
- 第 1 层级（轻量化模块化谐波传动协作机械臂）：
  Harmonic Drive AG HFUS-2SH / CSD-2UH 产品样本（分段柔轮扭转刚度，
  预紧空程 < 0.3 arcmin）以及 Universal Robots UR3e-UR30 / FANUC CRX / UFACTORY /
  Addverb Syncro 空心管连杆协作臂柔顺性与 ISO 9283 重复定位精度技术规范。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TierSpec:
    name: str
    description: str
    dref_base_rad: float          # J1-J3 在额定静载力矩包络下的特征扭转角
    dref_wrist_rad: float         # J4-J6 在额定静载力矩包络下的特征扭转角
    reference_reach_m: float      # 用于温和细长比因子 (L / L_tier)^0.25 的层级名义臂展
    lost_motion_base_rad: float   # J1-J3 的半空程死区宽度 delta_lm (rad)
    lost_motion_wrist_rad: float  # J4-J6 的半空程死区宽度 delta_lm (rad)
    mastering_zero_mrad: float    # 臂展阻尼修正前的出厂零位标定角度标准差 (mrad)


TIERS: dict[str, TierSpec] = {
    "tier1_harmonic_cobot": TierSpec(
        name="tier1_harmonic_cobot",
        description="All-axis Harmonic Drive strain-wave reducers with thin-walled hollow aluminum links",
        dref_base_rad=0.00165,
        dref_wrist_rad=0.00230,
        reference_reach_m=1.00,
        lost_motion_base_rad=0.000035,   # 约 0.12 arcmin（预紧谐波齿轮）
        lost_motion_wrist_rad=0.000045,  # 约 0.15 arcmin
        mastering_zero_mrad=0.72,        # 模块化环抱夹紧式协作臂关节零位标定（约 0.041 deg）
    ),
    "tier2_compact_industrial": TierSpec(
        name="tier2_compact_industrial",
        description="Compact rigid cast-aluminum industrial arms with industrial harmonic/small cycloidal drives",
        dref_base_rad=0.00085,
        dref_wrist_rad=0.00130,
        reference_reach_m=0.95,
        lost_motion_base_rad=0.000050,   # 约 0.17 arcmin
        lost_motion_wrist_rad=0.000065,  # 约 0.22 arcmin
        mastering_zero_mrad=0.52,        # 精密定位销/刻线零位标定（约 0.030 deg）
    ),
    "tier3_medium_hybrid_rv": TierSpec(
        name="tier3_medium_hybrid_rv",
        description="Cast industrial arms with Nabtesco RV cycloidal base (J1-J3) and compact wrist drives (J4-J6)",
        dref_base_rad=0.00060,
        dref_wrist_rad=0.00105,
        reference_reach_m=2.00,
        lost_motion_base_rad=0.000075,   # 约 0.26 arcmin 半宽（总空程 < 0.6 arcmin）
        lost_motion_wrist_rad=0.000095,  # 约 0.33 arcmin
        mastering_zero_mrad=0.44,        # 夹具/千分表零位标定的中型工业臂（约 0.025 deg）
    ),
    "tier4_heavy_all_rv": TierSpec(
        name="tier4_heavy_all_rv",
        description="Heavy foundry cast-iron box-section arms with high-rigidity Nabtesco RV-C/E reducers on all axes",
        dref_base_rad=0.00042,
        dref_wrist_rad=0.00072,
        reference_reach_m=3.00,
        lost_motion_base_rad=0.000090,   # 约 0.31 arcmin 半宽（总空程 < 0.8 arcmin）
        lost_motion_wrist_rad=0.000110,  # 约 0.38 arcmin
        mastering_zero_mrad=0.36,        # EMT/电子测头零位标定的重型工业臂（约 0.021 deg）
    ),
}


@dataclass(frozen=True)
class RobotPhysicalProfile:
    model: str
    tier: str
    iso9283_repeatability_mm: float  # 厂商技术规格书中的 ISO 9283 重复定位精度 +/- RP_l (mm)


# split_manifest_v531 / v6 中全部 65 款冻结代表机型的完整显式映射表。
ROBOT_PROFILES: dict[str, RobotPhysicalProfile] = {
    # --- Addverb（模块化谐波传动协作机械臂）---
    "Syncro 5": RobotPhysicalProfile("Syncro 5", "tier1_harmonic_cobot", 0.03),
    "Syncro 10": RobotPhysicalProfile("Syncro 10", "tier1_harmonic_cobot", 0.05),

    # --- UFACTORY（桌面级谐波传动协作机械臂）---
    "Lite 6": RobotPhysicalProfile("Lite 6", "tier1_harmonic_cobot", 0.05),
    "UFACTORY 850": RobotPhysicalProfile("UFACTORY 850", "tier1_harmonic_cobot", 0.05),

    # --- Universal Robots（CB3 与 e 系列谐波传动协作机械臂）---
    "UR3": RobotPhysicalProfile("UR3", "tier1_harmonic_cobot", 0.03),
    "UR3e": RobotPhysicalProfile("UR3e", "tier1_harmonic_cobot", 0.03),
    "UR5": RobotPhysicalProfile("UR5", "tier1_harmonic_cobot", 0.03),
    "UR5e": RobotPhysicalProfile("UR5e", "tier1_harmonic_cobot", 0.03),
    "UR10e": RobotPhysicalProfile("UR10e", "tier1_harmonic_cobot", 0.05),
    "UR16e": RobotPhysicalProfile("UR16e", "tier1_harmonic_cobot", 0.05),
    "UR20": RobotPhysicalProfile("UR20", "tier1_harmonic_cobot", 0.08),
    "UR30": RobotPhysicalProfile("UR30", "tier1_harmonic_cobot", 0.08),

    # --- FANUC CRX 协作系列（空心管连杆谐波传动协作机械臂）---
    "CRX-5iA": RobotPhysicalProfile("CRX-5iA", "tier1_harmonic_cobot", 0.03),
    "CRX-10iA": RobotPhysicalProfile("CRX-10iA", "tier1_harmonic_cobot", 0.04),
    "CRX-10iA/L": RobotPhysicalProfile("CRX-10iA/L", "tier1_harmonic_cobot", 0.04),
    "CRX-10iA/L Paint": RobotPhysicalProfile("CRX-10iA/L Paint", "tier1_harmonic_cobot", 0.05),
    "CRX-30iA": RobotPhysicalProfile("CRX-30iA", "tier1_harmonic_cobot", 0.05),

    # --- FANUC 重型力控铸造协作机械臂（261 kg 基座 RV 铸造臂）---
    "CR/50F-16B": RobotPhysicalProfile("CR/50F-16B", "tier3_medium_hybrid_rv", 0.05),

    # --- FANUC 小型/紧凑型高速工业系列 ---
    "ER-4iA": RobotPhysicalProfile("ER-4iA", "tier2_compact_industrial", 0.015),
    "LR Mate 200iD": RobotPhysicalProfile("LR Mate 200iD", "tier2_compact_industrial", 0.02),
    "LR Mate 200iD/7C": RobotPhysicalProfile("LR Mate 200iD/7C", "tier2_compact_industrial", 0.02),
    "LR Mate 200iD/7L": RobotPhysicalProfile("LR Mate 200iD/7L", "tier2_compact_industrial", 0.025),
    "LR Mate 200iD/7LC": RobotPhysicalProfile("LR Mate 200iD/7LC", "tier2_compact_industrial", 0.025),
    "LR Mate/10-11A": RobotPhysicalProfile("LR Mate/10-11A", "tier2_compact_industrial", 0.025),
    "LR Mate/10-11A Food/Clean": RobotPhysicalProfile("LR Mate/10-11A Food/Clean", "tier2_compact_industrial", 0.025),

    # --- Yaskawa 紧凑型工业机械臂 ---
    "NEX4": RobotPhysicalProfile("NEX4", "tier2_compact_industrial", 0.02),
    "NEX7": RobotPhysicalProfile("NEX7", "tier2_compact_industrial", 0.025),
    "NEX10": RobotPhysicalProfile("NEX10", "tier2_compact_industrial", 0.03),

    # --- FANUC 与 Yaskawa 中型混合 RV 传动工业系列 ---
    "LR Mate/25-19A": RobotPhysicalProfile("LR Mate/25-19A", "tier3_medium_hybrid_rv", 0.04),
    "LR Mate/25-19A Food/Clean": RobotPhysicalProfile("LR Mate/25-19A Food/Clean", "tier3_medium_hybrid_rv", 0.04),
    "LR Mate/35-14A": RobotPhysicalProfile("LR Mate/35-14A", "tier3_medium_hybrid_rv", 0.04),
    "M-10/8-20D": RobotPhysicalProfile("M-10/8-20D", "tier3_medium_hybrid_rv", 0.04),
    "M-10/10-16D": RobotPhysicalProfile("M-10/10-16D", "tier3_medium_hybrid_rv", 0.035),
    "M-10/12-14D": RobotPhysicalProfile("M-10/12-14D", "tier3_medium_hybrid_rv", 0.035),
    "M-10/16-11D": RobotPhysicalProfile("M-10/16-11D", "tier3_medium_hybrid_rv", 0.03),
    "M-20/12-23D": RobotPhysicalProfile("M-20/12-23D", "tier3_medium_hybrid_rv", 0.045),
    "M-20/25-18D": RobotPhysicalProfile("M-20/25-18D", "tier3_medium_hybrid_rv", 0.04),
    "M-710iC/12L": RobotPhysicalProfile("M-710iC/12L", "tier3_medium_hybrid_rv", 0.07),
    "M-710iC/20L": RobotPhysicalProfile("M-710iC/20L", "tier3_medium_hybrid_rv", 0.065),
    "M-710iC/20M": RobotPhysicalProfile("M-710iC/20M", "tier3_medium_hybrid_rv", 0.06),
    "M-710iC/45M": RobotPhysicalProfile("M-710iC/45M", "tier3_medium_hybrid_rv", 0.06),
    "M-710iC/50": RobotPhysicalProfile("M-710iC/50", "tier3_medium_hybrid_rv", 0.06),
    "M-710iC/50E": RobotPhysicalProfile("M-710iC/50E", "tier3_medium_hybrid_rv", 0.06),
    "M-710iC/50S": RobotPhysicalProfile("M-710iC/50S", "tier3_medium_hybrid_rv", 0.05),
    "M-710iD/70": RobotPhysicalProfile("M-710iD/70", "tier3_medium_hybrid_rv", 0.06),
    "NEX20": RobotPhysicalProfile("NEX20", "tier3_medium_hybrid_rv", 0.04),
    "NEX35": RobotPhysicalProfile("NEX35", "tier3_medium_hybrid_rv", 0.05),
    "NHC12": RobotPhysicalProfile("NHC12", "tier3_medium_hybrid_rv", 0.04),

    # --- 重型与超重型全 RV 减速器铸铁工业系列 ---
    "M-800/60-20B": RobotPhysicalProfile("M-800/60-20B", "tier4_heavy_all_rv", 0.05),
    "R-1000iA/80F": RobotPhysicalProfile("R-1000iA/80F", "tier4_heavy_all_rv", 0.06),
    "R-1000iA/130F": RobotPhysicalProfile("R-1000iA/130F", "tier4_heavy_all_rv", 0.06),
    "R-2000iC/100P": RobotPhysicalProfile("R-2000iC/100P", "tier4_heavy_all_rv", 0.09),
    "R-2000iC/125L": RobotPhysicalProfile("R-2000iC/125L", "tier4_heavy_all_rv", 0.08),
    "R-2000iC/165F": RobotPhysicalProfile("R-2000iC/165F", "tier4_heavy_all_rv", 0.08),
    "R-2000iC/165R": RobotPhysicalProfile("R-2000iC/165R", "tier4_heavy_all_rv", 0.085),
    "R-2000iC/190S": RobotPhysicalProfile("R-2000iC/190S", "tier4_heavy_all_rv", 0.07),
    "R-2000iC/210L": RobotPhysicalProfile("R-2000iC/210L", "tier4_heavy_all_rv", 0.085),
    "R-2000iC/210WE": RobotPhysicalProfile("R-2000iC/210WE", "tier4_heavy_all_rv", 0.08),
    "R-2000iC/270F": RobotPhysicalProfile("R-2000iC/270F", "tier4_heavy_all_rv", 0.08),
    "R-2000iC/270R": RobotPhysicalProfile("R-2000iC/270R", "tier4_heavy_all_rv", 0.09),
    "R-2000iD/100FH": RobotPhysicalProfile("R-2000iD/100FH", "tier4_heavy_all_rv", 0.08),
    "N-220-2.7": RobotPhysicalProfile("N-220-2.7", "tier4_heavy_all_rv", 0.08),
    "M-950/500F-28A": RobotPhysicalProfile("M-950/500F-28A", "tier4_heavy_all_rv", 0.10),
    "M-1000/550F-46A": RobotPhysicalProfile("M-1000/550F-46A", "tier4_heavy_all_rv", 0.14),
    "M-1000/1000F-33A": RobotPhysicalProfile("M-1000/1000F-33A", "tier4_heavy_all_rv", 0.12),
}


def get_profile(model_name: str) -> tuple[RobotPhysicalProfile, TierSpec]:
    if model_name not in ROBOT_PROFILES:
        raise KeyError(f"Unregistered robot model in GER-v6 physical profile table: {model_name!r}")
    prof = ROBOT_PROFILES[model_name]
    return prof, TIERS[prof.tier]
