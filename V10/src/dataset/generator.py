"""GER-v10 统一物理因果多源位姿误差数据集生成器、审计器与先导尺度门禁。

严格实现 `V10/docs/02_虚拟数据集生成方案与参数理论依据.md` 与
`V10/configs/generation_parameter_protocol.v10.json` 定义的全部物理机理：
1. 来源 G(q)：内外参解耦 48-DoF 刚体几何误差 + 亚米级台面工装外参系数 + 1g 重力调零耦合（严格与负载无关）。
2. 来源 E(q, w)：固定 4,096 点 Sobol 硬件额定容量锚定（主轴驱动力矩 tau_ref + 关节截面三维弯矩 M_3D,ref）的
   18-DoF 非线性平滑预紧空程静力柔顺模型，负载质心偏移完全由 V10 协议显式生成。
3. 来源 R(q, w)：单位方差 1x/2x 减速器轴系谐波 + 6D 关节空间 Matérn-5/2 非刚体场（严格与负载无关），
   叠加 ISO 9283 精确三维 chi_3 重复性（带载力矩过零死区放大）与按型号专属安全架站的外部激光跟踪仪协方差；
   落盘 `R_chol` 统一存储跨 8 档负载均方协方差的 (400, 6, 6) 下三角 Cholesky 因子。
4. 全链路纯因果无投影合成 + 机器精度 SE(3)/3D Shapley 闭合核验 + 先导分片尺度对齐门禁（Pilot Gate）。
"""
from __future__ import annotations

import os
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
from scipy.stats import qmc

V10_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = V10_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
for _sub in ("geu_v5_3_1", "geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(PROJECT_ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asset_catalog import compile_chain  # noqa: E402
from field_cases import models as load_frozen_models  # noqa: E402
from geometry import geometry_scales  # noqa: E402
from geu_v5.installation import (  # noqa: E402
    MODES,
    TOOL_FIXTURE_COM_M,
    TOOL_FIXTURE_KG,
)
from geu_v5.mass import aggregate_mass, flange_point, inspect_mass, require_complete_mass  # noqa: E402
from geu_v5.physics import chart_exp  # noqa: E402
from geu_v5.sampling import generate as sample_configuration_grid  # noqa: E402
from payload_supplement import candidate_rating  # noqa: E402

from src.ger_v6.episodes_v6 import (  # noqa: E402
    InstallationEpisodeBuilderV6,
    compose_v6,
    recover_v6,
)
from src.ger_v6.generator_v6 import (  # noqa: E402
    digest_file,
    read_json,
    write_json_atomic,
    write_npz_exclusive,
)
from src.ger_v6.geometry_v6 import (  # noqa: E402
    GeometricPerturbationV6,
    characteristic_reach,
    sample_z48,
)
from src.ger_v6.r_field_v6 import tcp_jacobian_and_chart_map  # noqa: E402
from src.ger_v8.protocol_and_generator import (  # noqa: E402
    ContinuousMatern52Field,
    ElasticSpecV8,
    _build_ortho_axes,
    _chain_frames_with_tilt,
    _full_gravity_moments_3d,
    deform_v8,
    evaluate_four_states_v8,
)

from V10.src.dataset.protocol import (  # noqa: E402
    DEFAULT_V10_PROTOCOL_PATH,
    RobotProfileV10,
    TIER_ORDER_V10,
    TierSpecV10,
    load_v10_protocol,
    payload_com_schedule_v10,
)

# ISO 9283 三维各向同性高斯重复性换算常数：sqrt(3) / (sqrt(8/pi) + 3*sqrt(3 - 8/pi)) ≈ 0.4790
ISO9283_CHI3_RMS_FACTOR = float(
    np.sqrt(3.0) / (np.sqrt(8.0 / np.pi) + 3.0 * np.sqrt(3.0 - 8.0 / np.pi))
)

# 固定 4,096 点确定性置乱 Sobol 网格种子（保证同款机型 200 台实例共享严格一致的硬件容量锚点）
SOBOL_HARDWARE_ANCHOR_SEED = 202610
SOBOL_HARDWARE_ANCHOR_POW2 = 12  # 2^12 = 4096


def installation_seed_v10(namespace: str, signature: str, slot: int, purpose: str) -> int:
    """为指定安装分片与子流程生成跨平台确定性 64 位随机种子。"""
    raw = f"ger-v10.0|{namespace}|{signature}|{int(slot)}|{purpose}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _substream_seed_v10(global_seed: int, signature: str, slot: int, tag: str) -> int:
    """为 R 场各独立随机分量生成互不相关的 128 位子流种子。"""
    payload = json.dumps(
        ["ger-v10.0", "R-causal", int(global_seed), str(signature), int(slot), str(tag)],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:16], "big")


@dataclass(frozen=True)
class RobotHardwareAnchorV10:
    """单款冻结机型的静态硬件基准缓存（每个工作进程仅计算一次，避免 200 次重复求解）。"""

    model: str
    chain: dict
    mass: np.ndarray
    com: np.ndarray
    rating_kg: float
    limits: np.ndarray
    reach_m: float
    gauges_m: np.ndarray
    load_fractions: np.ndarray
    load_com_m: np.ndarray
    ortho_axes: np.ndarray
    tau_ref_nm: np.ndarray
    m3d_ref_nm: np.ndarray
    sigma_q_rep0_rad: np.ndarray
    nominal_offaxis_p95_mm: float


class RuntimeV10:
    """GER-v10 生成运行时上下文（管理冻结资产、协议、清单与每机型硬件容量锚点缓存）。"""

    def __init__(
        self,
        source_root: Path,
        protocol_path: Path,
        manifest_path: Path,
        q_reuse_dir: Path | None = None,
    ):
        self.source_root = Path(source_root)
        self.protocol_path = Path(protocol_path)
        self.manifest_path = Path(manifest_path)
        self.q_reuse_dir = Path(q_reuse_dir) if q_reuse_dir is not None else None

        self.protocol, self.tiers, self.profiles = load_v10_protocol(self.protocol_path)
        self.params = self.protocol["parameters"]
        self.recipe = self.protocol["recipe"]
        self.manifest = read_json(self.manifest_path)

        self.protocol_hash = digest_file(self.protocol_path)
        self.manifest_hash = digest_file(self.manifest_path)
        self.generator_hash = digest_file(Path(__file__).resolve())

        self.stages: dict[str, dict] = {}
        stage_file = self.source_root / "docs" / "geu_v5_1" / "stage_mass.jsonl"
        with stage_file.open(encoding="utf-8") as fh:
            for line in fh:
                item = json.loads(line)
                self.stages[item["path"]] = item

        frozen = {g["signature"]: (g, m) for g, m in load_frozen_models()}
        self.assets: dict[str, tuple[dict, dict]] = {}
        self.signatures: dict[str, str] = {}
        self.roles: dict[str, dict[int, str]] = {}
        self.slots: dict[str, list[int]] = {}

        for row in self.manifest["models"]:
            name = row["model"]
            sig = row["signature"]
            self.assets[name] = frozen[sig]
            self.signatures[name] = sig
            role_map: dict[int, str] = {}
            all_slots: list[int] = []
            for role, slist in row["installations_by_role"].items():
                for s in slist:
                    role_map[int(s)] = str(role)
                    all_slots.append(int(s))
            self.roles[name] = role_map
            self.slots[name] = sorted(all_slots)

        self._sobol_4096 = qmc.Sobol(
            d=6, scramble=True, seed=SOBOL_HARDWARE_ANCHOR_SEED
        ).random_base2(SOBOL_HARDWARE_ANCHOR_POW2)
        self._anchor_cache: dict[str, RobotHardwareAnchorV10] = {}

    def hardware_anchor(self, name: str) -> RobotHardwareAnchorV10:
        """获取或计算指定机型的确定性 4,096 点 Sobol 硬件容量与重复性基准缓存。"""
        cached = self._anchor_cache.get(name)
        if cached is not None:
            return cached

        group, asset = self.assets[name]
        prof = self.profiles[name]
        tspec = self.tiers[prof.tier]
        stage = self.stages[group["path"]]

        chain = compile_chain(asset)
        rows_m, terms = inspect_mass(asset, stage)
        require_complete_mass(rows_m, terms)
        tool = flange_point("v10-fixed-tool", TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M, chain["flange"])
        mass, com = aggregate_mass([*terms, tool])
        rating_kg = float(candidate_rating(asset, group, stage))
        limits = np.deg2rad(np.asarray(asset["audit"]["limits"], dtype=np.float64))
        reach_m = float(characteristic_reach(chain))
        gauges_m = np.asarray(geometry_scales(chain)["local_m"], dtype=np.float64)
        load_fractions = np.asarray(self.recipe["load_fractions_of_rated"], dtype=np.float64)
        load_com_m = payload_com_schedule_v10(reach_m, self.params)
        ortho_axes = _build_ortho_axes(chain["axes"])

        span = limits[:, 1] - limits[:, 0]
        q_4096 = limits[:, 0] + (0.012 + 0.976 * self._sobol_4096) * span

        # 在固定 4,096 点网格上计算 100% 铭牌额定负载（第 8 档最大偏心质心）的三维静重力矩包络
        b_f, d_f, _, o_f = _chain_frames_with_tilt(
            q_4096, None, chain["before"], chain["axes"], ortho_axes, chain["after"]
        )
        tcp_4096 = b_f[:, -1] @ chain["flange"]
        m3d_rated = _full_gravity_moments_3d(
            b_f[:, None], o_f[:, None], mass, com, tcp_4096[:, None],
            np.array([rating_kg], dtype=np.float64), load_com_m[7:8],
        )[:, 0]
        pct = float(self.params["e_torque_reference_percentile"])
        p95_drive = np.percentile(np.abs(np.einsum("nja,nja->nj", d_f, m3d_rated)), pct, axis=0)
        p95_3d = np.percentile(np.linalg.norm(m3d_rated, axis=-1), pct, axis=0)

        ratios = self.params["e_reducer_sizing_min_ratios"]
        tau_ref = p95_drive.copy()
        tau_ref[0] = max(p95_drive[0], float(ratios["j1_to_j2"]) * p95_drive[1])
        tau_ref[3] = max(p95_drive[3], float(ratios["j4_to_j5"]) * p95_drive[4])
        tau_ref[5] = max(p95_drive[5], float(ratios["j6_to_j5"]) * p95_drive[4])
        tau_ref = np.maximum(tau_ref, 1e-3)
        m3d_ref = np.maximum(p95_3d, tau_ref)

        # 基于工作空间平动雅可比均方根力臂与 ISO 9283 精确三维 chi_3 换算求关节基准角重复性
        rep_taper = np.asarray(self.params["r_joint_repeatability_taper"], dtype=np.float64)
        _, j_tcp_ref, _ = tcp_jacobian_and_chart_map(chain, q_4096[:512])
        jv_mm_ref = j_tcp_ref[:, :3, :]
        rms_lever_mm = float(np.sqrt(np.mean(np.sum((jv_mm_ref * rep_taper[None, None, :]) ** 2, axis=(1, 2)))))
        sigma_q_rep0 = (prof.iso9283_repeatability_mm * ISO9283_CHI3_RMS_FACTOR / max(rms_lever_mm, 1.0)) * rep_taper

        # 抽样名义刚度下的离轴倾覆位移 P95，用于审计与门禁核验
        theta_tier = np.array([tspec.theta_ref_base_rad] * 3 + [tspec.theta_ref_wrist_rad] * 3, dtype=np.float64)
        lm_nom = np.array([tspec.lost_motion_base_rad] * 3 + [tspec.lost_motion_wrist_rad] * 3, dtype=np.float64)
        k_nom = tau_ref / theta_tier
        k_struct_nom = m3d_ref / theta_tier
        tau0_nom = np.maximum(float(self.params["e_preload_torque_fraction"]) * tau_ref, 1e-4)
        oa_ratio = float(self.params["e_offaxis_bearing_compliance_ratio"])

        espec_nom = ElasticSpecV8(
            stiffness_nm_rad=k_nom,
            offaxis_compliance_rad_nm=np.broadcast_to((oa_ratio / k_struct_nom)[:, None], (6, 2)).copy(),
            ortho_axes_local=ortho_axes,
            lost_motion_rad=lm_nom,
            preload_torque_nm=tau0_nom,
            rated_torque_bound_nm=tau_ref,
            payload_masses_kg=load_fractions * rating_kg,
            payload_com_m=load_com_m,
        )
        espec_no_tilt = ElasticSpecV8(
            stiffness_nm_rad=k_nom,
            offaxis_compliance_rad_nm=np.zeros((6, 2), dtype=np.float64),
            ortho_axes_local=ortho_axes,
            lost_motion_rad=lm_nom,
            preload_torque_nm=tau0_nom,
            rated_torque_bound_nm=tau_ref,
            payload_masses_kg=load_fractions * rating_kg,
            payload_com_m=load_com_m,
        )
        q_oa_eval = q_4096[:64]
        t_drv, _, _, _ = deform_v8(q_oa_eval, chain, chain["before"], mass, com, espec_no_tilt, base=None)
        t_full, _, _, _ = deform_v8(q_oa_eval, chain, chain["before"], mass, com, espec_nom, base=None)
        oa_p95_mm = float(np.percentile(np.linalg.norm((t_full[..., :3, 3] - t_drv[..., :3, 3]) * 1000.0, axis=-1), 95))

        anchor = RobotHardwareAnchorV10(
            model=name,
            chain=chain,
            mass=mass,
            com=com,
            rating_kg=rating_kg,
            limits=limits,
            reach_m=reach_m,
            gauges_m=gauges_m,
            load_fractions=load_fractions,
            load_com_m=load_com_m,
            ortho_axes=ortho_axes,
            tau_ref_nm=tau_ref,
            m3d_ref_nm=m3d_ref,
            sigma_q_rep0_rad=sigma_q_rep0,
            nominal_offaxis_p95_mm=oa_p95_mm,
        )
        self._anchor_cache[name] = anchor
        return anchor


def build_elastic_spec_v10(
    anchor: RobotHardwareAnchorV10,
    tspec: TierSpecV10,
    params: dict,
    e_seed: int,
) -> tuple[ElasticSpecV8, dict]:
    """基于主轴力矩与三维结构弯矩双锚点构建 18-DoF 非线性静力柔顺参数。"""
    rng = np.random.default_rng(e_seed)
    theta_tier = np.array([tspec.theta_ref_base_rad] * 3 + [tspec.theta_ref_wrist_rad] * 3, dtype=np.float64)
    lm_nom = np.array([tspec.lost_motion_base_rad] * 3 + [tspec.lost_motion_wrist_rad] * 3, dtype=np.float64)

    w_common = float(params["e_installation_common_log_half_width"])
    w_joint = float(params["e_joint_log_half_width"])
    d_common = float(rng.uniform(-w_common, w_common))
    d_joint = rng.uniform(-w_joint, w_joint, size=6)
    exp_fac = np.exp(d_common + d_joint)

    k_j = (anchor.tau_ref_nm / theta_tier) * exp_fac
    k_struct_j = (anchor.m3d_ref_nm / theta_tier) * exp_fac
    oa_ratio = float(params["e_offaxis_bearing_compliance_ratio"])
    off_comp = (oa_ratio / k_struct_j[:, None]) * rng.uniform(0.75, 1.25, size=(6, 2))
    lm_j = lm_nom * np.exp(rng.uniform(-0.25, 0.25, size=6))
    tau0_j = np.maximum(float(params["e_preload_torque_fraction"]) * anchor.tau_ref_nm, 1e-4)

    espec = ElasticSpecV8(
        stiffness_nm_rad=k_j,
        offaxis_compliance_rad_nm=off_comp,
        ortho_axes_local=anchor.ortho_axes,
        lost_motion_rad=lm_j,
        preload_torque_nm=tau0_j,
        rated_torque_bound_nm=anchor.tau_ref_nm,
        payload_masses_kg=anchor.load_fractions * anchor.rating_kg,
        payload_com_m=anchor.load_com_m,
    )
    meta = {
        "common_log_offset": d_common,
        "stiffness_nm_rad": [round(float(x), 2) for x in k_j],
    }
    return espec, meta


def build_geometric_perturbation_v10(
    anchor: RobotHardwareAnchorV10,
    prof: RobotProfileV10,
    tspec: TierSpecV10,
    q_grid: np.ndarray,
    z48: np.ndarray,
    espec: ElasticSpecV8,
    params: dict,
    g_aux_seed: int,
) -> tuple[GeometricPerturbationV6, dict]:
    """构建内外参解耦的 48-DoF 刚体几何误差并耦合 1g 地球重力调零。"""
    rng = np.random.default_rng(g_aux_seed)
    m_lo, m_hi = params["g_extrinsic_mult_range"]
    mu_reg = float(np.exp(rng.uniform(np.log(float(m_lo)), np.log(float(m_hi)))))
    taper = np.asarray(params["g_joint_mastering_taper"], dtype=np.float64)
    s_ext = float(prof.extrinsic_scale)

    scales = np.empty(48, dtype=np.float64)
    # 1) 36 维本体内参公差（不受现场外参配准乘子影响）
    scales[0:6] = (tspec.mastering_zero_mrad * 1e-3) * taper
    c_link = float(params["g_link_tol_mm_per_sqrt_m"])
    b_tilt = float(params["g_link_tilt_rad"])
    for i in range(6):
        off = 6 + 5 * i
        scales[off:off + 3] = c_link * np.sqrt(max(float(anchor.gauges_m[i]), 0.08))
        scales[off + 3:off + 5] = b_tilt

    # 2) 12 维现场外参（工具纯旋转保持法兰定位销精密公差，不乘 mu_reg）
    scales[36:39] = mu_reg * s_ext * float(params["g_tool_pos_base_mm"])
    scales[39:42] = float(params["g_tool_rot_rad"])
    scales[42:45] = mu_reg * s_ext * float(params["g_base_pos_base_mm"])
    scales[45:48] = mu_reg * s_ext * (float(params["g_base_lever_pos_mm"]) * 1e-3) / max(anchor.reach_m, 0.45)

    phys = z48 * scales

    # 3) 地面 1g 重力调零耦合：50% 出厂零刻线邻域 / 50% 工作空间现场工装寻零
    if rng.random() < float(params["g_factory_home_mastering_prob"]):
        q_master = np.clip(np.zeros(6, dtype=np.float64), anchor.limits[:, 0] + 0.05, anchor.limits[:, 1] - 0.05)[None, :]
        master_mode = "factory_home"
    else:
        q_master = q_grid[int(rng.integers(len(q_grid))):][:1]
        master_mode = "workspace_fixture"

    _, d_ref_all, _, _ = deform_v8(q_master, anchor.chain, anchor.chain["before"], anchor.mass, anchor.com, espec, base=None)
    d_self_master = d_ref_all[0, 0]  # (6,) rad
    eta_master = float(rng.uniform(0.0, 1.0))

    dq0_coupled = phys[0:6] - eta_master * d_self_master
    margin_lo = (anchor.limits[:, 0] - 0.008) - q_grid.min(axis=0) + 1e-4
    margin_hi = (anchor.limits[:, 1] + 0.008) - q_grid.max(axis=0) - 1e-4
    dq0_safe = np.clip(dq0_coupled, margin_lo, margin_hi)
    phys[0:6] = dq0_safe

    before_p = anchor.chain["before"].copy()
    axes = np.asarray(anchor.chain["axes"], dtype=np.float64)
    for i in range(6):
        ortho_plane = np.eye(3, dtype=np.float64)[:, axes[i] == 0]
        off = 6 + 5 * i
        before_p[i] = before_p[i] @ chart_exp(np.r_[phys[off:off + 3], ortho_plane @ phys[off + 3:off + 5]])

    g_pert = GeometricPerturbationV6(
        delta_q0_rad=dq0_safe,
        before_perturbed=before_p,
        tool_offset=chart_exp(phys[36:42]),
        base_offset=chart_exp(phys[42:48]),
        physical_vector=phys,
        reach_m=anchor.reach_m,
    )
    meta = {
        "extrinsic_mult": mu_reg,
        "extrinsic_scale": s_ext,
        "mastering_mode": master_mode,
        "eta_gravity_mastering": eta_master,
        "d_self_master_mrad": [round(float(x * 1e3), 4) for x in d_self_master],
    }
    return g_pert, meta


class CausalRFieldV10:
    """GER-v10 纯因果非刚体系统残差场与按型号专属外部激光跟踪仪带载偶然噪声模型。"""

    def __init__(
        self,
        anchor: RobotHardwareAnchorV10,
        prof: RobotProfileV10,
        espec: ElasticSpecV8,
        params: dict,
        *,
        global_seed: int,
        signature: str,
        slot: int,
    ):
        self.anchor = anchor
        self.prof = prof
        self.espec = espec
        self.params = params
        self.signature = signature
        self.slot = int(slot)

        self.seed_eta = _substream_seed_v10(global_seed, signature, slot, "eta_q")
        self.seed_harm = _substream_seed_v10(global_seed, signature, slot, "harm_1x2x")
        self.seed_trk = _substream_seed_v10(global_seed, signature, slot, "tracker_stand")
        self.seed_draw = _substream_seed_v10(global_seed, signature, slot, "arrivals")

        n_knots = int(params["r_num_inducing_knots"])
        base_lens = np.asarray(params["r_mean_base_lengths"], dtype=np.float64)
        self.gp_eta = ContinuousMatern52Field.create(n_knots, 6, base_lens, self.seed_eta)

        # 保单位方差的 1x/2x 减速器输出轴周期谐波（振幅标准差为 1.0）
        rng_h = np.random.default_rng(self.seed_harm)
        self.harm_orders = tuple(int(h) for h in params["r_harmonic_orders"])
        amp_std = float(params["r_harmonic_amplitude_std"])
        self.harm_phases = rng_h.uniform(0.0, 2.0 * np.pi, size=(6, len(self.harm_orders)))
        self.harm_amps = rng_h.normal(0.0, amp_std, size=(6, len(self.harm_orders)))

        # 按机型工作空间包络专属架设的固定外部激光跟踪仪测站坐标
        rng_t = np.random.default_rng(self.seed_trk)
        r_stand = float(rng_t.uniform(*prof.tracker_radius_m))
        psi_stand = float(rng_t.uniform(0.0, 2.0 * np.pi))
        z_stand = float(rng_t.uniform(*prof.tracker_height_m))
        self.tracker_pos_m = np.array(
            [r_stand * np.cos(psi_stand), r_stand * np.sin(psi_stand), z_stand],
            dtype=np.float64,
        )
        self.tracker_radius_m = r_stand

    def _normalize_q(self, q_grid: np.ndarray) -> np.ndarray:
        span = self.anchor.limits[:, 1] - self.anchor.limits[:, 0]
        u_q = np.empty_like(q_grid, dtype=np.float64)
        for j, mode in enumerate(MODES):
            if mode == "periodic":
                u_q[:, j] = np.remainder(q_grid[:, j] / (2.0 * np.pi), 1.0)
            else:
                u_q[:, j] = (q_grid[:, j] - self.anchor.limits[j, 0]) / span[j]
        return u_q

    def sample_arrivals(
        self,
        q_grid: np.ndarray,
        num_loads: int,
        num_repeats: int,
    ) -> dict[str, np.ndarray | float | list[float]]:
        """采样系统残差均值 mu_R(q)、带载偶然噪声到达样本 R(q, l, k) 与 (N_q, 6, 6) 落盘 R_chol。"""
        n_q = len(q_grid)
        t00_single, j_tcp, m_map = tcp_jacobian_and_chart_map(self.anchor.chain, q_grid)
        p_tcp_m = t00_single[:, :3, 3]

        # 1) 纯因果系统残差均值场 mu_R(q)（6D 关节空间定义，严格与负载无关）
        u_q = self._normalize_q(q_grid)
        eta_q = self.gp_eta(u_q)  # (N_q, 6)
        harm_q = np.zeros((n_q, 6), dtype=np.float64)
        for hi, order in enumerate(self.harm_orders):
            harm_q += self.harm_amps[None, :, hi] * np.sin(order * q_grid + self.harm_phases[None, :, hi])

        rho_h = float(self.params["r_harmonic_energy_share"])
        taper = np.asarray(self.params["g_joint_mastering_taper"], dtype=np.float64)
        sigma_q_res = (self.prof.joint_residual_mrad * 1e-3) * taper
        dq_res = sigma_q_res[None, :] * (np.sqrt(1.0 - rho_h) * eta_q + np.sqrt(rho_h) * harm_q)
        r_mean = np.einsum("nij,nj->ni", m_map, np.einsum("nij,nj->ni", j_tcp, dq_res))  # (N_q, 6)

        # 2) 计算全部 8 档负载下的真实总关节静力矩，用于齿隙过零死区重复性放大
        b_f, d_f, _, o_f = _chain_frames_with_tilt(
            q_grid, None, self.anchor.chain["before"], self.anchor.chain["axes"],
            self.anchor.ortho_axes, self.anchor.chain["after"],
        )
        t00_all = np.repeat(t00_single[:, None], num_loads, axis=1)
        m3d_all = _full_gravity_moments_3d(
            np.broadcast_to(b_f[:, None], (n_q, num_loads, 6, 4, 4)),
            np.broadcast_to(o_f[:, None], (n_q, num_loads, 6, 3)),
            self.anchor.mass,
            self.anchor.com,
            t00_all,
            self.espec.payload_masses_kg,
            self.espec.payload_com_m,
        )
        tau_all = np.einsum("nja,nlja->nlj", d_f, m3d_all)  # (N_q, N_l, 6)
        sech2 = 1.0 / np.square(np.cosh(np.clip(tau_all / self.espec.preload_torque_nm[None, None, :], -15.0, 15.0)))
        gamma_play = float(self.params["r_torque_play_modulation"])
        sig_q_rep2 = (self.anchor.sigma_q_rep0_rad[None, None, :] ** 2) * (1.0 + gamma_play * sech2)

        # 3) 外部激光跟踪仪球坐标计量协方差（Leica AT960 + T-MAC）
        min_xy_clear = float(self.tracker_radius_m - np.linalg.norm(p_tcp_m[:, :2], axis=-1).max())
        v_vec = p_tcp_m - self.tracker_pos_m[None, :]
        d_trk = np.linalg.norm(v_vec, axis=-1)
        min_3d_dist = float(d_trk.min())
        if min_3d_dist < 0.90:
            raise ValueError(f"外部激光跟踪仪与 {self.anchor.model} 工作空间距离过近: {min_3d_dist:.3f} m")

        v_hat = v_vec / np.maximum(d_trk[:, None], 1e-6)
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]
        vvT = np.einsum("ni,nj->nij", v_hat, v_hat)
        sig_ifm = float(self.params["r_tracker_ifm_radial_mm"])
        sig_ang = float(self.params["r_tracker_ang_base_mm"]) + float(self.params["r_tracker_ang_ppm_mm_per_m"]) * d_trk
        sig_tmac = float(self.params["r_tracker_tmac_rot_rad"])
        cov_trk_pos = (sig_ifm ** 2) * vvT + (sig_ang ** 2)[:, None, None] * (eye3 - vvT)

        # 4) 按真实负载协方差同源独立抽样关节到位随机抖动 dq_rep 与外部激光跟踪仪噪声 e_trk，
        #    两者叠加后末端 R 的精确协方差与合并 Cholesky 抽样 100% 数学恒等，且供双编码器 obs_q_rad 共享同一物理抖动
        rng_d = np.random.default_rng(self.seed_draw)
        r_samples = np.empty((n_q, num_loads, num_repeats, 6), dtype=np.float64)
        dq_rep_samples = np.empty((n_q, num_loads, num_repeats, 6), dtype=np.float64)
        cov_ch_mean = np.zeros((n_q, 6, 6), dtype=np.float64)
        rep_stds_3d = np.empty((num_loads, n_q), dtype=np.float64)
        jitter = 1e-14 * np.eye(6, dtype=np.float64)[None, :, :]
        l_trk_pos = np.linalg.cholesky(0.5 * (cov_trk_pos + np.swapaxes(cov_trk_pos, -1, -2)) + 1e-16 * eye3)

        for l_i in range(num_loads):
            sig_q_l = np.sqrt(sig_q_rep2[:, l_i, :])  # (N_q, 6)
            j_sc = j_tcp * sig_q_l[:, None, :]
            cov_tcp_l = np.einsum("nik,njk->nij", j_sc, j_sc)
            cov_tcp_l[:, :3, :3] += cov_trk_pos
            cov_tcp_l[:, 3:, 3:] += (sig_tmac ** 2) * eye3
            rep_stds_3d[l_i] = np.sqrt(np.trace(cov_tcp_l[:, :3, :3], axis1=1, axis2=2))

            cov_ch_l = np.einsum("nia,nab,njb->nij", m_map, cov_tcp_l, m_map)
            cov_ch_l = 0.5 * (cov_ch_l + np.swapaxes(cov_ch_l, -1, -2)) + jitter
            cov_ch_mean += cov_ch_l / float(num_loads)

            # 同源关节到位抖动 (N_q, N_r, 6) 与独立激光跟踪仪计量噪声 (N_q, N_r, 6)
            dq_rep_l = sig_q_l[:, None, :] * rng_d.standard_normal((n_q, num_repeats, 6))
            dq_rep_samples[:, l_i, :, :] = dq_rep_l
            e_tcp_j = np.einsum("nij,nkj->nki", j_tcp, dq_rep_l)
            e_trk_p = np.einsum("nij,nkj->nki", l_trk_pos, rng_d.standard_normal((n_q, num_repeats, 3)))
            e_trk_r = sig_tmac * rng_d.standard_normal((n_q, num_repeats, 3))
            e_tcp_tot = e_tcp_j + np.concatenate((e_trk_p, e_trk_r), axis=-1)
            r_samples[:, l_i, :, :] = r_mean[:, None, :] + np.einsum("nij,nkj->nki", m_map, e_tcp_tot)

        cov_ch_mean = 0.5 * (cov_ch_mean + np.swapaxes(cov_ch_mean, -1, -2)) + jitter
        r_chol_disk = np.linalg.cholesky(cov_ch_mean)  # (N_q, 6, 6)

        return {
            "R": r_samples,
            "R_mean": r_mean,
            "R_chol": r_chol_disk,
            "dq_res": dq_res,
            "dq_rep": dq_rep_samples,
            "rep_std_median_mm": float(np.median(rep_stds_3d)),
            "tracker_pos_m": [round(float(x), 4) for x in self.tracker_pos_m],
            "min_xy_clearance_m": min_xy_clear,
            "min_3d_tracker_dist_m": min_3d_dist,
        }


def generate_installation_v10(
    runtime: RuntimeV10,
    name: str,
    slot: int,
    output: Path,
    *,
    resume: bool = True,
) -> dict:
    """生成单个 GER-v10 安装实例分片并执行精确 SE(3)/3D Shapley 闭合与安全性校验。"""
    started = time.perf_counter()
    signature = runtime.signatures[name]
    prof = runtime.profiles[name]
    tspec = runtime.tiers[prof.tier]
    role = runtime.roles[name].get(int(slot), "Pilot")
    namespace = str(runtime.manifest.get("seed_namespace", "ger-v10-20261217"))
    num_loads = int(runtime.recipe["loads_per_configuration"])
    num_repeats = int(runtime.recipe["repeats_per_condition"])
    num_configs = int(runtime.recipe["configurations_per_installation"])

    request = {
        "version": str(runtime.protocol["version"]),
        "architecture": "GER-v10",
        "model": name,
        "tier": prof.tier,
        "fk_signature": signature,
        "slot": int(slot),
        "role": role,
        "protocol_sha256": runtime.protocol_hash,
        "manifest_sha256": runtime.manifest_hash,
        "generator_sha256": runtime.generator_hash,
    }

    directory = Path(output) / f"{signature}.{int(slot)}"
    if directory.exists():
        if not resume:
            raise FileExistsError(f"目标分片目录已存在且未启用 resume: {directory}")
        rec = read_json(directory / "receipt.json")
        if rec.get("request") == request:
            return rec

    anchor = runtime.hardware_anchor(name)

    entropy = int.from_bytes(hashlib.sha256(signature.encode("utf-8")).digest()[:8], "big")
    g_seq, e_seq, g_aux_seq = np.random.SeedSequence([101017, entropy, int(slot)]).spawn(3)
    z48 = sample_z48(g_seq, float(runtime.params["g_truncation"]))
    e_seed = int(e_seq.generate_state(1)[0])
    g_aux_seed = int(g_aux_seq.generate_state(1)[0])

    espec, e_meta = build_elastic_spec_v10(anchor, tspec, runtime.params, e_seed)

    # 优先复用同签名/槽位的合法构型网格与无泄漏两折 episodes.npz，否则按 V10 安全约束现采
    q_grid = None
    ep_tables = None
    if runtime.q_reuse_dir is not None:
        reuse_dir = runtime.q_reuse_dir / f"{signature}.{int(slot)}"
        if (reuse_dir / "observations.npz").exists() and (reuse_dir / "episodes.npz").exists():
            with np.load(reuse_dir / "observations.npz", allow_pickle=False) as obs_old:
                q_grid = obs_old["q_rad"].astype(np.float64)
            with np.load(reuse_dir / "episodes.npz", allow_pickle=False) as ep_old:
                ep_tables = {k: ep_old[k].copy() for k in ep_old.files}

    if q_grid is None:
        q_seed = installation_seed_v10(namespace, signature, slot, "q")
        # 粗略预估无重力耦合几何偏移，用于确保采样构型在物理形变后严格处于限位安全区内
        g_tmp, _ = build_geometric_perturbation_v10(
            anchor, prof, tspec,
            np.clip(np.zeros((1, 6)), anchor.limits[:, 0] + 0.05, anchor.limits[:, 1] - 0.05),
            z48, espec, runtime.params, g_aux_seed,
        )

        def _valid_fn(q_cand: np.ndarray) -> np.ndarray:
            if not len(q_cand):
                return np.zeros(0, dtype=bool)
            legal = np.ones(len(q_cand), dtype=bool)
            q_p = q_cand + g_tmp.delta_q0_rad[None, :]
            for q_in, arm, b_tf in (
                (q_cand, anchor.chain["before"], None),
                (q_p, g_tmp.before_perturbed, g_tmp.base_offset),
            ):
                _, d_v, _, _ = deform_v8(q_in, anchor.chain, arm, anchor.mass, anchor.com, espec, base=b_tf)
                tgt = np.broadcast_to(q_in[:, None, :], d_v.shape)
                for ang in (tgt, tgt + d_v):
                    legal &= ((ang >= anchor.limits[:, 0]) & (ang <= anchor.limits[:, 1])).all(axis=(1, 2))
                legal &= (np.abs(d_v) < 0.025).all(axis=(1, 2))
            return legal

        def _torque_fn(q_cand: np.ndarray) -> np.ndarray:
            b_f, d_f, _, o_f = _chain_frames_with_tilt(
                q_cand, None, anchor.chain["before"], anchor.chain["axes"],
                anchor.ortho_axes, anchor.chain["after"],
            )
            fl = b_f[:, -1] @ anchor.chain["flange"]
            nq_c = len(q_cand)
            nl_c = len(espec.payload_masses_kg)
            m3 = _full_gravity_moments_3d(
                np.broadcast_to(b_f[:, None], (nq_c, nl_c, 6, 4, 4)),
                np.broadcast_to(o_f[:, None], (nq_c, nl_c, 6, 3)),
                anchor.mass,
                anchor.com,
                np.broadcast_to(fl[:, None], (nq_c, nl_c, 4, 4)),
                espec.payload_masses_kg,
                espec.payload_com_m,
            )
            t_d = np.einsum("nja,nlja->nlj", d_f, m3)
            return np.max(np.abs(t_d), axis=(1, 2))

        sampled = sample_configuration_grid(anchor.chain, anchor.limits, MODES, q_seed, _valid_fn, _torque_fn)
        q_grid = sampled.q
        ep_builder = InstallationEpisodeBuilderV6(
            q_grid, anchor.limits, MODES, sampled.pairs,
            num_loads=num_loads, num_repeats=num_repeats,
        )
        ep_tables = ep_builder.build_tables(installation_seed_v10(namespace, signature, slot, "episode"))

    if q_grid.shape != (num_configs, 6):
        raise ValueError(f"构型网格形状异常: 预期 ({num_configs}, 6)，实际 {q_grid.shape}")

    g_pert, gm_meta = build_geometric_perturbation_v10(
        anchor, prof, tspec, q_grid, z48, espec, runtime.params, g_aux_seed
    )

    nominal, g_chart, e_chart, diag, states = evaluate_four_states_v8(
        name, anchor.chain, anchor.limits, anchor.mass, anchor.com, q_grid, g_pert, espec
    )
    if diag["status"] != "PASS":
        raise ValueError(f"GER-v10 静力平衡校验未通过 {name}.{slot}: {diag}")

    r_seed = installation_seed_v10(namespace, signature, slot, "R")
    r_field = CausalRFieldV10(
        anchor, prof, espec, runtime.params,
        global_seed=r_seed, signature=signature, slot=slot,
    )
    r_out = r_field.sample_arrivals(q_grid, num_loads, num_repeats)

    # 计算实际受扰状态 (1,1) 下的 18-DoF 主轴驱动扭转角，合成双编码器关节输出侧实测角 obs_q_rad (N_q, N_l, N_r, 6)
    _, d_drive_11, _, _ = deform_v8(
        q_grid + g_pert.delta_q0_rad[None, :],
        anchor.chain,
        g_pert.before_perturbed,
        anchor.mass,
        anchor.com,
        espec,
        base=g_pert.base_offset,
    )
    enc_seed = _substream_seed_v10(r_seed, signature, slot, "output_encoder")
    sigma_enc = float(runtime.params["r_output_encoder_noise_rad"])
    eps_enc = np.random.default_rng(enc_seed).normal(0.0, sigma_enc, size=(num_configs, num_loads, num_repeats, 6))
    obs_q_rad = (
        q_grid[:, None, None, :]
        + g_pert.delta_q0_rad[None, None, None, :]
        + d_drive_11[:, :, None, :]
        + r_out["dq_res"][:, None, None, :]
        + r_out["dq_rep"]
        + eps_enc
    ).astype(np.float64)

    total_chart, pose = compose_v6(nominal, g_chart, e_chart, r_out["R"])
    recovered = recover_v6(nominal, pose)
    se3_closure_err = float(np.max(np.abs(recovered - total_chart)))
    if se3_closure_err >= 1e-8:
        raise ValueError(f"GER-v10 SE(3) 闭合误差超限: {se3_closure_err}")

    p00, p10, p01, p11 = np.moveaxis(states[..., :3, 3], 2, 0)
    g_tcp_mm = ((p10 - p00) + (p11 - p01)) * 500.0
    e_tcp_mm = ((p01 - p00) + (p11 - p10)) * 500.0
    dr_mm = (pose[..., :3, 3] - p11[:, :, None, :]) * 1000.0
    tot_mm = (pose[..., :3, 3] - p00[:, :, None, :]) * 1000.0
    pos_closure_err = float(np.max(np.abs(g_tcp_mm[:, :, None, :] + e_tcp_mm[:, :, None, :] + dr_mm - tot_mm)))
    if pos_closure_err > 1e-8:
        raise ValueError(f"GER-v10 TCP 3D 位置闭合误差超限: {pos_closure_err}")

    pose_rmean = compose_v6(
        nominal, g_chart, e_chart,
        np.broadcast_to(r_out["R_mean"][:, None, None, :], r_out["R"].shape),
    )[1]
    r_mean_tcp_mm = ((pose_rmean[..., 0, :3, 3] - p11) * 1000.0).mean(axis=1)
    dr_stoch_mm = dr_mm - ((pose_rmean[..., 0, :3, 3] - p11) * 1000.0)[:, :, None, :]

    g0_flat = g_tcp_mm[:, 0, :].ravel()
    e0_flat = e_tcp_mm[:, 0, :].ravel()
    ge0_cos = float(np.dot(g0_flat, e0_flat) / max(np.linalg.norm(g0_flat) * np.linalg.norm(e0_flat), 1e-12))

    energies = {
        "G": float(np.mean(np.sum(g_tcp_mm ** 2, axis=-1))),
        "E": float(np.mean(np.sum(e_tcp_mm ** 2, axis=-1))),
        "R": float(np.mean(np.sum(dr_mm ** 2, axis=-1))),
        "R_systematic_mean": float(np.mean(np.sum(r_mean_tcp_mm ** 2, axis=-1))),
        "R_stochastic_arrival": float(np.mean(np.sum(dr_stoch_mm ** 2, axis=-1))),
        "total": float(np.mean(np.sum(tot_mm ** 2, axis=-1))),
        "ge0_cosine": ge0_cos,
    }

    # 记录完整同口径尺度审计指标，供先导分片门禁（Pilot Gate）自动核验
    scale_stats = {
        "characteristic_reach_m": float(anchor.reach_m),
        "pos0_rmse_mm": float(np.sqrt(np.mean(np.sum(tot_mm[:, 0, :, :] ** 2, axis=-1)))),
        "pos8_rmse_mm": float(np.sqrt(energies["total"])),
        "rot0_rmse_deg": float(np.sqrt(np.mean(np.rad2deg(np.linalg.norm(total_chart[:, 0, :, 3:], axis=-1)) ** 2))),
        "rot8_rmse_deg": float(np.sqrt(np.mean(np.rad2deg(np.linalg.norm(total_chart[..., 3:], axis=-1)) ** 2))),
        "de30_rmse_mm": float(np.sqrt(np.mean(np.sum((e_tcp_mm[:, 2, :] - e_tcp_mm[:, 0, :]) ** 2, axis=-1)))),
        "de40_rmse_mm": float(np.sqrt(np.mean(np.sum((e_tcp_mm[:, 6, :] - e_tcp_mm[:, 0, :]) ** 2, axis=-1)))),
        "de80_rmse_mm": float(np.sqrt(np.mean(np.sum((e_tcp_mm[:, 5, :] - e_tcp_mm[:, 0, :]) ** 2, axis=-1)))),
        "rep_std_median_mm": float(r_out["rep_std_median_mm"]),
        "nominal_offaxis_p95_mm": float(anchor.nominal_offaxis_p95_mm),
        "min_xy_clearance_m": float(r_out["min_xy_clearance_m"]),
        "min_3d_tracker_dist_m": float(r_out["min_3d_tracker_dist_m"]),
        "se3_closure_err": se3_closure_err,
        "pos_closure_err_mm": pos_closure_err,
    }

    temporary = Path(tempfile.mkdtemp(prefix=f".{signature}.{int(slot)}.", dir=output))
    try:
        write_npz_exclusive(
            temporary / "observations.npz",
            q_rad=q_grid,
            obs_q_rad=obs_q_rad,
            nominal_m=nominal,
            pose_m=pose,
            payload_kg=espec.payload_masses_kg,
            payload_com_m=espec.payload_com_m,
        )
        write_npz_exclusive(
            temporary / "truth.npz",
            G=g_chart,
            E=e_chart,
            R=r_out["R"],
            R_mean=r_out["R_mean"],
            R_chol=r_out["R_chol"],
            total=total_chart,
            G_tcp_mm=g_tcp_mm,
            E_tcp_mm=e_tcp_mm,
            R_mean_tcp_mm=r_mean_tcp_mm,
        )
        assert ep_tables is not None
        write_npz_exclusive(temporary / "episodes.npz", **ep_tables)
        shards = {p.name: digest_file(p) for p in sorted(temporary.iterdir())}
        receipt = {
            "request": request,
            "shards": shards,
            "observations": int(num_configs * num_loads * num_repeats),
            "energy_mm2": energies,
            "scale_stats": scale_stats,
            "gravity_mastering": gm_meta,
            "elastic": e_meta,
            "tracker_pos_m": r_out["tracker_pos_m"],
            "static": diag,
            "elapsed_s": float(time.perf_counter() - started),
        }
        write_json_atomic(temporary / "receipt.json", receipt)
        temporary.rename(directory)
        return receipt
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def evaluate_pilot_scale_parity_gate_v10(receipts: list[dict]) -> dict:
    """按 V10 文档第 4.1 节规范对已生成分片执行自动化虚实尺度对齐门禁核验。"""
    by_tier: dict[str, list[dict]] = {t: [] for t in TIER_ORDER_V10}
    for rec in receipts:
        tier = rec["request"]["tier"]
        if tier in by_tier:
            by_tier[tier].append(rec)

    checks: dict[str, dict] = {}

    def _add(key: str, value: float, passed: bool, rule: str) -> None:
        checks[key] = {"value": round(float(value), 5), "passed": bool(passed), "rule": rule}

    # 1) 全局安全与闭合门禁
    min_xy = min(r["scale_stats"]["min_xy_clearance_m"] for r in receipts)
    min_3d = min(r["scale_stats"]["min_3d_tracker_dist_m"] for r in receipts)
    max_dv = max(max(r["static"]["dmax_per_joint_rad"]) for r in receipts)
    max_se3 = max(r["scale_stats"]["se3_closure_err"] for r in receipts)
    max_pos_cl = max(r["scale_stats"]["pos_closure_err_mm"] for r in receipts)
    _add("global_tracker_min_xy_clearance_m", min_xy, min_xy >= 0.90, ">= 0.90 m (0 穿模)")
    _add("global_tracker_min_3d_dist_m", min_3d, min_3d >= 0.99, ">= 0.99 m")
    _add("global_max_joint_deflection_rad", max_dv, max_dv < 0.015, "< 0.015 rad")
    _add("global_se3_closure_err", max_se3, max_se3 < 1e-8, "< 1e-8")
    _add("global_pos_closure_err_mm", max_pos_cl, max_pos_cl < 1e-8, "< 1e-8 mm")

    # 2) 分档同口径尺度门禁（仅对样本中包含的层级执行）
    tier_stats: dict[str, dict] = {}
    for tname, rows in by_tier.items():
        if not rows:
            continue
        p0 = [r["scale_stats"]["pos0_rmse_mm"] for r in rows]
        p8 = [r["scale_stats"]["pos8_rmse_mm"] for r in rows]
        r0 = [r["scale_stats"]["rot0_rmse_deg"] for r in rows]
        r8 = [r["scale_stats"]["rot8_rmse_deg"] for r in rows]
        d40 = [r["scale_stats"]["de40_rmse_mm"] for r in rows]
        d80 = [r["scale_stats"]["de80_rmse_mm"] for r in rows]
        rep = [r["scale_stats"]["rep_std_median_mm"] for r in rows]
        oa = [r["scale_stats"]["nominal_offaxis_p95_mm"] for r in rows]
        e_arr = np.array([[r["energy_mm2"]["G"], r["energy_mm2"]["E"], r["energy_mm2"]["R"]] for r in rows], dtype=np.float64)
        sh = (e_arr / np.maximum(e_arr.sum(axis=1, keepdims=True), 1e-12)).mean(axis=0)

        tier_stats[tname] = {
            "count": len(rows),
            "pos0_mean_mm": round(float(np.mean(p0)), 4),
            "pos8_mean_mm": round(float(np.mean(p8)), 4),
            "rot0_p90_deg": round(float(np.percentile(r0, 90)), 4),
            "rot8_p90_deg": round(float(np.percentile(r8, 90)), 4),
            "de40_mean_mm": round(float(np.mean(d40)), 4),
            "de80_mean_mm": round(float(np.mean(d80)), 4),
            "de80_p90_mm": round(float(np.percentile(d80, 90)), 4),
            "rep_median_mm": round(float(np.median(rep)), 4),
            "max_nominal_offaxis_p95_mm": round(float(np.max(oa)), 4),
            "mean_shares_GER": [round(float(x), 4) for x in sh],
        }

        if tname == "tier1_harmonic_cobot":
            _add("t1_pos0_mean_mm", float(np.mean(p0)), 2.9 <= np.mean(p0) <= 3.9, "[2.9, 3.9] mm")
            _add("t1_pos8_mean_mm", float(np.mean(p8)), 3.2 <= np.mean(p8) <= 4.3, "[3.2, 4.3] mm")
            _add("t1_rot0_p90_deg", float(np.percentile(r0, 90)), np.percentile(r0, 90) >= 0.38, ">= 0.38 deg")
            _add("t1_rot8_p90_deg", float(np.percentile(r8, 90)), np.percentile(r8, 90) >= 0.43, ">= 0.43 deg")
            _add("t1_rep_median_mm", float(np.median(rep)), 0.030 <= np.median(rep) <= 0.055, "[0.030, 0.055] mm")
        elif tname == "tier2_compact_industrial":
            _add("t2_pos0_mean_mm", float(np.mean(p0)), 2.4 <= np.mean(p0) <= 3.5, "[2.4, 3.5] mm")
            _add("t2_pos8_mean_mm", float(np.mean(p8)), 2.5 <= np.mean(p8) <= 3.6, "[2.5, 3.6] mm")
            # 核验亚米级（<1.0m）与标准中型（>=1.0m）尺寸单调无倒挂
            sub_m = [r["scale_stats"]["pos0_rmse_mm"] for r in rows if r["scale_stats"].get("characteristic_reach_m", 1.0) < 1.0]
            std_m = [r["scale_stats"]["pos0_rmse_mm"] for r in rows if r["scale_stats"].get("characteristic_reach_m", 1.0) >= 1.0]
            if sub_m and std_m:
                diff_mono = float(np.mean(std_m) - np.mean(sub_m))
                _add("t2_submeter_to_medium_monotonic_mm", diff_mono, diff_mono > 0.0, "std_mean > submeter_mean (单调无倒挂)")
        elif tname == "tier3_medium_hybrid_rv":
            _add("t3_pos0_mean_mm", float(np.mean(p0)), 3.4 <= np.mean(p0) <= 4.5, "[3.4, 4.5] mm")
            _add("t3_pos8_mean_mm", float(np.mean(p8)), 3.5 <= np.mean(p8) <= 4.8, "[3.5, 4.8] mm")
            _add("t3_max_offaxis_p95_mm", float(np.max(oa)), np.max(oa) < 2.0, "< 2.0 mm")
        elif tname == "tier4_heavy_all_rv":
            _add("t4_pos0_mean_mm", float(np.mean(p0)), 3.4 <= np.mean(p0) <= 4.6, "[3.4, 4.6] mm")
            _add("t4_pos8_mean_mm", float(np.mean(p8)), 3.6 <= np.mean(p8) <= 5.0, "[3.6, 5.0] mm")
            _add("t4_de40_mean_mm", float(np.mean(d40)), 0.45 <= np.mean(d40) <= 0.90, "[0.45, 0.90] mm")
            _add("t4_de80_mean_mm", float(np.mean(d80)), 0.90 <= np.mean(d80) <= 1.60, "[0.90, 1.60] mm")
            _add("t4_de80_p90_mm", float(np.percentile(d80, 90)), np.percentile(d80, 90) >= 1.75, ">= 1.75 mm")

    all_passed = all(c["passed"] for c in checks.values())
    return {
        "gate_passed": all_passed,
        "total_receipts": len(receipts),
        "checks": checks,
        "by_tier": tier_stats,
    }


def build_audit_report_v10(runtime: RuntimeV10, dataset_dir: Path, report_dir: Path) -> dict:
    """扫描已生成分片目录，输出完整 SHA-256 清单、分档统计与先导门禁报告。"""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = report_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    fp_path = dataset_dir / "generation_fingerprint.json"
    if fp_path.exists():
        write_json_atomic(report_dir / "generation_fingerprint_manifest.json", read_json(fp_path))

    records = []
    verified_receipts = []
    role_counts: dict[str, int] = {}

    for row in runtime.manifest["models"]:
        sig = row["signature"]
        name = row["model"]
        prof = runtime.profiles[name]
        for role, slots in row["installations_by_role"].items():
            for slot in sorted(slots):
                dname = f"{sig}.{int(slot)}"
                dpath = dataset_dir / dname
                if not (dpath / "receipt.json").exists():
                    continue
                rec = read_json(dpath / "receipt.json")
                verified_receipts.append(rec)
                role_counts[role] = role_counts.get(role, 0) + 1
                records.append({
                    "directory": dname,
                    "model": name,
                    "tier": prof.tier,
                    "fk_signature": sig,
                    "slot": int(slot),
                    "role": role,
                    "status": "VERIFIED",
                    "shards": rec["shards"],
                    "energy_mm2": rec["energy_mm2"],
                    "scale_stats": rec["scale_stats"],
                })

    records.sort(key=lambda r: (r["model"], r["slot"]))
    chunk_size = 2000
    manifest_parts = []
    for idx in range(0, len(records), chunk_size):
        part_name = f"installation_manifest-{idx // chunk_size:04d}.jsonl"
        part_path = audit_dir / part_name
        with part_path.open("w", encoding="utf-8", newline="\n") as fh:
            for item in records[idx:idx + chunk_size]:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        manifest_parts.append({
            "path": part_name,
            "sha256": digest_file(part_path),
            "rows": len(records[idx:idx + chunk_size]),
        })

    gate = evaluate_pilot_scale_parity_gate_v10(verified_receipts) if verified_receipts else {"gate_passed": False}
    e_all = np.array(
        [[r["energy_mm2"]["G"], r["energy_mm2"]["E"], r["energy_mm2"]["R"]] for r in verified_receipts],
        dtype=np.float64,
    ) if verified_receipts else np.zeros((0, 3))
    g_shares = (e_all / np.maximum(e_all.sum(axis=1, keepdims=True), 1e-12)).mean(axis=0).tolist() if len(e_all) else []

    summary = {
        "version": str(runtime.protocol["version"]),
        "architecture": "GER-v10",
        "verified_total": len(verified_receipts),
        "verified_by_role": role_counts,
        "overall_mean_shares_GER": [round(float(x), 5) for x in g_shares],
        "scale_parity_gate": gate,
        "manifest_parts": manifest_parts,
    }
    write_json_atomic(audit_dir / "production_audit_summary.json", summary)
    return summary


_WORKER_RT_V10: RuntimeV10 | None = None


def _init_worker_v10(root: Path, protocol: Path, manifest: Path, q_reuse_dir: Path | None) -> None:
    global _WORKER_RT_V10
    _WORKER_RT_V10 = RuntimeV10(root, protocol, manifest, q_reuse_dir)


def _run_job_v10(job: tuple[str, int, Path, bool]) -> dict:
    assert _WORKER_RT_V10 is not None
    name, slot, output, resume = job
    try:
        rec = generate_installation_v10(_WORKER_RT_V10, name, slot, output, resume=resume)
        return {
            "model": name,
            "slot": slot,
            "role": rec["request"]["role"],
            "tier": rec["request"]["tier"],
            "receipt": rec,
        }
    except Exception as exc:
        return {"model": name, "slot": slot, "error": f"{type(exc).__name__}: {exc}"}


def run_generation_cli_v10(args: argparse.Namespace) -> None:
    """GER-v10 数据集先导/全量多进程生成命令行主入口。"""
    runtime = RuntimeV10(args.source_root, args.protocol, args.manifest, args.q_reuse_dir)
    if args.production and not runtime.protocol.get("full_generation_authorized", False) and not args.authorize_full_generation:
        raise PermissionError(
            "协议 full_generation_authorized=false：必须先完成先导分片门禁校验，或显式传入 --authorize-full-generation。"
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "version": str(runtime.protocol["version"]),
        "architecture": "GER-v10",
        "protocol_sha256": runtime.protocol_hash,
        "manifest_sha256": runtime.manifest_hash,
        "generator_sha256": runtime.generator_hash,
    }
    marker = output / "generation_fingerprint.json"
    if not marker.exists():
        write_json_atomic(marker, identity)
    elif read_json(marker) != identity:
        raise ValueError("输出目录已存在不同指纹的 GER-v10 分片，拒绝混写。")

    names = args.models or sorted(runtime.assets)
    jobs = [
        (name, slot, output, args.resume)
        for name in names
        for slot in (
            sorted(runtime.slots[name])
            if args.production
            else range(args.start, args.start + args.slots)
        )
    ]

    started = time.perf_counter()
    receipts, failures = [], []
    total = len(jobs)
    print(f"[GER-v10] 准备生成 {total} 个因果分片（workers={args.workers}）-> {output}", flush=True)

    if args.workers <= 1:
        _init_worker_v10(args.source_root, args.protocol, args.manifest, args.q_reuse_dir)
        iterator = (_run_job_v10(j) for j in jobs)
        for idx, res in enumerate(iterator, 1):
            if "error" in res:
                failures.append(res)
                print(f"[FAIL {idx}/{total}] {json.dumps(res, ensure_ascii=False)}", flush=True)
            else:
                receipts.append(res["receipt"])
                if idx % 200 == 0 or idx == total:
                    dt = time.perf_counter() - started
                    print(f"[GER-v10 {idx:5d}/{total}] ok={len(receipts)} fail={len(failures)} elapsed={dt:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker_v10,
            initargs=(args.source_root, args.protocol, args.manifest, args.q_reuse_dir),
        ) as pool:
            for idx, res in enumerate(pool.map(_run_job_v10, jobs, chunksize=4), 1):
                if "error" in res:
                    failures.append(res)
                    print(f"[FAIL {idx}/{total}] {json.dumps(res, ensure_ascii=False)}", flush=True)
                else:
                    receipts.append(res["receipt"])
                    if idx % 200 == 0 or idx == total:
                        dt = time.perf_counter() - started
                        rate = idx / max(dt, 1e-6)
                        eta_m = (total - idx) / max(rate, 1e-6) / 60.0
                        print(
                            f"[GER-v10 {idx:5d}/{total}] ok={len(receipts)} fail={len(failures)} "
                            f"rate={rate:.1f} inst/s elapsed={dt/60.0:.2f}m eta={eta_m:.2f}m",
                            flush=True,
                        )

    gate_result = evaluate_pilot_scale_parity_gate_v10(receipts) if receipts else {"gate_passed": False}
    write_json_atomic(output / "run_summary.json", {
        "version": str(runtime.protocol["version"]),
        "architecture": "GER-v10",
        "passed": len(receipts),
        "failed": failures,
        "scale_parity_gate": gate_result,
        "elapsed_s": float(time.perf_counter() - started),
        "workers": args.workers,
    })

    if args.report_dir is not None and not failures:
        summary = build_audit_report_v10(runtime, output, Path(args.report_dir))
        print("[GER-v10 审计完成]", json.dumps(summary["scale_parity_gate"], ensure_ascii=False, indent=2), flush=True)

    if failures:
        raise SystemExit(1)
    if args.require_gate_pass and not gate_result.get("gate_passed", False):
        print("[GER-v10 门禁未通过]", json.dumps(gate_result, ensure_ascii=False, indent=2), flush=True)
        raise SystemExit(2)


def build_arg_parser_v10() -> argparse.ArgumentParser:
    """构建 GER-v10 数据集生成器命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="GER-v10 因果多源误差数据集生成器与先导门禁工具")
    parser.add_argument("--source-root", type=Path, default=PROJECT_ROOT, help="项目代码根目录（含 docs/geu_v5_1 等资产）")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_V10_PROTOCOL_PATH, help="V10 参数协议 JSON 路径")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "configs" / "split_manifest_v6.json", help="冻结机型划分清单")
    parser.add_argument("--output", type=Path, required=True, help="输出数据集目录（服务器端必须位于 /mnt/sdc/ubuntu/zbw/...）")
    parser.add_argument("--report-dir", type=Path, default=None, help="审计与门禁报告输出目录")
    parser.add_argument("--q-reuse-dir", type=Path, default=None, help="可选：复用已有合法构型网格与 episodes.npz 的目录")
    parser.add_argument("--models", nargs="*", default=None, help="限定生成的机型名称列表（默认全部 65 款）")
    parser.add_argument("--production", action="store_true", help="生成全部 13,000 个正式生产分片")
    parser.add_argument("--authorize-full-generation", action="store_true", help="显式授权全量生产生成")
    parser.add_argument("--start", type=int, default=0, help="非全量模式下的起始槽位编号")
    parser.add_argument("--slots", type=int, default=4, help="非全量模式下每款机型生成的先导分片数")
    parser.add_argument("--workers", type=int, default=8, help="并行工作进程数")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="禁用断点续跑（默认开启）")
    parser.add_argument("--require-gate-pass", action="store_true", help="若先导尺度门禁未通过则以非零码退出")
    return parser
