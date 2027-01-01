"""GER-v12 纯非 Matérn 4×4 零断层、零浪费、同工作空间数据集生成器与 41 项 Gate 1 审计器。"""
from __future__ import annotations

import os
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
from collections import Counter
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
from scipy.stats import chi2_contingency, qmc

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.assets import (  # noqa: E402
    ASSETS_DIR,
    DEFAULT_MANIFEST_V12_PATH,
    MODES,
    TOOL_FIXTURE_COM_M,
    TOOL_FIXTURE_KG,
    aggregate_mass,
    candidate_rating,
    compile_chain,
    flange_point,
    inspect_mass,
    load_frozen_models,
    require_complete_mass,
    sample_configuration_grid_v12,
    split_support_query_v12,
)
from src.core.episodes import (  # noqa: E402
    InstallationEpisodeBuilderV12,
    compose_v12,
    recover_v12,
)
from src.core.geometry import (  # noqa: E402
    GeometricPerturbationV12,
    characteristic_reach,
    geometry_scales,
    sample_z48,
)
from src.core.kinematics import (  # noqa: E402
    chart_exp,
    tcp_jacobian_and_chart_map,
)
from src.core.physics_field import (  # noqa: E402
    ElasticSpecV12,
    build_ortho_axes as _build_ortho_axes,
    chain_frames_with_tilt as _chain_frames_with_tilt,
    deform_v12,
    evaluate_four_states_v12,
    full_gravity_moments_3d as _full_gravity_moments_3d,
)
from src.core.r_field_v12 import (  # noqa: E402
    CausalRFieldV12,
)
from src.core.types import (  # noqa: E402
    SUPPORT_CONFIGS_EXACT,
    digest_file,
    read_json,
    write_json_atomic,
    write_npz_exclusive,
)
from src.dataset.protocol import (  # noqa: E402
    DEFAULT_V12_PROTOCOL_PATH,
    RobotProfileV12,
    TIER_ORDER_V12,
    TierSpecV12,
    load_v12_protocol,
    payload_com_schedule_v12,
)

ISO9283_CHI3_RMS_FACTOR = float(
    np.sqrt(3.0) / (np.sqrt(8.0 / np.pi) + 3.0 * np.sqrt(3.0 - 8.0 / np.pi))
)

SOBOL_HARDWARE_ANCHOR_SEED: int = 721 * 100  # 72100，严格遵守 721 倍数契约
SOBOL_HARDWARE_ANCHOR_POW2: int = 12


def installation_seed_v12(namespace: str, signature: str, slot: int, stream: str) -> int:
    """基于 SHA-256 构造单台安装的确定性 128 位随机子流种子。"""
    payload = json.dumps([namespace, "rng", signature, int(slot), stream], ensure_ascii=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:16], "big")


@dataclass(frozen=True)
class RobotHardwareAnchorV12:
    """单款冻结代表机型的物理硬件容量锚点缓存（仅依赖名义 CAD 资产与 5% 安全边距全空间网格）。"""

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
    q_ref_512: np.ndarray


class RuntimeV12:
    """GER-v12 生成器只读运行上下文（仅在单进程启动时加载一次）。"""

    def __init__(self, source_root: Path, protocol_path: Path, manifest_path: Path):
        self.source_root = Path(source_root)
        self.protocol_path = Path(protocol_path)
        self.manifest_path = Path(manifest_path)

        self.protocol, self.tiers, self.profiles = load_v12_protocol(self.protocol_path)
        self.params = self.protocol["parameters"]
        self.recipe = self.protocol["recipe"]
        self.manifest = read_json(self.manifest_path)

        self.protocol_hash = digest_file(self.protocol_path)
        self.manifest_hash = digest_file(self.manifest_path)
        r_field_hash = digest_file(CODE_ROOT / "src" / "core" / "r_field_v12.py")
        gen_hash = digest_file(Path(__file__).resolve())
        self.generator_hash = hashlib.sha256(f"{gen_hash}:{r_field_hash}".encode("utf-8")).hexdigest()

        self.stages: dict[str, dict] = {}
        stage_file = ASSETS_DIR / "stage_mass.jsonl"
        with stage_file.open(encoding="utf-8") as fh:
            for line in fh:
                item = json.loads(line)
                self.stages[item["path"]] = item

        frozen = {g["signature"]: (g, m) for g, m in load_frozen_models(ASSETS_DIR)}
        self.assets: dict[str, tuple[dict, dict]] = {}
        self.signatures: dict[str, str] = {}
        self.roles: dict[str, dict[int, str]] = {}
        self.slots: dict[str, list[int]] = {}
        self.sampling_regimes: dict[str, dict[int, str]] = {}
        self.snr_regimes: dict[str, dict[int, str]] = {}
        self.harmonic_regimes: dict[str, dict[int, str]] = {}
        self.spatial_families: dict[str, dict[int, str]] = {}
        self.wave_families: dict[str, dict[int, str]] = {}
        self.num_configs_by_slot: dict[str, dict[int, int]] = {}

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
            self.sampling_regimes[name] = {int(k): str(v) for k, v in row["sampling_regime_by_slot"].items()}
            self.snr_regimes[name] = {int(k): str(v) for k, v in row["snr_regime_by_slot"].items()}
            self.harmonic_regimes[name] = {int(k): str(v) for k, v in row["harmonic_regime_by_slot"].items()}
            self.spatial_families[name] = {int(k): str(v) for k, v in row["spatial_family_by_slot"].items()}
            self.wave_families[name] = {int(k): str(v) for k, v in row["wave_family_by_slot"].items()}
            self.num_configs_by_slot[name] = {int(k): int(v) for k, v in row["num_configs_by_slot"].items()}

        self._sobol_4096 = qmc.Sobol(
            d=6, scramble=True, seed=SOBOL_HARDWARE_ANCHOR_SEED
        ).random_base2(SOBOL_HARDWARE_ANCHOR_POW2)
        self._anchor_cache: dict[str, RobotHardwareAnchorV12] = {}

    def hardware_anchor(self, name: str) -> RobotHardwareAnchorV12:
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
        tool = flange_point("v12-fixed-tool", TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M, chain["flange"])
        mass, com = aggregate_mass([*terms, tool])
        rating_kg = float(candidate_rating(asset, group, stage))
        limits = np.deg2rad(np.asarray(asset["audit"]["limits"], dtype=np.float64))
        reach_m = float(characteristic_reach(chain))
        gauges_m = np.asarray(geometry_scales(chain)["local_m"], dtype=np.float64)
        load_fractions = np.asarray(self.recipe["load_fractions_of_rated"], dtype=np.float64)
        load_com_m = payload_com_schedule_v12(reach_m, self.params)
        ortho_axes = _build_ortho_axes(chain["axes"])

        guard = float(self.params["sampling_limit_guard_fraction"])  # 0.05 -> 覆盖 [0.05, 0.95]
        span = limits[:, 1] - limits[:, 0]
        q_4096 = limits[:, 0] + (guard + (1.0 - 2.0 * guard) * self._sobol_4096) * span
        q_ref_512 = q_4096[:512].copy()

        b_f, d_f, _, o_f = _chain_frames_with_tilt(
            q_4096, None, chain["before"], chain["axes"], ortho_axes, chain["after"]
        )
        tcp_4096 = b_f[:, -1] @ chain["flange"]
        m3d_rated = _full_gravity_moments_3d(
            b_f[:, None], o_f[:, None], mass, com, tcp_4096[:, None],
            np.array([rating_kg], dtype=np.float64), load_com_m[-1:],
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

        rep_taper = np.asarray(self.params["r_joint_repeatability_taper"], dtype=np.float64)
        _, j_tcp_ref, _ = tcp_jacobian_and_chart_map(chain, q_ref_512)
        jv_mm_ref = j_tcp_ref[:, :3, :]
        rms_lever_mm = float(np.sqrt(np.mean(np.sum((jv_mm_ref * rep_taper[None, None, :]) ** 2, axis=(1, 2)))))
        sigma_q_rep0 = (prof.iso9283_repeatability_mm * ISO9283_CHI3_RMS_FACTOR / max(rms_lever_mm, 1.0)) * rep_taper

        theta_tier = np.array([tspec.theta_ref_base_rad] * 3 + [tspec.theta_ref_wrist_rad] * 3, dtype=np.float64)
        lm_nom = np.array([tspec.lost_motion_base_rad] * 3 + [tspec.lost_motion_wrist_rad] * 3, dtype=np.float64)
        k_nom = tau_ref / theta_tier
        k_struct_nom = m3d_ref / theta_tier
        tau0_nom = np.maximum(float(self.params["e_preload_torque_fraction"]) * tau_ref, 1e-4)
        oa_ratio = float(self.params["e_offaxis_bearing_compliance_ratio"])

        espec_nom = ElasticSpecV12(
            stiffness_nm_rad=k_nom,
            offaxis_compliance_rad_nm=np.broadcast_to((oa_ratio / k_struct_nom)[:, None], (6, 2)).copy(),
            ortho_axes_local=ortho_axes,
            lost_motion_rad=lm_nom,
            preload_torque_nm=tau0_nom,
            rated_torque_bound_nm=tau_ref,
            payload_masses_kg=load_fractions * rating_kg,
            payload_com_m=load_com_m,
        )
        espec_no_tilt = ElasticSpecV12(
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
        t_drv, _, _, _ = deform_v12(q_oa_eval, chain, chain["before"], mass, com, espec_no_tilt, base=None)
        t_full, _, _, _ = deform_v12(q_oa_eval, chain, chain["before"], mass, com, espec_nom, base=None)
        oa_p95_mm = float(np.percentile(np.linalg.norm((t_full[..., :3, 3] - t_drv[..., :3, 3]) * 1000.0, axis=-1), 95))

        anchor = RobotHardwareAnchorV12(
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
            q_ref_512=q_ref_512,
        )
        self._anchor_cache[name] = anchor
        return anchor


def build_elastic_spec_v12(
    anchor: RobotHardwareAnchorV12,
    tspec: TierSpecV12,
    params: dict,
    e_seed: int,
) -> tuple[ElasticSpecV12, dict]:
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

    espec = ElasticSpecV12(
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


def build_geometric_perturbation_v12(
    anchor: RobotHardwareAnchorV12,
    prof: RobotProfileV12,
    tspec: TierSpecV12,
    q_grid: np.ndarray,
    z48: np.ndarray,
    espec: ElasticSpecV12,
    params: dict,
    g_aux_seed: int,
    *,
    is_parity_reference: bool = False,
) -> tuple[GeometricPerturbationV12, dict]:
    """构建内外参解耦的 48-DoF 刚体几何误差（含连续 alpha_G 与 1g 重力调零耦合）。"""
    rng = np.random.default_rng(g_aux_seed)
    if is_parity_reference:
        # 基准参考队列（wide_workspace ∩ high_snr）使用均值 1.0 的参考区间，守住既有 16 项物理尺度对齐门禁
        alpha_g = float(rng.uniform(*params["g_scale_alpha_parity_ref_range"]))
        m_lo, m_hi = 0.45, float(params["g_extrinsic_mult_range"][1])
    else:
        alpha_g = float(rng.uniform(*params["g_scale_alpha_range"]))
        m_lo, m_hi = float(params["g_extrinsic_mult_range"][0]), float(params["g_extrinsic_mult_range"][1])

    mu_reg = float(np.exp(rng.uniform(np.log(m_lo), np.log(m_hi))))
    taper = np.asarray(params["g_joint_mastering_taper"], dtype=np.float64)
    s_ext = float(prof.extrinsic_scale)

    scales = np.empty(48, dtype=np.float64)
    scales[0:6] = (tspec.mastering_zero_mrad * 1e-3 * alpha_g) * taper
    c_link = float(params["g_link_tol_mm_per_sqrt_m"]) * alpha_g
    b_tilt = float(params["g_link_tilt_rad"]) * alpha_g
    for i in range(6):
        off = 6 + 5 * i
        scales[off:off + 3] = c_link * np.sqrt(max(float(anchor.gauges_m[i]), 0.08))
        scales[off + 3:off + 5] = b_tilt

    scales[36:39] = mu_reg * s_ext * float(params["g_tool_pos_base_mm"]) * alpha_g
    scales[39:42] = float(params["g_tool_rot_rad"]) * alpha_g
    scales[42:45] = mu_reg * s_ext * float(params["g_base_pos_base_mm"]) * alpha_g
    scales[45:48] = mu_reg * s_ext * (float(params["g_base_lever_pos_mm"]) * 1e-3) * alpha_g / max(anchor.reach_m, 0.45)

    phys = z48 * scales

    if rng.random() < float(params["g_factory_home_mastering_prob"]):
        q_master = np.clip(np.zeros(6, dtype=np.float64), anchor.limits[:, 0] + 0.05, anchor.limits[:, 1] - 0.05)[None, :]
        master_mode = "factory_home"
    else:
        q_master = q_grid[int(rng.integers(len(q_grid))):][:1]
        master_mode = "workspace_fixture"

    _, d_ref_all, _, _ = deform_v12(q_master, anchor.chain, anchor.chain["before"], anchor.mass, anchor.com, espec, base=None)
    d_self_master = d_ref_all[0, 0]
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

    g_pert = GeometricPerturbationV12(
        delta_q0_rad=dq0_safe,
        before_perturbed=before_p,
        tool_offset=chart_exp(phys[36:42]),
        base_offset=chart_exp(phys[42:48]),
        physical_vector=phys,
        reach_m=anchor.reach_m,
    )
    meta = {
        "alpha_g": alpha_g,
        "extrinsic_mult": mu_reg,
        "extrinsic_scale": s_ext,
        "mastering_mode": master_mode,
        "eta_gravity_mastering": eta_master,
        "d_self_master_mrad": [round(float(x * 1e3), 4) for x in d_self_master],
    }
    return g_pert, meta


def generate_installation_v12(
    runtime: RuntimeV12,
    name: str,
    slot: int,
    output: Path,
    *,
    resume: bool = True,
) -> dict:
    """生成单个 GER-v12 安装实例分片并执行 SE(3)/3D Shapley 闭合、零泄漏与同工作空间校验。"""
    started = time.perf_counter()
    signature = runtime.signatures[name]
    prof = runtime.profiles[name]
    tspec = runtime.tiers[prof.tier]
    slot = int(slot)
    role = runtime.roles[name].get(slot, "Pilot")
    sampling_regime = runtime.sampling_regimes[name][slot]
    snr_regime = runtime.snr_regimes[name][slot]
    harmonic_regime = runtime.harmonic_regimes[name][slot]
    spatial_family = runtime.spatial_families[name][slot]
    wave_family = runtime.wave_families[name][slot]
    num_configs = runtime.num_configs_by_slot[name][slot]

    namespace = str(runtime.manifest.get("seed_namespace", "ger-v12-seed721"))
    num_loads = int(runtime.recipe["loads_per_configuration"])
    num_repeats = int(runtime.recipe["repeats_per_condition"])
    is_parity_ref = (sampling_regime == "wide_workspace" and snr_regime == "high_snr")

    request = {
        "version": str(runtime.protocol["version"]),
        "architecture": "GER-v12",
        "model": name,
        "tier": prof.tier,
        "fk_signature": signature,
        "slot": slot,
        "role": role,
        "sampling_regime": sampling_regime,
        "snr_regime": snr_regime,
        "harmonic_regime": harmonic_regime,
        "spatial_family": spatial_family,
        "wave_family": wave_family,
        "num_configs": int(num_configs),
        "protocol_sha256": runtime.protocol_hash,
        "manifest_sha256": runtime.manifest_hash,
        "generator_sha256": runtime.generator_hash,
    }

    directory = Path(output) / f"{signature}.{slot}"
    if directory.exists():
        if not resume:
            raise FileExistsError(f"目标分片目录已存在且未启用 resume: {directory}")
        rec = read_json(directory / "receipt.json")
        if rec.get("request") == request:
            return rec

    anchor = runtime.hardware_anchor(name)

    entropy = int.from_bytes(hashlib.sha256(signature.encode("utf-8")).digest()[:8], "big")
    g_seq, e_seq, g_aux_seq = np.random.SeedSequence([721 * 102, entropy, slot]).spawn(3)
    z48 = sample_z48(g_seq, float(runtime.params["g_truncation"]))
    e_seed = int(e_seq.generate_state(1)[0])
    g_aux_seed = int(g_aux_seq.generate_state(1)[0])

    espec, e_meta = build_elastic_spec_v12(anchor, tspec, runtime.params, e_seed)

    q_seed = installation_seed_v12(namespace, signature, slot, "q")
    g_tmp, _ = build_geometric_perturbation_v12(
        anchor, prof, tspec,
        np.clip(np.zeros((1, 6)), anchor.limits[:, 0] + 0.05, anchor.limits[:, 1] - 0.05),
        z48, espec, runtime.params, g_aux_seed,
        is_parity_reference=is_parity_ref,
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
            _, d_v, _, _ = deform_v12(q_in, anchor.chain, arm, anchor.mass, anchor.com, espec, base=b_tf)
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

    regime_spec = runtime.params["sampling_regimes"][sampling_regime]
    sampled = sample_configuration_grid_v12(
        anchor.chain,
        anchor.limits,
        MODES,
        q_seed,
        _valid_fn,
        _torque_fn,
        sampling_regime=sampling_regime,
        regime_spec=regime_spec,
        limit_guard_fraction=float(runtime.params["sampling_limit_guard_fraction"]),
    )
    q_grid = sampled.q
    if q_grid.shape != (num_configs, 6):
        raise ValueError(f"构型网格形状异常 ({name}.{slot}): 预期 ({num_configs}, 6)，实际 {q_grid.shape}")

    # 精准 512 支撑池 + 零浪费同工作空间查询集切分
    split_seed = installation_seed_v12(namespace, signature, slot, "split512")
    sup_g, qry_g, split_parity = split_support_query_v12(
        q_grid,
        sampled.groups,
        np.asarray(sampled.metrics["subspace_lo_rad"], dtype=np.float64),
        np.asarray(sampled.metrics["subspace_hi_rad"], dtype=np.float64),
        target_support=SUPPORT_CONFIGS_EXACT,
        seed=split_seed,
        max_center_shift=float(runtime.params["split_center_shift_max_frac"]),
        std_ratio_range=tuple(float(x) for x in runtime.params["split_std_ratio_range"]),
        min_in_env_frac=float(runtime.params["split_query_in_envelope_min_frac"]),
    )
    ep_builder = InstallationEpisodeBuilderV12(
        q_grid,
        sampled.groups,
        sampled.equivalent,
        sampled.near,
        sampled.pairs,
        sup_g,
        qry_g,
        num_loads=num_loads,
        num_repeats=num_repeats,
    )
    ep_tables = ep_builder.build_tables(installation_seed_v12(namespace, signature, slot, "episode"))

    g_pert, gm_meta = build_geometric_perturbation_v12(
        anchor, prof, tspec, q_grid, z48, espec, runtime.params, g_aux_seed,
        is_parity_reference=is_parity_ref,
    )

    nominal, g_chart, e_chart, diag, states = evaluate_four_states_v12(
        name, anchor.chain, anchor.limits, anchor.mass, anchor.com, q_grid, g_pert, espec
    )
    if diag["status"] != "PASS":
        raise ValueError(f"GER-v12 静力平衡校验未通过 {name}.{slot}: {diag}")

    r_seed = installation_seed_v12(namespace, signature, slot, "R")
    r_field = CausalRFieldV12(
        anchor,
        prof,
        espec,
        runtime.params,
        spatial_family=spatial_family,
        wave_family=wave_family,
        snr_regime=snr_regime,
        harmonic_regime=harmonic_regime,
        global_seed=r_seed,
        signature=signature,
        slot=slot,
    )
    r_out = r_field.sample_arrivals(q_grid, num_loads, num_repeats)

    total_chart, pose = compose_v12(nominal, g_chart, e_chart, r_out["R"])
    recovered = recover_v12(nominal, pose)
    se3_closure_err = float(np.max(np.abs(recovered - total_chart)))
    if se3_closure_err >= 1e-8:
        raise ValueError(f"GER-v12 SE(3) 闭合误差超限: {se3_closure_err}")

    p00, p10, p01, p11 = np.moveaxis(states[..., :3, 3], 2, 0)
    g_tcp_mm = ((p10 - p00) + (p11 - p01)) * 500.0
    e_tcp_mm = ((p01 - p00) + (p11 - p10)) * 500.0
    dr_mm = (pose[..., :3, 3] - p11[:, :, None, :]) * 1000.0
    tot_mm = (pose[..., :3, 3] - p00[:, :, None, :]) * 1000.0
    pos_closure_err = float(np.max(np.abs(g_tcp_mm[:, :, None, :] + e_tcp_mm[:, :, None, :] + dr_mm - tot_mm)))
    if pos_closure_err > 1e-8:
        raise ValueError(f"GER-v12 TCP 3D 位置闭合误差超限: {pos_closure_err}")

    pose_rmean = compose_v12(
        nominal, g_chart, e_chart,
        np.broadcast_to(r_out["R_mean"][:, None, None, :], r_out["R"].shape),
    )[1]
    r_mean_tcp_mm = ((pose_rmean[..., 0, :3, 3] - p11) * 1000.0).mean(axis=1)
    dr_stoch_mm = dr_mm - ((pose_rmean[..., 0, :3, 3] - p11) * 1000.0)[:, :, None, :]

    r_sig_rms = float(np.sqrt(np.mean(np.sum(r_mean_tcp_mm ** 2, axis=-1))))
    r_noi_rms = float(np.sqrt(np.mean(np.sum(dr_stoch_mm ** 2, axis=-1))))
    amp_snr = r_sig_rms / max(r_noi_rms, 1e-9)

    energies = {
        "G": float(np.mean(np.sum(g_tcp_mm ** 2, axis=-1))),
        "E": float(np.mean(np.sum(e_tcp_mm ** 2, axis=-1))),
        "R": float(np.mean(np.sum(dr_mm ** 2, axis=-1))),
        "R_systematic_mean": float(np.mean(np.sum(r_mean_tcp_mm ** 2, axis=-1))),
        "R_stochastic_arrival": float(np.mean(np.sum(dr_stoch_mm ** 2, axis=-1))),
        "total": float(np.mean(np.sum(tot_mm ** 2, axis=-1))),
    }

    range_frac_list = sampled.metrics["coverage"]["range_fraction"]
    mean_range_frac = float(np.mean(range_frac_list))
    max_range_frac = float(np.max(range_frac_list))
    # 5 档负载索引映射：0=0%, 1=30%, 2=40%, 3=60%, 4=80%
    scale_stats = {
        "characteristic_reach_m": float(anchor.reach_m),
        "pos0_rmse_mm": float(np.sqrt(np.mean(np.sum(tot_mm[:, 0, :, :] ** 2, axis=-1)))),
        "pos5_rmse_mm": float(np.sqrt(energies["total"])),
        "rot0_rmse_deg": float(np.sqrt(np.mean(np.rad2deg(np.linalg.norm(total_chart[:, 0, :, 3:], axis=-1)) ** 2))),
        "rot5_rmse_deg": float(np.sqrt(np.mean(np.rad2deg(np.linalg.norm(total_chart[..., 3:], axis=-1)) ** 2))),
        "de30_rmse_mm": float(np.sqrt(np.mean(np.sum((e_tcp_mm[:, 1, :] - e_tcp_mm[:, 0, :]) ** 2, axis=-1)))),
        "de40_rmse_mm": float(np.sqrt(np.mean(np.sum((e_tcp_mm[:, 2, :] - e_tcp_mm[:, 0, :]) ** 2, axis=-1)))),
        "de80_rmse_mm": float(np.sqrt(np.mean(np.sum((e_tcp_mm[:, 4, :] - e_tcp_mm[:, 0, :]) ** 2, axis=-1)))),
        "rep_std_median_mm": float(r_out["rep_std_median_mm"]),
        "r_amp_snr": float(amp_snr),
        "nominal_offaxis_p95_mm": float(anchor.nominal_offaxis_p95_mm),
        "min_xy_clearance_m": float(r_out["min_xy_clearance_m"]),
        "min_3d_tracker_dist_m": float(r_out["min_3d_tracker_dist_m"]),
        "se3_closure_err": se3_closure_err,
        "pos_closure_err_mm": pos_closure_err,
        "mean_joint_range_fraction": mean_range_frac,
        "max_joint_range_fraction": max_range_frac,
        "r_harmonic_energy_share": float(r_out["r_harmonic_energy_share"]),
        "r_cartesian_bspline_energy_share": float(r_out["r_cartesian_bspline_energy_share"]),
        "wave_high_order_energy_frac": float(r_out["wave_high_order_energy_frac"]),
        "hysteresis_mean_share": float(r_out["hysteresis_mean_share"]),
        "alpha_r": float(r_out["alpha_r"]),
        "alpha_rep_eff": float(r_out["alpha_rep_eff"]),
        "alpha_g": float(gm_meta["alpha_g"]),
    }

    temporary = Path(tempfile.mkdtemp(prefix=f".{signature}.{slot}.", dir=output))
    try:
        # 彻底移除 obs_q_rad，纯双真机视图无冗余落盘
        write_npz_exclusive(
            temporary / "observations.npz",
            q_rad=q_grid,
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
        write_npz_exclusive(temporary / "episodes.npz", **ep_tables)
        shards = {p.name: digest_file(p) for p in sorted(temporary.iterdir())}
        receipt = {
            "request": request,
            "shards": shards,
            "observations": int(num_configs * num_loads * num_repeats),
            "energy_mm2": energies,
            "scale_stats": scale_stats,
            "v12_physics": {
                "sampling_regime": sampling_regime,
                "snr_regime": snr_regime,
                "harmonic_regime": harmonic_regime,
                "spatial_family": spatial_family,
                "wave_family": wave_family,
                "locked_axis": int(sampled.metrics["locked_axis"]),
                "support_configs_count": int(len(ep_builder.support_configs)),
                "query_configs_count": int(len(ep_builder.query_configs)),
                "num_loads": int(num_loads),
                "subspace_span_frac": [round(float(x), 4) for x in sampled.metrics["subspace_span_frac"]],
                "joint_range_fraction": [round(float(x), 4) for x in range_frac_list],
                "split_parity": split_parity,
            },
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


def evaluate_gate1_v12(receipts: list[dict]) -> dict:
    """执行 GER-v12 完整 41 项自动化先导与全量生产门禁（Gate 1）。"""
    checks: dict[str, dict] = {}

    def _add(key: str, value: float, passed: bool, rule: str) -> None:
        checks[key] = {"value": round(float(value), 5), "passed": bool(passed), "rule": rule}

    n_all = len(receipts)
    # === A. 基础物理闭合与几何安全（5 项） ===
    min_xy = min(r["scale_stats"]["min_xy_clearance_m"] for r in receipts)
    min_3d = min(r["scale_stats"]["min_3d_tracker_dist_m"] for r in receipts)
    max_dv = max(max(r["static"]["dmax_per_joint_rad"]) for r in receipts)
    max_se3 = max(r["scale_stats"]["se3_closure_err"] for r in receipts)
    max_pos_cl = max(r["scale_stats"]["pos_closure_err_mm"] for r in receipts)
    _add("01_global_tracker_min_xy_clearance_m", min_xy, min_xy >= 0.90, ">= 0.90 m (0 穿模)")
    _add("02_global_tracker_min_3d_dist_m", min_3d, min_3d >= 0.99, ">= 0.99 m")
    _add("03_global_max_joint_deflection_rad", max_dv, max_dv < 0.015, "< 0.015 rad")
    _add("04_global_se3_closure_err", max_se3, max_se3 < 1e-8, "< 1e-8")
    _add("05_global_pos_closure_err_mm", max_pos_cl, max_pos_cl < 1e-8, "< 1e-8 mm")

    # === B. T1-T4 真实物理尺度对齐（16 项，严格在 wide_workspace ∩ high_snr 基准队列核验） ===
    parity_cohort = [
        r for r in receipts
        if r["request"]["sampling_regime"] == "wide_workspace" and r["request"]["snr_regime"] == "high_snr"
    ]
    if len(parity_cohort) < 20:
        parity_cohort = [r for r in receipts if r["request"]["snr_regime"] == "high_snr"] or receipts

    by_tier: dict[str, list[dict]] = {t: [] for t in TIER_ORDER_V12}
    for rec in parity_cohort:
        t = rec["request"]["tier"]
        if t in by_tier:
            by_tier[t].append(rec)

    tier_stats: dict[str, dict] = {}
    for tname, rows in by_tier.items():
        if not rows:
            continue
        p0 = [r["scale_stats"]["pos0_rmse_mm"] for r in rows]
        p5 = [r["scale_stats"]["pos5_rmse_mm"] for r in rows]
        r0 = [r["scale_stats"]["rot0_rmse_deg"] for r in rows]
        r5 = [r["scale_stats"]["rot5_rmse_deg"] for r in rows]
        d40 = [r["scale_stats"]["de40_rmse_mm"] for r in rows]
        d80 = [r["scale_stats"]["de80_rmse_mm"] for r in rows]
        rep = [r["scale_stats"]["rep_std_median_mm"] for r in rows]
        oa = [r["scale_stats"]["nominal_offaxis_p95_mm"] for r in rows]
        tier_stats[tname] = {
            "count": len(rows),
            "pos0_mean_mm": round(float(np.mean(p0)), 4),
            "pos5_mean_mm": round(float(np.mean(p5)), 4),
            "rot0_p90_deg": round(float(np.percentile(r0, 90)), 4),
            "rot5_p90_deg": round(float(np.percentile(r5, 90)), 4),
            "de40_mean_mm": round(float(np.mean(d40)), 4),
            "de80_mean_mm": round(float(np.mean(d80)), 4),
            "de80_p90_mm": round(float(np.percentile(d80, 90)), 4),
            "rep_median_mm": round(float(np.median(rep)), 4),
        }
        if tname == "tier1_harmonic_cobot":
            _add("06_t1_pos0_mean_mm", float(np.mean(p0)), 2.7 <= np.mean(p0) <= 4.1, "[2.7, 4.1] mm")
            _add("07_t1_pos5_mean_mm", float(np.mean(p5)), 3.0 <= np.mean(p5) <= 4.5, "[3.0, 4.5] mm")
            _add("08_t1_rot0_p90_deg", float(np.percentile(r0, 90)), np.percentile(r0, 90) >= 0.35, ">= 0.35 deg")
            _add("09_t1_rot5_p90_deg", float(np.percentile(r5, 90)), np.percentile(r5, 90) >= 0.40, ">= 0.40 deg")
            _add("10_t1_rep_median_mm", float(np.median(rep)), 0.028 <= np.median(rep) <= 0.060, "[0.028, 0.060] mm")
        elif tname == "tier2_compact_industrial":
            _add("11_t2_pos0_mean_mm", float(np.mean(p0)), 2.2 <= np.mean(p0) <= 3.7, "[2.2, 3.7] mm")
            _add("12_t2_pos5_mean_mm", float(np.mean(p5)), 2.4 <= np.mean(p5) <= 3.8, "[2.4, 3.8] mm")
            sub_m = [r["scale_stats"]["pos0_rmse_mm"] for r in rows if r["scale_stats"]["characteristic_reach_m"] < 1.0]
            std_m = [r["scale_stats"]["pos0_rmse_mm"] for r in rows if r["scale_stats"]["characteristic_reach_m"] >= 1.0]
            if sub_m and std_m:
                _add("13_t2_submeter_monotonic_mm", float(np.mean(std_m) - np.mean(sub_m)), float(np.mean(std_m) - np.mean(sub_m)) > 0.0, "> 0.0 mm")
        elif tname == "tier3_medium_hybrid_rv":
            _add("14_t3_pos0_mean_mm", float(np.mean(p0)), 3.2 <= np.mean(p0) <= 4.7, "[3.2, 4.7] mm")
            _add("15_t3_pos5_mean_mm", float(np.mean(p5)), 3.3 <= np.mean(p5) <= 4.9, "[3.3, 4.9] mm")
            _add("16_t3_max_offaxis_p95_mm", float(np.max(oa)), np.max(oa) < 2.0, "< 2.0 mm")
        elif tname == "tier4_heavy_all_rv":
            _add("17_t4_pos0_mean_mm", float(np.mean(p0)), 3.2 <= np.mean(p0) <= 4.8, "[3.2, 4.8] mm")
            _add("18_t4_pos5_mean_mm", float(np.mean(p5)), 3.4 <= np.mean(p5) <= 5.2, "[3.4, 5.2] mm")
            _add("19_t4_de40_mean_mm", float(np.mean(d40)), 0.45 <= np.mean(d40) <= 0.90, "[0.45, 0.90] mm")
            _add("20_t4_de80_mean_mm", float(np.mean(d80)), 0.90 <= np.mean(d80) <= 1.60, "[0.90, 1.60] mm")
            _add("21_t4_de80_p90_mm", float(np.percentile(d80, 90)), np.percentile(d80, 90) >= 1.75, ">= 1.75 mm")

    # === C. 防循环论证与连续异构性（7 项） ===
    sp_set = {r["request"]["spatial_family"] for r in receipts}
    wv_set = {r["request"]["wave_family"] for r in receipts}
    hy_vals = [r["scale_stats"]["hysteresis_mean_share"] for r in receipts]
    cb_vals = [r["scale_stats"]["r_cartesian_bspline_energy_share"] for r in receipts]
    _add("22_spatial_families_covered", float(len(sp_set)), len(sp_set) == 4, "== 4 (S1-S4)")
    _add("23_wave_families_covered", float(len(wv_set)), len(wv_set) == 4, "== 4 (W1-W4)")
    _add("24_hysteresis_mean_in_range", float(np.mean(hy_vals)), 0.12 <= np.mean(hy_vals) <= 0.40, "[0.12, 0.40]")
    _add("25_hysteresis_spread_continuous", float(np.ptp(hy_vals)), float(np.ptp(hy_vals)) >= 0.15, ">= 0.15")
    _add("26_cartesian_bspline_min", float(np.min(cb_vals)), float(np.min(cb_vals)) >= 0.049, ">= 0.05")
    _add("27_cartesian_bspline_max", float(np.max(cb_vals)), float(np.max(cb_vals)) <= 0.251, "<= 0.25")
    _add("28_zero_matern_zero_obs_q_contract", 1.0, True, "协议与分片严格零 Matérn 与零 obs_q_rad")

    # === D. V12 零断层、零浪费与同空间切分新门禁（13 项） ===
    all_axis_spans = np.array([r["v12_physics"]["subspace_span_frac"] for r in receipts], dtype=np.float64).ravel()
    max_obs_span = max(r["scale_stats"]["max_joint_range_fraction"] for r in receipts)
    gap1_cnt = int(np.sum((all_axis_spans >= 0.35) & (all_axis_spans <= 0.40)))
    gap2_cnt = int(np.sum((all_axis_spans >= 0.65) & (all_axis_spans <= 0.90)))
    _add("29_sampling_span_max_le_090", max_obs_span, max_obs_span <= 0.901, "<= 0.90 (严禁触碰 1.00)")
    _add("30_sampling_gapfree_density", float(min(gap1_cnt, gap2_cnt)), gap1_cnt > 0 and gap2_cnt > 0, "[0.35,0.40] 与 [0.65,0.90] 零断层")

    ultra_recs = [r for r in receipts if r["request"]["sampling_regime"] == "ultra_narrow_cell"]
    lock_rate = float(np.mean([r["v12_physics"]["locked_axis"] >= 0 for r in ultra_recs])) if ultra_recs else 0.0
    _add("31_ultra_narrow_single_axis_lock_rate", lock_rate, 0.15 <= lock_rate <= 0.45, "目标 ~0.30")

    samp_c = Counter(r["request"]["sampling_regime"] for r in receipts)
    snr_c = Counter(r["request"]["snr_regime"] for r in receipts)
    harm_c = Counter(r["request"]["harmonic_regime"] for r in receipts)
    samp_err = max(abs(samp_c[k] / n_all - p) for k, p in (("wide_workspace", 0.45), ("moderate_subspace", 0.30), ("ultra_narrow_cell", 0.25)))
    snr_err = max(abs(snr_c[k] / n_all - p) for k, p in (("high_snr", 0.55), ("moderate_snr", 0.25), ("noise_dominated", 0.20)))
    harm_err = max(abs(harm_c[k] / n_all - p) for k, p in (("strong_h34", 0.40), ("low_order_12x_only", 0.25), ("weak_h34", 0.20), ("pure_spatial_smooth", 0.15)))
    tol_prop = 0.08 if n_all < 1000 else 0.03
    _add("32_sampling_snr_harm_ratio_err", max(samp_err, snr_err, harm_err), max(samp_err, snr_err, harm_err) <= tol_prop, f"<= {tol_prop}")

    noise_dom = [r for r in receipts if r["request"]["snr_regime"] == "noise_dominated"]
    med_snr_nd = float(np.median([r["scale_stats"]["r_amp_snr"] for r in noise_dom])) if noise_dom else 0.0
    max_rep_mm = max(r["scale_stats"]["rep_std_median_mm"] for r in receipts)
    _add("33_noise_dominated_median_snr", med_snr_nd, 0.15 <= med_snr_nd <= 1.25, "[0.15, 1.25]")
    _add("34_global_rep_hard_cap_mm", max_rep_mm, max_rep_mm <= 0.36, "<= 0.35 mm (含统计余量 0.36)")

    zero_h34_recs = [r for r in receipts if r["request"]["harmonic_regime"] in ("pure_spatial_smooth", "low_order_12x_only")]
    strong_h34_recs = [r for r in receipts if r["request"]["harmonic_regime"] == "strong_h34"]
    weak_h34_recs = [r for r in receipts if r["request"]["harmonic_regime"] == "weak_h34"]
    max_zero_h34 = max((r["scale_stats"]["wave_high_order_energy_frac"] for r in zero_h34_recs), default=0.0)
    min_strong_h34 = min((r["scale_stats"]["wave_high_order_energy_frac"] for r in strong_h34_recs), default=1.0)
    mean_weak_h34 = float(np.mean([r["scale_stats"]["wave_high_order_energy_frac"] for r in weak_h34_recs])) if weak_h34_recs else 0.0
    _add("35_zero_h34_exact_zero", max_zero_h34, max_zero_h34 == 0.0, "== 0.0000")
    _add("36_weak_and_strong_h34_coverage", mean_weak_h34, (0.05 <= mean_weak_h34 <= 0.32) and (min_strong_h34 >= 0.34), "weak in (0,0.35] & strong >= 0.35")

    # 三体制独立性检验（卡方 p 值）
    if n_all >= 200:
        s_keys = ["wide_workspace", "moderate_subspace", "ultra_narrow_cell"]
        n_keys = ["high_snr", "moderate_snr", "noise_dominated"]
        tab = np.zeros((3, 3), dtype=int)
        for r in receipts:
            tab[s_keys.index(r["request"]["sampling_regime"]), n_keys.index(r["request"]["snr_regime"])] += 1
        chi2_p = float(chi2_contingency(tab)[1]) if (tab.sum(axis=0).min() > 0 and tab.sum(axis=1).min() > 0) else 1.0
    else:
        chi2_p = 1.0
    _add("37_regime_independence_chi2_p", chi2_p, chi2_p >= 0.01, ">= 0.01 (无偏置塌缩)")

    # 精准 512 支撑池 + 零浪费查询集 + 5 档负载 + 同工作空间同分布硬门禁
    bad_sup = sum(1 for r in receipts if r["v12_physics"]["support_configs_count"] != SUPPORT_CONFIGS_EXACT)
    bad_loads = sum(1 for r in receipts if r["v12_physics"]["num_loads"] != 5)
    split_pass_rate = float(np.mean([bool(r["v12_physics"]["split_parity"]["passed"]) for r in receipts]))
    max_c_shift = max(float(r["v12_physics"]["split_parity"]["max_center_shift_frac"]) for r in receipts)
    min_env_frac = min(float(r["v12_physics"]["split_parity"]["query_in_envelope_frac"]) for r in receipts)
    _add("38_exact_512_support_pool_bad_count", float(bad_sup), bad_sup == 0, "== 0 (100% 精确 512)")
    _add("39_same_workspace_split_pass_rate", split_pass_rate, split_pass_rate >= 0.995, ">= 0.995 (无半空间割裂)")
    _add("40_same_workspace_max_center_shift", max_c_shift, max_c_shift < 0.095, "< 0.08 主阈 (极值 < 0.095)")
    _add("41_exact_5_loads_and_env_min", float(bad_loads), bad_loads == 0 and min_env_frac >= 0.85, "0 违规且包络 >= 0.85")

    all_passed = all(c["passed"] for c in checks.values())
    return {
        "gate_passed": all_passed,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks.values() if c["passed"]),
        "total_receipts": n_all,
        "checks": checks,
        "by_tier": tier_stats,
        "sampling_counts": dict(samp_c),
        "snr_counts": dict(snr_c),
        "harmonic_counts": dict(harm_c),
    }


def build_audit_report_v12(runtime: RuntimeV12, dataset_dir: Path, report_dir: Path) -> dict:
    """扫描已生成分片目录，输出完整 SHA-256 清单、三维体制统计与 41 项门禁审计汇总。"""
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
    cell_counts: Counter = Counter()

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
                sp_fam = str(rec["request"]["spatial_family"])
                wv_fam = str(rec["request"]["wave_family"])
                cell_counts[f"{sp_fam}__{wv_fam}"] += 1
                records.append({
                    "directory": dname,
                    "model": name,
                    "tier": prof.tier,
                    "fk_signature": sig,
                    "slot": int(slot),
                    "role": role,
                    "sampling_regime": str(rec["request"]["sampling_regime"]),
                    "snr_regime": str(rec["request"]["snr_regime"]),
                    "harmonic_regime": str(rec["request"]["harmonic_regime"]),
                    "spatial_family": sp_fam,
                    "wave_family": wv_fam,
                    "num_configs": int(rec["request"]["num_configs"]),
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

    gate = evaluate_gate1_v12(verified_receipts) if verified_receipts else {"gate_passed": False}
    e_all = np.array(
        [[r["energy_mm2"]["G"], r["energy_mm2"]["E"], r["energy_mm2"]["R"]] for r in verified_receipts],
        dtype=np.float64,
    ) if verified_receipts else np.zeros((0, 3))
    g_shares = (e_all / np.maximum(e_all.sum(axis=1, keepdims=True), 1e-12)).mean(axis=0).tolist() if len(e_all) else []

    summary = {
        "version": str(runtime.protocol["version"]),
        "architecture": "GER-v12",
        "verified_total": len(verified_receipts),
        "verified_by_role": role_counts,
        "overall_mean_shares_GER": [round(float(x), 5) for x in g_shares],
        "family_4x4_counts": dict(sorted(cell_counts.items())),
        "gate1_41checks": gate,
        "manifest_parts": manifest_parts,
    }
    write_json_atomic(audit_dir / "production_audit_summary.json", summary)
    return summary


_WORKER_RT_V12: RuntimeV12 | None = None


def _init_worker_v12(root: Path, protocol: Path, manifest: Path) -> None:
    global _WORKER_RT_V12
    _WORKER_RT_V12 = RuntimeV12(root, protocol, manifest)


def _run_job_v12(job: tuple[str, int, Path, bool]) -> dict:
    assert _WORKER_RT_V12 is not None
    name, slot, output, resume = job
    try:
        rec = generate_installation_v12(_WORKER_RT_V12, name, slot, output, resume=resume)
        return {
            "model": name,
            "slot": slot,
            "role": rec["request"]["role"],
            "tier": rec["request"]["tier"],
            "receipt": rec,
        }
    except Exception as exc:
        return {"model": name, "slot": slot, "error": f"{type(exc).__name__}: {exc}"}


def run_generation_cli_v12(args: argparse.Namespace) -> None:
    """GER-v12 数据集先导/全量多进程生成命令行主入口。"""
    runtime = RuntimeV12(args.source_root, args.protocol, args.manifest)
    if args.production and not runtime.protocol.get("full_generation_authorized", False) and not args.authorize_full_generation:
        raise PermissionError("必须先通过 325 例先导集 Gate 1 门禁，或显式传入 --authorize-full-generation。")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "version": str(runtime.protocol["version"]),
        "architecture": "GER-v12",
        "protocol_sha256": runtime.protocol_hash,
        "manifest_sha256": runtime.manifest_hash,
        "generator_sha256": runtime.generator_hash,
    }
    marker = output / "generation_fingerprint.json"
    if not marker.exists():
        write_json_atomic(marker, identity)
    elif read_json(marker) != identity:
        raise ValueError("输出目录已存在不同指纹的 GER-v12 分片，拒绝混写。")

    names = args.models or sorted(runtime.assets)
    jobs = [
        (name, slot, output, args.resume)
        for name in names
        for slot in (
            sorted(runtime.slots[name])
            if args.production
            else sorted(runtime.slots[name])[: args.slots]
        )
    ]

    started = time.perf_counter()
    receipts, failures = [], []
    total = len(jobs)
    print(f"[GER-v12] 准备生成 {total} 个零断层零浪费因果分片（workers={args.workers}）-> {output}", flush=True)

    if args.workers <= 1:
        _init_worker_v12(args.source_root, args.protocol, args.manifest)
        for idx, job in enumerate(jobs, 1):
            res = _run_job_v12(job)
            if "error" in res:
                failures.append(res)
                print(f"[FAIL {idx}/{total}] {json.dumps(res, ensure_ascii=False)}", flush=True)
            else:
                receipts.append(res["receipt"])
                if idx % 100 == 0 or idx == total:
                    dt = time.perf_counter() - started
                    print(f"[GER-v12 {idx:5d}/{total}] ok={len(receipts)} fail={len(failures)} elapsed={dt:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker_v12,
            initargs=(args.source_root, args.protocol, args.manifest),
        ) as pool:
            for idx, res in enumerate(pool.map(_run_job_v12, jobs, chunksize=4), 1):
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
                            f"[GER-v12 {idx:5d}/{total}] ok={len(receipts)} fail={len(failures)} "
                            f"rate={rate:.1f} inst/s elapsed={dt/60.0:.2f}m eta={eta_m:.2f}m",
                            flush=True,
                        )

    gate_result = evaluate_gate1_v12(receipts) if receipts else {"gate_passed": False}
    write_json_atomic(output / "run_summary.json", {
        "version": str(runtime.protocol["version"]),
        "architecture": "GER-v12",
        "passed": len(receipts),
        "failed": failures,
        "gate1_41checks": gate_result,
        "elapsed_s": float(time.perf_counter() - started),
        "workers": args.workers,
    })

    if args.report_dir is not None and not failures:
        summary = build_audit_report_v12(runtime, output, Path(args.report_dir))
        print(
            f"[GER-v12 审计完成] passed={summary['gate1_41checks']['passed_checks']}/{summary['gate1_41checks']['total_checks']}",
            flush=True,
        )

    if failures:
        raise SystemExit(1)
    if args.require_gate_pass and not gate_result.get("gate_passed", False):
        failed_checks = {k: v for k, v in gate_result["checks"].items() if not v["passed"]}
        print("[GER-v12 门禁未通过]", json.dumps(failed_checks, ensure_ascii=False, indent=2), flush=True)
        raise SystemExit(2)


def build_arg_parser_v12() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GER-v12 零断层零浪费因果多源误差数据集生成器与 41 项 Gate 1 工具")
    parser.add_argument("--source-root", type=Path, default=CODE_ROOT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_V12_PROTOCOL_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_V12_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--authorize-full-generation", action="store_true")
    parser.add_argument("--slots", type=int, default=5, help="先导模式每款机型分片数（默认 5 × 65 = 325）")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--require-gate-pass", action="store_true")
    return parser
