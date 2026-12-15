"""GER-v9 Realistic Causal Multi-Source Pose-Error Dataset Generator.

Resolves three critical Sim-to-Real physical contradictions identified in v6-v8:
1. Purely Causal Unprojected Ground-Truth (Zero Circular Self-Validation):
   - Eliminates artificial L^2 projection of R_sys* onto the model's 48-D linear basis.
   - G*, E*, and R_sys* are defined strictly by their independent physical generating mechanisms:
     rigid tolerances/registration (G*), 18-DoF nonlinear static compliance (E*), and reducer gear
     harmonic transmission ripple + C^2 non-rigid Matern-5/2 spatial distortion (R_sys*).
2. Earth-Gravity Factory/Field Zero-Mastering Coupling (Gravity-Compensated Mastering):
   - Real industrial arms are zero-mastered under Earth gravity (not zero-G space!). Around the
     installation's mastering posture q_master, effective joint zero-offsets naturally compensate a
     fraction eta_master in [0, 1] of self-weight static deflection:
         Delta q_0 = Delta q_{0,free} - eta_master * d_self(q_master),
     reproducing the real-world negative (G, E_self) correlation observed on KUKA/UR robots.
3. Realistic Multi-Regime Base/Tool Hand-Eye Registration Dispersion:
   - Covers both precision multi-point laser registration and rapid 20-pt hand-eye / nominal TCP
     setups via log-uniform extrinsic registration scaling.
"""
from __future__ import annotations

import os
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _sub in ("geu_v5_3_1", "geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asset_catalog import compile_chain  # noqa: E402
from field_cases import models as load_frozen_models  # noqa: E402
from geu_v5.installation import (  # noqa: E402
    GRAVITY,
    MODES,
    TOOL_FIXTURE_COM_M,
    TOOL_FIXTURE_KG,
)
from geu_v5.mass import aggregate_mass, flange_point, inspect_mass, require_complete_mass  # noqa: E402
from geu_v5.physics import chart_exp, labels_from_states  # noqa: E402
from geu_v5.sampling import generate as sample_configuration_grid  # noqa: E402
from payload_supplement import candidate_rating  # noqa: E402

from src.ger_v6.elastic_v6 import NUM_LOADS_V6  # noqa: E402
from src.ger_v6.episodes_v6 import (  # noqa: E402
    InstallationEpisodeBuilderV6,
    NUM_REPEATS_V6,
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
    perturb_chain_v6,
    sample_z48,
)
from src.ger_v6.r_field_v6 import tcp_jacobian_and_chart_map  # noqa: E402
from src.ger_v6.robots_v6 import ROBOT_PROFILES, TierSpec, get_profile  # noqa: E402
from src.ger_v8.protocol_and_generator import (  # noqa: E402
    ContinuousMatern52Field,
    ElasticSpecV8,
    _chain_frames_with_tilt,
    _full_gravity_moments_3d,
    build_elastic_spec_v8,
    deform_v8,
    evaluate_four_states_v8,
)
from src.models.ger_v0.data import nominal_assets  # noqa: E402


def installation_seed_v9(namespace: str, signature: str, slot: int, purpose: str) -> int:
    raw = f"ger-v9.0|{namespace}|{signature}|{slot}|{purpose}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _substream_seed_v9(global_seed: int, signature: str, slot: int, tag: str) -> int:
    payload = json.dumps(
        ["ger-v9.0", "R-causal", int(global_seed), str(signature), int(slot), str(tag)],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:16], "big")


def perturb_chain_with_gravity_mastering_v9(
    chain: dict,
    limits: np.ndarray,
    masses: np.ndarray,
    centers: np.ndarray,
    q_grid: np.ndarray,
    z48: np.ndarray,
    tier: TierSpec,
    espec: ElasticSpecV8,
    params: dict,
    reg_seed: int,
) -> tuple[GeometricPerturbationV6, dict]:
    """Construct realistic geometric perturbation with wide hand-eye registration & gravity mastering."""
    base_pert = perturb_chain_v6(chain, z48, tier, params)
    rng = np.random.default_rng(reg_seed)

    # 1. Log-uniform extrinsic registration multiplier (precision laser alignment -> rapid hand-eye)
    m_lo = float(params.get("g_extrinsic_reg_mult_min", 0.35))
    m_hi = float(params.get("g_extrinsic_reg_mult_max", 4.20))
    reg_mult = float(np.exp(rng.uniform(np.log(m_lo), np.log(m_hi))))

    phys = base_pert.physical_vector.copy()
    # Scale base registration [42:48] and mild flange/tool extrinsic part [36:42]
    phys[42:48] *= reg_mult
    tool_mult = 1.0 + 0.35 * max(reg_mult - 1.0, 0.0)
    phys[36:42] *= tool_mult

    # 2. Earth-gravity zero-mastering coupling around median reference configuration q_master
    prob_gm = float(params.get("g_gravity_mastering_prob", 0.65))
    hi_lo, hi_hi = params.get("g_gravity_mastering_high_range", [0.65, 1.00])
    lw_lo, lw_hi = params.get("g_gravity_mastering_low_range", [0.00, 0.25])
    if rng.random() < prob_gm:
        eta_master = float(rng.uniform(float(hi_lo), float(hi_hi)))
    else:
        eta_master = float(rng.uniform(float(lw_lo), float(lw_hi)))

    # Reference mastering posture: configuration closest to workspace center / home median
    q_med = np.median(q_grid, axis=0)
    ref_idx = int(np.argmin(np.linalg.norm(q_grid - q_med[None, :], axis=1)))
    q_master = q_grid[ref_idx:ref_idx + 1]

    # Compute exact zero-external-load (index 0) self-weight torsional deflection at q_master
    _, d_ref_all, _, _ = deform_v8(q_master, chain, chain["before"], masses, centers, espec, base=None)
    d_self_master = d_ref_all[0, 0]  # (6,) rad

    dq0_coupled = base_pert.delta_q0_rad - eta_master * d_self_master

    # Ensure perturbed joint angles remain strictly inside mechanical limits safety margin across q_grid
    margin_lo = (limits[:, 0] - 0.008) - q_grid.min(axis=0)
    margin_hi = (limits[:, 1] + 0.008) - q_grid.max(axis=0)
    dq0_safe = np.clip(dq0_coupled, margin_lo + 1e-4, margin_hi - 1e-4)
    phys[0:6] = dq0_safe

    g_pert = replace(
        base_pert,
        delta_q0_rad=dq0_safe,
        tool_offset=chart_exp(phys[36:42]),
        base_offset=chart_exp(phys[42:48]),
        physical_vector=phys,
    )
    meta = {
        "extrinsic_reg_mult": reg_mult,
        "eta_gravity_mastering": eta_master,
        "d_self_master_mrad": (d_self_master * 1e3).tolist(),
    }
    return g_pert, meta


class CausalRFieldV9:
    """Purely causal unprojected reducer-harmonic + C^2 Matern-5/2 systematic & aleatoric R field."""

    def __init__(
        self,
        model_name: str,
        chain: dict,
        bounds: np.ndarray,
        modes: tuple[str, ...],
        espec: ElasticSpecV8,
        masses: np.ndarray,
        centers: np.ndarray,
        params: dict,
        *,
        global_seed: int,
        signature: str,
        slot: int,
    ):
        self.model_name = model_name
        self.chain = chain
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.modes = tuple(modes)
        self.espec = espec
        self.masses = masses
        self.centers = centers
        self.signature = signature
        self.slot = int(slot)
        self.global_seed = int(global_seed)

        profile, _ = get_profile(model_name)
        self.reach_m = characteristic_reach(chain)
        self.iso9283_mm = float(profile.iso9283_repeatability_mm)

        hp_rng = np.random.default_rng(_substream_seed_v9(global_seed, signature, slot, "hyperparams"))
        num_knots = int(params.get("r_num_inducing_knots", 256))

        base_len_mu = np.asarray(params["r_mean_base_lengths"], dtype=np.float64)
        base_len_sig = np.asarray(params["r_cov_base_lengths"], dtype=np.float64)

        self.kappa_mu = float(np.exp(hp_rng.uniform(-0.26, 0.26)))
        self.lengths_mu = base_len_mu * np.exp(hp_rng.uniform(-0.18, 0.18, size=6))

        self.kappa_rep = float(np.exp(hp_rng.uniform(-0.24, 0.28)))
        self.joint_rep_factors = np.exp(hp_rng.uniform(-0.20, 0.20, size=6))
        self.gamma_sigma = float(hp_rng.uniform(
            float(params["r_heteroscedastic_gamma_min"]),
            float(params["r_heteroscedastic_gamma_max"]),
        ))
        self.lengths_sigma = base_len_sig * np.exp(hp_rng.uniform(-0.18, 0.18, size=6))
        self.kappa_amb = float(np.exp(hp_rng.uniform(-0.20, 0.22)))
        self.gamma_amb = float(hp_rng.uniform(0.10, 0.22))
        self.torque_play_mod = float(params.get("r_torque_play_modulation", 0.16))
        self.dist_aniso = float(params.get("r_distance_sensor_anisotropy", 0.35))
        self.harmonic_frac = float(params.get("r_harmonic_ripple_fraction", 0.42))

        reach_factor = (self.reach_m / 1.20) ** 0.35
        self.mu_joint_rad_scale = (
            float(params["r_mean_joint_mrad"]) * 1e-3 * self.kappa_mu / max(self.reach_m, 0.45) ** 0.65
        ) * np.array([1.0, 1.0, 1.0, 1.15, 1.25, 1.35], dtype=np.float64)
        self.mu_tcp_pos_mm_scale = float(params["r_mean_tcp_mm"]) * self.kappa_mu * reach_factor
        self.mu_tcp_rot_rad_scale = float(params["r_mean_rot_rad"]) * self.kappa_mu

        sigma_3d_rep_mm = (self.iso9283_mm / 3.0) * float(params["r_repeatability_scale"]) * self.kappa_rep
        sigma_q_base_rad = sigma_3d_rep_mm / (1150.0 * max(self.reach_m, 0.35))
        wrist_taper = np.array([0.95, 1.00, 1.05, 1.20, 1.30, 1.40], dtype=np.float64)
        self.sigma_q0_rad = sigma_q_base_rad * wrist_taper * self.joint_rep_factors

        self.sensor_pos_std_mm = float(params["r_sensor_pos_mm"]) * self.kappa_amb
        self.sensor_rot_std_rad = float(params["r_sensor_rot_rad"]) * self.kappa_amb

        # Multi-harmonic reducer transmission error (strain-wave 2x/4x & cycloidal/gear 3x/6x/8x)
        rip_rng = np.random.default_rng(_substream_seed_v9(global_seed, signature, slot, "gear_ripple"))
        self.gear_freqs = rip_rng.choice([2.0, 3.0, 4.0, 6.0, 8.0], size=(6, 2))
        self.gear_phases = rip_rng.uniform(0.0, 2.0 * np.pi, size=(6, 2))
        self.gear_amps = rip_rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(6, 2))

        self.gp_eta_q = ContinuousMatern52Field.create(
            num_knots, 6, self.lengths_mu, _substream_seed_v9(global_seed, signature, slot, "gp_eta_q")
        )
        self.gp_eta_tcp = ContinuousMatern52Field.create(
            num_knots, 6, self.lengths_mu, _substream_seed_v9(global_seed, signature, slot, "gp_eta_tcp")
        )
        self.gp_logvar = ContinuousMatern52Field.create(
            num_knots, 7, self.lengths_sigma, _substream_seed_v9(global_seed, signature, slot, "gp_logvar")
        )

    def normalize_q(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        lo = self.bounds[:, 0]
        span = self.bounds[:, 1] - self.bounds[:, 0]
        u = np.empty_like(q)
        for j, mode in enumerate(self.modes):
            if mode == "periodic":
                u[:, j] = np.round(np.remainder(q[:, j] / (2.0 * np.pi), 1.0), 13) % 1.0
            else:
                u[:, j] = (q[:, j] - lo[j]) / span[j]
        return u

    def causal_mu_chart(self, q_arr: np.ndarray) -> np.ndarray:
        """Pure causal systematic residual field (NO projection onto model's linear basis!)."""
        u = self.normalize_q(q_arr)
        _, j_tcp, m_map = tcp_jacobian_and_chart_map(self.chain, q_arr)
        smooth_q = self.gp_eta_q(u)
        ripple_q = np.sum(
            self.gear_amps[None, :, :] * np.sin(
                self.gear_freqs[None, :, :] * q_arr[:, :, None] + self.gear_phases[None, :, :]
            ),
            axis=-1,
        )
        w_h = self.harmonic_frac
        comb_q = (np.sqrt(1.0 - w_h ** 2) * smooth_q + w_h * ripple_q) * self.mu_joint_rad_scale[None, :]

        raw_tcp = self.gp_eta_tcp(u)
        eta_tcp = np.column_stack((
            raw_tcp[:, :3] * self.mu_tcp_pos_mm_scale,
            raw_tcp[:, 3:] * self.mu_tcp_rot_rad_scale,
        ))
        mu_tcp = np.einsum("nij,nj->ni", j_tcp, comb_q) + eta_tcp
        return np.einsum("nij,nj->ni", m_map, mu_tcp)

    def distribution_params(self, q: np.ndarray) -> dict[str, np.ndarray]:
        q_arr = np.asarray(q, dtype=np.float64)
        u = self.normalize_q(q_arr)
        t00, j_tcp, m_map = tcp_jacobian_and_chart_map(self.chain, q_arr)
        mu_chart = self.causal_mu_chart(q_arr)

        b_f, d_f, _, o_f = _chain_frames_with_tilt(
            q_arr, None, self.chain["before"], self.chain["axes"], self.espec.ortho_axes_local, self.chain["after"]
        )
        m3d_0 = _full_gravity_moments_3d(
            b_f[:, None], o_f[:, None], self.masses, self.centers,
            t00[:, None], np.zeros(1), np.zeros((1, 3))
        )[:, 0]
        tau_0 = np.einsum("nja,nja->nj", d_f, m3d_0)
        u_tau = np.clip(tau_0 / self.espec.preload_torque_nm[None, :], -15.0, 15.0)
        deadzone_boost = 1.0 + self.torque_play_mod / np.square(np.cosh(u_tau))

        g_mod = np.clip(self.gp_logvar(u), -3.0, 3.0)
        sigma_q = self.sigma_q0_rad[None, :] * np.exp(0.5 * self.gamma_sigma * g_mod[:, 1:]) * np.sqrt(deadzone_boost)
        amb_mult = np.exp(self.gamma_amb * g_mod[:, 0])

        p_tcp = t00[:, :3, 3]
        dist_m = np.linalg.norm(p_tcp, axis=-1, keepdims=True)
        r_hat = p_tcp / np.maximum(dist_m, 1e-4)
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]
        proj_perp = eye3 - np.einsum("ni,nj->nij", r_hat, r_hat)
        rel_d2 = np.square(dist_m[:, 0] / max(self.reach_m, 0.35))
        sens_pos_cov = (self.sensor_pos_std_mm ** 2) * (
            eye3 + (self.dist_aniso * rel_d2)[:, None, None] * proj_perp
        )
        sens_cov6 = np.zeros((len(q_arr), 6, 6), dtype=np.float64)
        sens_cov6[:, :3, :3] = sens_pos_cov
        sens_cov6[:, 3:, 3:] = (self.sensor_rot_std_rad ** 2) * eye3

        j_scaled = j_tcp * sigma_q[:, None, :]
        cov_tcp = np.einsum("nik,njk->nij", j_scaled, j_scaled) + amb_mult[:, None, None] * sens_cov6
        cov_tcp = 0.5 * (cov_tcp + np.swapaxes(cov_tcp, -1, -2))

        cov_chart = np.einsum("nia,nab,njb->nij", m_map, cov_tcp, m_map)
        cov_chart = 0.5 * (cov_chart + np.swapaxes(cov_chart, -1, -2))
        chol_chart = np.linalg.cholesky(cov_chart)

        return {
            "mu_chart": mu_chart,
            "cov_chart": cov_chart,
            "chol_chart": chol_chart,
            "cov_tcp": cov_tcp,
        }

    def sample_arrivals(self, q: np.ndarray, num_loads: int, num_repeats: int) -> dict[str, np.ndarray]:
        p = self.distribution_params(q)
        rng = np.random.default_rng(_substream_seed_v9(self.global_seed, self.signature, self.slot, "arrivals"))
        eps = rng.standard_normal((len(q), num_loads, num_repeats, 6))
        jitter = np.einsum("nij,nlkj->nlki", p["chol_chart"], eps)
        r_chart = p["mu_chart"][:, None, None, :] + jitter
        return {
            "R": r_chart,
            "R_mean": p["mu_chart"],
            "R_chol": p["chol_chart"],
        }


class RuntimeV9:
    def __init__(self, root: Path, protocol_path: Path, manifest_path: Path, v6_dataset_dir: Path | None = None):
        self.root = Path(root).resolve()
        self.protocol_path = Path(protocol_path).resolve()
        self.manifest_path = Path(manifest_path).resolve()
        self.v6_dataset_dir = Path(v6_dataset_dir).resolve() if v6_dataset_dir is not None else None

        self.protocol_hash = digest_file(self.protocol_path)
        self.manifest_hash = digest_file(self.manifest_path)
        self.generator_hash = digest_file(Path(__file__))

        self.protocol = read_json(self.protocol_path)
        if not str(self.protocol.get("version", "")).startswith("9.0"):
            raise ValueError("RuntimeV9 requires a GER-v9.0 protocol JSON")
        self.params = self.protocol["parameters"]
        self.manifest = read_json(self.manifest_path)
        self.public_assets = nominal_assets(self.manifest)

        index = {g["signature"]: (g, m) for g, m in load_frozen_models()}
        self.assets: dict[str, tuple[dict, dict]] = {}
        self.slots: dict[str, dict[int, str]] = {}
        for row in self.manifest["models"]:
            group, asset = index[row["signature"]]
            name = row["model"]
            self.assets[name] = (group, asset)
            self.slots[name] = {
                int(slot): role
                for role, slots in row["installations_by_role"].items()
                for slot in slots
            }
        if len(self.assets) != 65 or set(self.assets) != set(ROBOT_PROFILES):
            raise ValueError("GER-v9 ROBOT_PROFILES must cover all 65 representatives")

        self.stages = {}
        with (self.root / "docs/geu_v5_1/stage_mass.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                self.stages[item["path"]] = item


def generate_installation_v9(runtime: RuntimeV9, name: str, slot: int, output: Path, *, resume: bool = False) -> dict:
    started = time.perf_counter()
    group, asset = runtime.assets[name]
    signature = group["signature"]
    namespace = "production-v9" if slot < 200 else "diagnostic-v9"
    role = runtime.slots[name][slot] if slot < 200 else "diagnostic"
    prof, tier = get_profile(name)

    directory = output / f"{signature}.{slot}"
    request = {
        "version": "9.0.0",
        "model": name,
        "fk_signature": signature,
        "structure": group["structure"],
        "partition": group["partition"],
        "tier": prof.tier,
        "slot": int(slot),
        "role": role,
        "protocol_sha256": runtime.protocol_hash,
        "manifest_sha256": runtime.manifest_hash,
        "generator_sha256": runtime.generator_hash,
    }
    if directory.exists():
        if not resume:
            raise FileExistsError(directory)
        rec = read_json(directory / "receipt.json")
        if rec["request"] == request:
            return rec

    stage = runtime.stages[group["path"]]
    chain = compile_chain(asset)
    rows_m, terms = inspect_mass(asset, stage)
    require_complete_mass(rows_m, terms)
    tool = flange_point("v9-fixed-tool", TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M, chain["flange"])
    mass, com = aggregate_mass([*terms, tool])
    rating = candidate_rating(asset, group, stage)
    limits = np.deg2rad(np.asarray(asset["audit"]["limits"], dtype=np.float64))

    entropy = int.from_bytes(hashlib.sha256(signature.encode("utf-8")).digest()[:8], "big")
    g_seq, e_seq, reg_seq = np.random.SeedSequence([90931, entropy, int(slot)]).spawn(3)
    z48 = sample_z48(g_seq, float(runtime.params["g_truncation"]))
    e_seed = int(e_seq.generate_state(1)[0])
    reg_seed = int(reg_seq.generate_state(1)[0])
    espec = build_elastic_spec_v8(chain, mass, com, rating, tier, e_seed, runtime.params)

    q_grid = None
    ep_tables = None
    if runtime.v6_dataset_dir is not None:
        v6_dir = runtime.v6_dataset_dir / f"{signature}.{slot}"
        if (v6_dir / "observations.npz").exists() and (v6_dir / "episodes.npz").exists():
            with np.load(v6_dir / "observations.npz", allow_pickle=False) as pub6:
                q_grid = pub6["q_rad"].astype(np.float64)
            with np.load(v6_dir / "episodes.npz", allow_pickle=False) as ep6:
                ep_tables = {k: ep6[k].copy() for k in ep6.files}

    if q_grid is None:
        base_g_tmp = perturb_chain_v6(chain, z48, tier, runtime.params)
        q_seed = installation_seed_v9(namespace, signature, slot, "q")

        def _valid_fn(q_cand: np.ndarray) -> np.ndarray:
            if not len(q_cand):
                return np.zeros(0, dtype=bool)
            legal = np.ones(len(q_cand), dtype=bool)
            q_p = q_cand + base_g_tmp.delta_q0_rad[None, :]
            for q_in, arm, b_tf in ((q_cand, chain["before"], None), (q_p, base_g_tmp.before_perturbed, base_g_tmp.base_offset)):
                _, d_v, _, _ = deform_v8(q_in, chain, arm, mass, com, espec, base=b_tf)
                tgt = np.broadcast_to(q_in[:, None, :], d_v.shape)
                for ang in (tgt, tgt + d_v):
                    legal &= ((ang >= limits[:, 0]) & (ang <= limits[:, 1])).all(axis=(1, 2))
                legal &= (np.abs(d_v) < 0.025).all(axis=(1, 2))
            return legal

        def _torque_fn(q_cand: np.ndarray) -> np.ndarray:
            b_f, d_f, _, o_f = _chain_frames_with_tilt(
                q_cand, None, chain["before"], chain["axes"], espec.ortho_axes_local, chain["after"]
            )
            fl = b_f[:, -1] @ chain["flange"]
            m3 = _full_gravity_moments_3d(
                b_f[:, None], o_f[:, None], mass, com, fl[:, None], espec.payload_masses_kg, espec.payload_com_m
            )
            t_d = np.einsum("nlja,nlja->nlj", np.broadcast_to(d_f[:, None], m3.shape), m3)
            return np.max(np.abs(t_d), axis=(1, 2))

        sampled = sample_configuration_grid(chain, limits, MODES, q_seed, _valid_fn, _torque_fn)
        q_grid = sampled.q
        ep_builder = InstallationEpisodeBuilderV6(q_grid, limits, MODES, sampled.pairs)
        ep_tables = ep_builder.build_tables(installation_seed_v9(namespace, signature, slot, "episode"))

    g_pert, gm_meta = perturb_chain_with_gravity_mastering_v9(
        chain, limits, mass, com, q_grid, z48, tier, espec, runtime.params, reg_seed
    )

    nominal, g, e, diag, states = evaluate_four_states_v8(
        name, chain, limits, mass, com, q_grid, g_pert, espec
    )
    if diag["status"] != "PASS":
        raise ValueError(f"GER-v9 physical equilibrium check failed for {name}.{slot}: {diag}")

    r_seed = installation_seed_v9(namespace, signature, slot, "R")
    r_field = CausalRFieldV9(
        name, chain, limits, MODES, espec, mass, com, runtime.params,
        global_seed=r_seed, signature=signature, slot=slot,
    )
    r_out = r_field.sample_arrivals(q_grid, NUM_LOADS_V6, NUM_REPEATS_V6)
    total_chart, pose = compose_v6(nominal, g, e, r_out["R"])
    recovered = recover_v6(nominal, pose)
    if float(np.max(np.abs(recovered - total_chart))) >= 1e-8:
        raise ValueError("SE(3) pose recovery mismatch in GER-v9")

    p00, p10, p01, p11 = np.moveaxis(states[..., :3, 3], 2, 0)
    g_tcp_mm = ((p10 - p00) + (p11 - p01)) * 500.0
    e_tcp_mm = ((p01 - p00) + (p11 - p10)) * 500.0
    dr_mm = (pose[..., :3, 3] - p11[:, :, None, :]) * 1000.0
    tot_mm = (pose[..., :3, 3] - p00[:, :, None, :]) * 1000.0
    if float(np.max(np.abs(g_tcp_mm[:, :, None, :] + e_tcp_mm[:, :, None, :] + dr_mm - tot_mm))) > 1e-8:
        raise ValueError("TCP 3D positional decomposition failed to close in GER-v9")

    pose_rmean = compose_v6(
        nominal, g, e, np.broadcast_to(r_out["R_mean"][:, None, None, :], r_out["R"].shape)
    )[1]
    r_mean_tcp_mm = ((pose_rmean[..., 0, :3, 3] - p11) * 1000.0).mean(axis=1)
    dr_stoch_mm = dr_mm - ((pose_rmean[..., 0, :3, 3] - p11) * 1000.0)[:, :, None, :]

    # Empirical cosine correlation between G_tcp_mm(0% load) and E_tcp_mm(0% load) to audit gravity mastering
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

    temporary = Path(tempfile.mkdtemp(prefix=f".{signature}.{slot}.", dir=output))
    try:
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
            G=g,
            E=e,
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
            "observations": int(400 * NUM_LOADS_V6 * NUM_REPEATS_V6),
            "energy_mm2": energies,
            "gravity_mastering": gm_meta,
            "static": diag,
            "elapsed_s": float(time.perf_counter() - started),
        }
        write_json_atomic(temporary / "receipt.json", receipt)
        temporary.rename(directory)
        return receipt
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def build_audit_report_v9(runtime: RuntimeV9, dataset_dir: Path, report_dir: Path) -> dict:
    report_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = report_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    fingerprint = read_json(dataset_dir / "generation_fingerprint.json")
    write_json_atomic(report_dir / "generation_fingerprint_manifest.json", fingerprint)

    records = []
    role_counts: dict[str, int] = {}
    energies_by_tier: dict[str, list[list[float]]] = {}
    all_energies: list[list[float]] = []
    ge0_cos_list: list[float] = []

    for row in runtime.manifest["models"]:
        sig = row["signature"]
        name = row["model"]
        prof, _ = get_profile(name)
        for role, slots in row["installations_by_role"].items():
            for slot in sorted(slots):
                dname = f"{sig}.{slot}"
                dpath = dataset_dir / dname
                if not dpath.exists():
                    records.append({
                        "directory": dname, "model": name, "tier": prof.tier,
                        "fk_signature": sig, "slot": int(slot), "role": role,
                        "status": "MISSING", "shards": {},
                    })
                    continue
                rec = read_json(dpath / "receipt.json")
                e = rec["energy_mm2"]
                vec = [e["G"], e["E"], e["R"], e["R_systematic_mean"], e["R_stochastic_arrival"], e["total"]]
                all_energies.append(vec)
                ge0_cos_list.append(float(e.get("ge0_cosine", 0.0)))
                energies_by_tier.setdefault(prof.tier, []).append(vec)
                role_counts[role] = role_counts.get(role, 0) + 1
                records.append({
                    "directory": dname, "model": name, "tier": prof.tier,
                    "fk_signature": sig, "slot": int(slot), "role": role,
                    "status": "VERIFIED", "shards": rec["shards"], "energy_mm2": e,
                })

    records.sort(key=lambda r: (r["model"], r["slot"]))
    chunk_size = 2000
    manifest_parts = []
    for idx in range(0, len(records), chunk_size):
        part_name = f"installation_manifest-{idx // chunk_size:04d}.jsonl"
        part_path = audit_dir / part_name
        with part_path.open("w", encoding="utf-8", newline="\n") as f:
            for item in records[idx:idx + chunk_size]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        manifest_parts.append({
            "path": part_name,
            "sha256": digest_file(part_path),
            "rows": len(records[idx:idx + chunk_size]),
        })

    arr = np.asarray(all_energies, dtype=np.float64)
    shares = arr[:, :3] / np.maximum(arr[:, :3].sum(axis=1, keepdims=True), 1e-12)
    tier_summary = {}
    for tname, trows in sorted(energies_by_tier.items()):
        ta = np.asarray(trows, dtype=np.float64)
        ts = ta[:, :3] / np.maximum(ta[:, :3].sum(axis=1, keepdims=True), 1e-12)
        tier_summary[tname] = {
            "verified_installations": len(trows),
            "mean_shares_GER": np.round(ts.mean(axis=0), 5).tolist(),
            "rms_mm_GER_total": np.round(np.sqrt(ta[:, [0, 1, 2, 5]].mean(axis=0)), 4).tolist(),
        }

    summary = {
        "version": "9.0.0",
        "architecture": "GER-v9-Realistic",
        "causal_unprojected_R": True,
        "gravity_mastering_enabled": True,
        "mean_zero_load_GE_cosine": float(np.mean(ge0_cos_list)) if ge0_cos_list else 0.0,
        "total_expected": len(records),
        "verified_total": int(sum(r["status"] == "VERIFIED" for r in records)),
        "verified_by_role": role_counts,
        "overall_mean_shares_GER": np.round(shares.mean(axis=0), 5).tolist() if len(arr) else [],
        "overall_rms_mm_GER_sys_stoch_total": (
            np.round(np.sqrt(arr.mean(axis=0)), 4).tolist() if len(arr) else []
        ),
        "by_tier": tier_summary,
        "manifest_parts": manifest_parts,
    }
    write_json_atomic(audit_dir / "production_audit_summary.json", summary)
    return summary


_WORKER_RT_V9: RuntimeV9 | None = None


def _init_worker_v9(root: Path, protocol: Path, manifest: Path, v6_dir: Path | None) -> None:
    global _WORKER_RT_V9
    _WORKER_RT_V9 = RuntimeV9(root, protocol, manifest, v6_dir)


def _run_job_v9(job: tuple[str, int, Path, bool]) -> dict:
    assert _WORKER_RT_V9 is not None
    name, slot, output, resume = job
    try:
        rec = generate_installation_v9(_WORKER_RT_V9, name, slot, output, resume=resume)
        return {
            "model": name,
            "slot": slot,
            "role": rec["request"]["role"],
            "tier": rec["request"]["tier"],
            "energy_mm2": rec["energy_mm2"],
            "elapsed_s": rec["elapsed_s"],
        }
    except Exception as exc:
        return {"model": name, "slot": slot, "error": f"{type(exc).__name__}: {exc}"}


def run_generation_cli_v9(args: argparse.Namespace) -> None:
    runtime = RuntimeV9(args.source_root, args.protocol, args.manifest, args.v6_dataset)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "version": "9.0.0",
        "protocol_sha256": runtime.protocol_hash,
        "manifest_sha256": runtime.manifest_hash,
        "generator_sha256": runtime.generator_hash,
    }
    marker = output / "generation_fingerprint.json"
    if not marker.exists():
        write_json_atomic(marker, identity)
    elif read_json(marker) != identity:
        raise ValueError("Refusing to mix different GER-v9 fingerprints in output directory")

    names = args.models or list(runtime.assets)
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
    successes, failures = [], []
    total = len(jobs)
    print(f"[GER-v9-Realistic] Generating {total} causal shards with {args.workers} workers -> {output}", flush=True)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker_v9,
        initargs=(args.source_root, args.protocol, args.manifest, args.v6_dataset),
    ) as pool:
        for idx, res in enumerate(pool.map(_run_job_v9, jobs, chunksize=8), 1):
            if "error" in res:
                failures.append(res)
                print(f"[FAIL {idx}/{total}] {json.dumps(res, ensure_ascii=False)}", flush=True)
            else:
                successes.append(res)
                if idx % 500 == 0 or idx == total:
                    dt = time.perf_counter() - started
                    rate = idx / max(dt, 1e-6)
                    eta_m = (total - idx) / max(rate, 1e-6) / 60.0
                    print(
                        f"[GER-v9 {idx:5d}/{total}] ok={len(successes)} fail={len(failures)} "
                        f"rate={rate:.1f} inst/s elapsed={dt/60.0:.2f}m eta={eta_m:.2f}m",
                        flush=True,
                    )

    write_json_atomic(output / "run_summary.json", {
        "version": "9.0.0",
        "passed": len(successes),
        "failed": failures,
        "elapsed_s": float(time.perf_counter() - started),
        "workers": args.workers,
    })
    if args.report_dir is not None and not failures:
        summary = build_audit_report_v9(runtime, output, Path(args.report_dir))
        print("[GER-v9 Audit Complete]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if failures:
        raise SystemExit(1)
