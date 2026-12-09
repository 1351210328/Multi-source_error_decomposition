"""v5.3.1 expanded validation over the frozen 65 representative assets.

This is a bounded audit. It evaluates 4 independent installations per retained
model, 400 configurations, six loads and three complete R-field repeats. It
never writes observation tensors. Source ratios use the actual TCP four-state
position decomposition, and all three R fields are included.
"""
from __future__ import annotations
import csv, json, sys, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V5 = ROOT / "docs" / "geu_v5"
V52 = ROOT / "docs" / "geu_v5_2"
V521 = ROOT / "docs" / "geu_v5_2_1"
V53 = ROOT / "docs" / "geu_v5_3"
V531 = ROOT / "docs" / "geu_v5_3_1"
sys.path[:0] = [str(V531), str(V521), str(V5), str(V52), str(ROOT)]

from field_cases import models
from candidate_cases import setup_candidate
from geometry import perturb_scaled, geometry_scales
from elastic_candidate import torque_envelope
from geu_v5.installation import MODES, LOADS, LOAD_COM, GRAVITY, deform, rigid
from geu_v5.physics import labels_from_states, chart_exp
from random_field import Field, sample
from observations import labels
from parameterized_cases import load_protocol, protocol_parameters, protocol_sha256

EXCLUDED = {
    "COBOTTA PRO 1300", "KR210 L150", "RS007L", "RS013N", "RS025N",
    "RS080N", "Meca500 R4", "xArm 6", "Z1", "UR10", "COBOTTA PRO 900",
    "RS007N", "JACO² J2N6S300", "TM12",
}
LREF = 1.0982622801092154
LENGTHS = (0.30, 0.36, 0.42, 0.48, 0.54, 0.60)
ALPHA = 0.000275
BETA = 0.0001
DREF = 0.00118
SIGMA_REF = 0.22
SIGMA_ROT = 0.0001
GAMMA = 0.15
CLIP = (0.8, 1.25)
GLOBAL_SEED = 53131


def _load_protocol():
    """Load the sole v5.3.1 protocol with no historical fallback values."""
    path = HERE / "generation_parameter_protocol.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing authoritative protocol: {path}")
    obj = load_protocol(path)
    p = protocol_parameters(obj)
    return {
        "alpha": p["alpha"],
        "beta": p["beta_rad"],
        "dref_rad": p["dref_rad"],
        "sigma_R_ref_mm": p["r_translation_reference_mm"],
        "sigma_R_rotation_rad": p["r_rotation_rad"],
        "gamma": p["r_gamma"],
        "size_clip_min": p["r_size_clip_min"],
        "size_clip_max": p["r_size_clip_max"],
        "length": p["r_length"],
        "source": str(path),
        "protocol_sha256": protocol_sha256(path),
        "raw": obj,
        "covariance_by_model": obj.get("parameters", {}).get("r_covariance_by_model", {}),
    }


def _stiffness(case, dref):
    rng = np.random.default_rng(case.elastic_seed)
    common = rng.uniform(-1.0, 1.0) * np.log(1.25)
    local = rng.uniform(-1.0, 1.0, 6) * np.log(1.12)
    return case.bound / dref * np.exp(common + local)


def _q_grid(case, model_index, slot):
    """Use a reproducible interior Sobol grid, retaining 400 legal points."""
    lo, hi = np.asarray(case.limits[:, 0]), np.asarray(case.limits[:, 1])
    span = hi - lo
    # The 0.06 margin avoids pathological endpoints while retaining broad coverage.
    u = qmc.Sobol(6, scramble=True, seed=GLOBAL_SEED + 1009 * model_index + slot).random(512)
    return lo + (0.06 + 0.88 * u) * span


def _eval_model(model_index, group, model, stage, protocol):
    rows = []
    install = []
    case0 = None
    for slot in range(4):
        try:
            case = setup_candidate(model, group, stage, slot)
            case0 = case
            q_all = _q_grid(case, model_index, slot)
            before, tool = perturb_scaled(case.chain, case.z, protocol["alpha"], protocol["beta"])
            k = _stiffness(case, protocol["dref_rad"])
            # A single vectorized solve is used for each state. Invalid candidates
            # are marked BLOCKED rather than silently filled with random q values.
            d0_pose, d0, s0 = deform(q_all, case.chain, case.chain["before"], case.mass,
                                    case.com, case.rating, k, check_stability=True)
            f11, d1, s1 = deform(q_all, case.chain, before, case.mass, case.com,
                                 case.rating, k, check_stability=True)
            limits = case.limits
            valid = np.ones(len(q_all), dtype=bool)
            valid &= np.all((q_all[:, None, :] >= limits[:, 0]) & (q_all[:, None, :] <= limits[:, 1]), axis=(1, 2))
            valid &= np.all((q_all[:, None, :] + d0 >= limits[:, 0]) & (q_all[:, None, :] + d0 <= limits[:, 1]), axis=(1, 2))
            valid &= np.all((q_all[:, None, :] + d1 >= limits[:, 0]) & (q_all[:, None, :] + d1 <= limits[:, 1]), axis=(1, 2))
            if not bool(valid.all()):
                raise RuntimeError(f"{int((~valid).sum())} configurations violate joint limits")
            q = q_all[:400]
            # Reuse the first 400 solves. q_all is deliberately generated with 512
            # only for endpoint audit. Recompute the retained 400 exactly.
            t00 = np.repeat(rigid(q, case.chain, case.chain["before"])[:, None], 6, axis=1)
            t10 = np.repeat((rigid(q, case.chain, before) @ tool)[:, None], 6, axis=1)
            t01, d0, s0 = deform(q, case.chain, case.chain["before"], case.mass,
                                case.com, case.rating, k, check_stability=True)
            f11, d1, s1 = deform(q, case.chain, before, case.mass, case.com,
                                 case.rating, k, check_stability=True)
            t11 = f11 @ tool
            states = np.stack((t00, t10, t01, t11), axis=-3)
            v, g, e = labels_from_states(states)
            closure = np.max(np.abs(g + e - v[..., 3, :] + v[..., 0, :]))
            if closure > 1e-8:
                raise RuntimeError(f"GE closure {closure:g} exceeds tolerance")
            item = protocol["covariance_by_model"].get(model["label"])
            if item is None:
                raise RuntimeError(f"Missing frozen R covariance for {model['label']}")
            scale = float(item["sigma_translation_mm"])
            cov = np.diag([scale] * 3 + [float(item["sigma_rotation_rad"])] * 3) ** 2
            spec = Field("matern32", tuple(protocol["length"]), tuple(map(tuple, cov)))
            r = sample(q, case.limits, MODES, spec, global_seed=GLOBAL_SEED,
                       representative=case.signature, slot=slot)
            truth, pose = labels(t00, g, e, r)
            # Actual TCP position source decomposition. p11 is the deterministic
            # GE state and pobs is the complete G/E/R observation.
            p00 = states[..., 0, :3, 3]
            p10 = states[..., 1, :3, 3]
            p01 = states[..., 2, :3, 3]
            p11 = states[..., 3, :3, 3]
            pobs = pose[..., :3, 3]
            dg = 0.5 * ((p10 - p00) + (p11 - p01))
            de = 0.5 * ((p01 - p00) + (p11 - p10))
            dr = pobs - p11[:, :, None, :]
            dt = pobs - p00[:, :, None, :]
            close_p = float(np.max(np.abs(dg[:, :, None, :] + de[:, :, None, :] + dr - dt)))
            if close_p > 1e-9:
                raise RuntimeError(f"TCP source closure {close_p:g} exceeds tolerance")
            vals = {
                "G": dg[:, :, None, :], "E": de[:, :, None, :], "R": dr,
                "total": dt,
            }
            energy = {key: float(np.mean(np.sum(value * value, axis=-1))) for key, value in vals.items()}
            rms = {key: 1000 * float(np.sqrt(energy[key])) for key in energy}
            # Chart rotation statistics use the generated six-dimensional labels.
            rot = {"G": float(np.sqrt(np.mean(np.sum(g[..., 3:] ** 2, axis=-1)))),
                   "E": float(np.sqrt(np.mean(np.sum(e[..., 3:] ** 2, axis=-1)))),
                   "R": float(np.sqrt(np.mean(np.sum(r[..., 3:] ** 2, axis=-1)))),
                   "total": float(np.sqrt(np.mean(np.sum(truth["total"][..., 3:] ** 2, axis=-1))))}
            den = energy["G"] + energy["E"] + energy["R"]
            row = {
                "model": model["label"], "signature": group["signature"], "structure": group["structure"],
                "partition": group["partition"], "slot": slot, "configurations": 400,
                "conditions": 2400, "observations": 7200, "chain_length_m": geometry_scales(case.chain)["global_m"],
                "r_scale": scale, "sigma_R_translation_mm": scale,
                "sigma_R_rotation_rad": float(item["sigma_rotation_rad"]), "G_position_rms_mm": rms["G"],
                "E_position_rms_mm": rms["E"], "R_position_rms_mm": rms["R"],
                "total_position_rms_mm": rms["total"], "G_rotation_rms_rad": rot["G"],
                "E_rotation_rms_rad": rot["E"], "R_rotation_rms_rad": rot["R"],
                "total_rotation_rms_rad": rot["total"], "P_G": energy["G"] / den,
                "P_E": energy["E"] / den, "P_R": energy["R"] / den,
                "max_joint_deflection_rad": float(max(np.max(np.abs(d0)), np.max(np.abs(d1)))),
                "stability_min": float(min(s0["scaled_tangent_min_eigenvalue"], s1["scaled_tangent_min_eigenvalue"])),
                "equilibrium_residual": float(max(s0["normalized_residual"], s1["normalized_residual"])),
                "tcp_closure_max_m": close_p, "solver_status": "PASS",
            }
            install.append(row)
        except Exception as exc:
            install.append({"model": model["label"], "signature": group["signature"],
                            "structure": group["structure"], "partition": group["partition"],
                            "slot": slot, "configurations": 0, "conditions": 0, "observations": 0,
                            "solver_status": "BLOCKED", "failure_reason": type(exc).__name__ + ": " + str(exc)})
    return install


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def main():
    protocol = _load_protocol()
    stage_rows = [json.loads(x) for x in (V521.parent / "geu_v5_1" / "stage_mass.jsonl").read_text(encoding="utf8").splitlines()]
    stage_by_path = {x["path"]: x for x in stage_rows}
    manifest = json.loads((V531 / "split_manifest_v531.json").read_text(encoding="utf8"))
    frozen = {item["model"]: item for item in manifest["models"]}
    all_entries = models()
    entries = []
    for group, model in all_entries:
        item = frozen.get(model["label"])
        if item is not None:
            if item["signature"] != group["signature"] or item["structure"] != group["structure"]:
                raise RuntimeError(f"Frozen signature mismatch for {model['label']}")
            entries.append((group, model))
    if len(entries) != 65:
        raise RuntimeError(f"Expected 65 frozen retained models, got {len(entries)}")
    all_install = []
    for idx, (group, model) in enumerate(entries):
        print(f"[{idx+1:02d}/65] {model['label']}", flush=True)
        all_install.extend(_eval_model(idx, group, model, stage_by_path[group["path"]], protocol))
    _write_csv(HERE / "installation_variability.csv", all_install)
    ok = [r for r in all_install if r.get("solver_status") == "PASS"]
    model_rows = []
    for name in sorted({r["model"] for r in all_install}):
        rows = [r for r in ok if r["model"] == name]
        if not rows:
            model_rows.append({"model": name, "validation_status": "BLOCKED", "validated_installations": 0})
            continue
        def mean(k): return float(np.mean([r[k] for r in rows]))
        energies = {k: float(np.mean([(r[k + "_position_rms_mm"] / 1000) ** 2 for r in rows]))
                    for k in ("G", "E", "R")}
        den = sum(energies.values())
        model_rows.append({
            "model": name, "signature": rows[0]["signature"], "structure": rows[0]["structure"],
            "partition": rows[0]["partition"], "validated_installations": len(rows),
            "expected_installations": 4, "configurations": len(rows) * 400,
            "conditions": len(rows) * 2400, "observations": len(rows) * 7200,
            "chain_length_m": mean("chain_length_m"), "R_sigma_translation_mm": mean("sigma_R_translation_mm"),
            "G_position_rms_mm": mean("G_position_rms_mm"), "E_position_rms_mm": mean("E_position_rms_mm"),
            "R_position_rms_mm": mean("R_position_rms_mm"), "total_position_rms_mm": mean("total_position_rms_mm"),
            "P_G": energies["G"] / den, "P_E": energies["E"] / den, "P_R": energies["R"] / den,
            "P_R_min": min(r["P_R"] for r in rows), "P_R_max": max(r["P_R"] for r in rows),
            "max_joint_deflection_rad": max(r["max_joint_deflection_rad"] for r in rows),
            "min_stability_scaled": min(r["stability_min"] for r in rows),
            "max_equilibrium_residual": max(r["equilibrium_residual"] for r in rows),
            "solver_failures": 4 - len(rows),
            "validation_status": "PASS" if len(rows) == 4 else "PARTIAL",
        })
    _write_csv(HERE / "expanded_validation_results.csv", model_rows)
    all_model = [r for r in model_rows if r.get("validation_status") in {"PASS", "PARTIAL"}]
    mean_pr = float(np.mean([r["P_R"] for r in all_model])) if all_model else float("nan")
    max_pr_row = max(all_model, key=lambda x: x["P_R"]) if all_model else {}
    ratio_rows = [{"model": r["model"], "validated_installations": r["validated_installations"],
                   "G_position_rms_mm": r.get("G_position_rms_mm", ""), "E_position_rms_mm": r.get("E_position_rms_mm", ""),
                   "R_position_rms_mm": r.get("R_position_rms_mm", ""), "total_position_rms_mm": r.get("total_position_rms_mm", ""),
                   "P_G": r.get("P_G", ""), "P_E": r.get("P_E", ""), "P_R": r.get("P_R", ""),
                   "P_R_max_installation": r.get("P_R_max", ""), "status": r.get("validation_status", "BLOCKED")} for r in model_rows]
    _write_csv(HERE / "source_ratio_analysis.csv", ratio_rows)
    # Only valid model rows contribute to the equal-model mean. This is explicitly
    # an audit statistic and cannot authorize production when rows are blocked.
    summary = {
        "models_expected": 65, "models_validated": len(all_model),
        "installations_expected": 260, "installations_validated": len(ok),
        "configurations_validated": len(ok) * 400, "conditions_validated": len(ok) * 2400,
        "observations_validated": len(ok) * 7200, "equal_model_mean_P_R": mean_pr,
        "max_model_P_R": max_pr_row.get("P_R"), "max_model": max_pr_row.get("model"),
        "max_model_limit": 0.275, "all_models_within_limit": bool(all_model) and all(r["P_R"] <= 0.275 for r in all_model),
        "all_installations_pass": len(ok) == 65 * 4,
        "parameters": protocol, "source_decomposition": "TCP position four-state Shapley plus observed-minus-p11 R",
        "production_authorized": False,
    }
    (HERE / "expanded_validation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    report = ["# v5.3.2 R来源比例与65代表扩大验证", "", f"验证模型 {len(all_model)}/65，安装 {len(ok)}/260。", "",
              "统计使用每安装三张完整R场，六种负载共享同一重复的R值。G/E采用四态TCP位置分摊，R为观测位置减去p11。", "",
              f"有效型号等权平均 P_R = {mean_pr:.6f}。当前最大型号 P_R = {max_pr_row.get('P_R')}（{max_pr_row.get('model','')}）。目标上限为0.275。", "",
              "任何模型或安装失败都会阻断正式生产，验证摘要不构成全量生产授权。"]
    (HERE / "source_ratio_report.md").write_text("\n".join(report) + "\n", encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()





