"""Reproducible v5.3.1 calibration using raw UR5 observations.

The objective is evaluated on the actual UR5 USD chain and the 727 recorded
joint configurations.  It is intentionally small and auditable.  It does not
launch the 400-configuration production sweep.
"""
from __future__ import annotations

import csv
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent.parent
DOCS = ROOT / "docs"
V521 = DOCS / "geu_v5_2_1"
V52 = DOCS / "geu_v5_2"
V5 = DOCS / "geu_v5"
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT), str(V521), str(V52), str(V5)]

from field_sampling import sample  # noqa: E402
from geu_v5.installation import MODES  # noqa: E402
from random_field import Field  # noqa: E402
from observations import labels  # noqa: E402
from parameterized_cases import ge_case, load_protocol  # noqa: E402
from representatives import load_representatives  # noqa: E402
from candidate_cases import setup_candidate  # noqa: E402
from geometry import geometry_scales  # noqa: E402


REAL_FILE = PROJECT / "03_数据与实验" / "数据集" / "UR5_all.csv"
STAGE_FILE = DOCS / "geu_v5_1" / "stage_mass.jsonl"
SNAPSHOT = V5 / "evidence" / "usd_snapshot.json.gz"
MANIFEST = V5 / "split_manifest.json"


def read_real(path: Path = REAL_FILE):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    q = np.asarray([[float(row[str(i)]) for i in range(1, 7)] for row in rows])
    q = np.deg2rad(q)
    err = np.asarray([[float(row["x-real"]) - float(row["x"]),
                       float(row["y-real"]) - float(row["y"]),
                       float(row["z-real"]) - float(row["z"])] for row in rows])
    n = np.linalg.norm(err, axis=1)
    return q, {
        "RMS": float(np.sqrt(np.mean(n * n))),
        "P50": float(np.percentile(n, 50)),
        "P90": float(np.percentile(n, 90)),
        "P95": float(np.percentile(n, 95)),
        "rows": len(rows),
        "source": str(path),
    }


def load_ur5_case(slot=0):
    entries = load_representatives(MANIFEST, V5 / "evidence" / "usd_snapshot.json.gz")
    (group, model), = [item for item in entries if item[1]["label"] == "UR5"]
    stages = [json.loads(line) for line in STAGE_FILE.read_text(encoding="utf-8").splitlines()]
    stage = next(item for item in stages if item["path"] == group["path"])
    return setup_candidate(model, group, stage, slot)


def _stats(values):
    n = np.linalg.norm(values, axis=-1).reshape(-1)
    return {"RMS": float(np.sqrt(np.mean(n * n))),
            "P50": float(np.percentile(n, 50)),
            "P90": float(np.percentile(n, 90)),
            "P95": float(np.percentile(n, 95))}


def _field(case, params, q, gamma):
    chain_length = geometry_scales(case.chain)["global_m"]
    lref = float(params["r_reference_length_m"])
    scale = float(np.clip((chain_length / lref) ** gamma,
                          params["r_size_clip_min"], params["r_size_clip_max"]))
    sigma = np.asarray([params["r_translation_reference_mm"] * scale] * 3
                       + [params["r_rotation_rad"]] * 3)
    covariance = tuple(map(tuple, np.diag(sigma * sigma)))
    spec = Field("matern32", tuple(params["r_length"]), covariance)
    return sample(q, case.limits, MODES, spec, global_seed=53102,
                  representative=case.signature, slot=case.slot), scale, sigma


def evaluate(case, q, protocol, *, gamma=None):
    """Run actual G/E solve and complete three-repeat R field on all q."""
    cfg = copy.deepcopy(protocol)
    params = cfg["parameters"]
    if gamma is not None:
        params["r_gamma"] = float(gamma)
    t00, g, e, diagnostics, states = ge_case(case, q, cfg,
                                              return_states=True)
    r, scale, sigma = _field(case, params, q, float(params["r_gamma"]))
    truth, poses = labels(t00, g, e, r)
    nominal = states[:, :, 0, :3, 3]
    p10 = states[:, :, 1, :3, 3] - nominal
    p01 = states[:, :, 2, :3, 3] - nominal
    p11 = states[:, :, 3, :3, 3] - nominal
    pobs = poses[:, :, :, :3, 3] - nominal[:, :, None, :]
    # TCP Shapley source diagnostics.  R is the actual observation increment.
    p_g = 0.5 * (p10 + (p11 - p01))
    p_e = 0.5 * (p01 + (p11 - p10))
    p_r = pobs - p11[:, :, None, :]
    total = pobs
    stat = _stats(total)
    ag = float(np.mean(np.sum(p_g * p_g, axis=-1)))
    ae = float(np.mean(np.sum(p_e * p_e, axis=-1)))
    ar = float(np.mean(np.sum(p_r * p_r, axis=-1)))
    den = ag + ae + ar
    ratio = {"PG": ag / den, "PE": ae / den, "PR": ar / den}
    diagnostics.update({"r_size_scale": scale,
                        "r_sigma_translation_mm": float(sigma[0]),
                        "r_sigma_rotation_rad": float(sigma[3]),
                        "G_position_rms_mm": _stats(p_g)["RMS"] * 1000,
                        "E_position_rms_mm": _stats(p_e)["RMS"] * 1000,
                        "R_position_rms_mm": _stats(p_r)["RMS"] * 1000,
                        "total_position_rms_mm": stat["RMS"] * 1000,
                        "PG": ratio["PG"], "PE": ratio["PE"], "PR": ratio["PR"]})
    # Real CSV XYZ is mm.  chart and stage transforms are m internally.
    return {**stat, **{f"{k}_mm": v * 1000 for k, v in stat.items()},
            **diagnostics}, truth


def objective(stats, real):
    weights = {"RMS": .40, "P50": .20, "P90": .20, "P95": .20}
    real_loss = sum(weights[key] * np.log(stats[key + "_mm"] / real[key]) ** 2
                    for key in weights)
    ratio_loss = (float(stats["PR"]) - .20) ** 2
    max_penalty = max(0.0, float(stats["PR"]) - .275) ** 2 * 100.0
    # The source ratio is a soft design target, while the per-model cap is hard.
    return float(real_loss + ratio_loss + max_penalty), float(real_loss), float(ratio_loss), float(max_penalty)


def main():
    protocol_path = OUT / "generation_parameter_protocol.json"
    protocol = load_protocol(protocol_path)
    q, real = read_real()
    case = load_ur5_case(0)
    candidates = []
    # A small deterministic search.  The actual ge_case + R field is evaluated
    # for every row.  No post-hoc output scaling is performed.
    for alpha in (0.00020, 0.000275, 0.00035, 0.00050):
        for dref in (0.0008, 0.00118, 0.0016, 0.0024):
            for sigma in (0.15, 0.22, 0.30, 0.40):
                for gamma in (0.0, 0.15, 0.30):
                    cfg = copy.deepcopy(protocol)
                    cfg["parameters"].update(alpha=alpha, dref_rad=dref,
                                              r_translation_reference_mm=sigma,
                                              r_gamma=gamma)
                    try:
                        stats, _ = evaluate(case, q, cfg)
                        loss, real_loss, ratio_loss, max_penalty = objective(stats, real)
                        candidates.append({
                            "alpha": alpha, "beta_rad": cfg["parameters"]["beta_rad"],
                            "dref_rad": dref, "sigma_R_ref_mm": sigma,
                            "gamma": gamma, "loss": loss,
                            "real_loss": real_loss, "ratio_loss": ratio_loss,
                            "max_ratio_penalty": max_penalty,
                            **{k: stats[k] for k in ("RMS_mm", "P50_mm", "P90_mm", "P95_mm",
                                                      "G_position_rms_mm", "E_position_rms_mm",
                                                      "R_position_rms_mm", "total_position_rms_mm",
                                                      "PG", "PE", "PR", "solver_status")},
                            "status": "PASS" if stats["solver_status"] == "PASS" and stats["PR"] <= .275 else "FAIL",
                        })
                    except Exception as exc:
                        candidates.append({"alpha": alpha, "beta_rad": cfg["parameters"]["beta_rad"],
                                           "dref_rad": dref, "sigma_R_ref_mm": sigma,
                                           "gamma": gamma, "loss": float("inf"),
                                           "status": "FAIL", "error": str(exc)})
    valid = [row for row in candidates if row["status"] == "PASS"]
    if not valid:
        raise RuntimeError("No physically valid calibration candidate")
    selected = min(valid, key=lambda row: (row["loss"], abs(row["PR"] - .20)))
    for row in candidates:
        row["selected"] = row is selected
    with (OUT / "parameter_calibration_results.csv").open("w", encoding="utf-8", newline="") as f:
        fields = sorted({key for row in candidates for key in row})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(candidates)
    selected_cfg = copy.deepcopy(protocol)
    selected_cfg["parameters"].update(alpha=selected["alpha"],
                                       dref_rad=selected["dref_rad"],
                                       r_translation_reference_mm=selected["sigma_R_ref_mm"],
                                       r_gamma=selected["gamma"])
    selected_cfg["calibration"].update(status="TECHNICALLY_VALIDATED_SYNTHETIC_CANDIDATE",
                                        real_targets=real,
                                        selected_loss=selected["loss"],
                                        selected_stats=selected,
                                        protocol_sha256=__import__("hashlib").sha256(protocol_path.read_bytes()).hexdigest())
    (OUT / "calibration_selected.json").write_text(json.dumps(selected_cfg, ensure_ascii=False,
                                                                indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8")
    (OUT / "ur5_calibration_target.json").write_text(json.dumps(real, indent=2) + "\n",
                                                      encoding="utf-8")
    print(json.dumps({"selected": selected, "real": real, "candidate_count": len(candidates)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
