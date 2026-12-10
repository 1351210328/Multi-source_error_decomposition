"""GER-v6 Production & Diagnostic Dataset Generator + Cryptographic Audit Manifest Builder.

Preserves all v5.3.2 historical files untouched while generating the upgraded GER-v6 dataset:
- 65 robot models x 200 installations = 13,000 installations (or diagnostic slots >= 200)
- 400 configurations x 8 [0%-80%] loads x 3 independent physical arrivals = 9,600 obs/installation
- Installation-unique R distribution-parameter field q -> (mu_R(q), Sigma_R(q)) saved alongside
  independent arrival realizations in truth.npz
- Thread-guarded multiprocessing for fast, clean multi-core server execution.
"""
from __future__ import annotations

import os
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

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
    LOAD_SCREEN,
    MODES,
    TOOL_FIXTURE_COM_M,
    TOOL_FIXTURE_KG,
)
from geu_v5.mass import aggregate_mass, flange_point, inspect_mass, require_complete_mass  # noqa: E402
from geu_v5.physics import chain_frames, gravity_torques  # noqa: E402
from geu_v5.sampling import generate as sample_configuration_grid  # noqa: E402
from geu_v5.tasks import BUDGETS  # noqa: E402
from payload_supplement import candidate_rating  # noqa: E402

from src.ger_v6.elastic_v6 import (  # noqa: E402
    ElasticInstallationSpecV6,
    LOAD_FRACTIONS_V6,
    NUM_LOADS_V6,
    build_elastic_spec_v6,
    deform_v6,
    evaluate_four_states_v6,
    load_screen_v6,
)
from src.ger_v6.episodes_v6 import (  # noqa: E402
    InstallationEpisodeBuilderV6,
    NUM_REPEATS_V6,
    compose_v6,
    recover_v6,
)
from src.ger_v6.geometry_v6 import (  # noqa: E402
    GeometricPerturbationV6,
    characteristic_reach,
    perturb_chain_v6,
    sample_z48,
)
from src.ger_v6.r_field_v6 import InstallationRFieldV6  # noqa: E402
from src.ger_v6.robots_v6 import ROBOT_PROFILES, TierSpec, get_profile  # noqa: E402


def digest_file(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_npz_exclusive(path: Path, **data: np.ndarray) -> None:
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)
        stream.flush()
        os.fsync(stream.fileno())


def installation_seed_v6(namespace: str, signature: str, slot: int, purpose: str) -> int:
    raw = f"ger-v6.0|{namespace}|{signature}|{slot}|{purpose}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


@dataclass
class InstallationCaseV6:
    model: str
    signature: str
    structure: str
    partition: str
    tier_name: str
    tier: TierSpec
    iso9283_mm: float
    slot: int
    chain: dict
    limits: np.ndarray
    mass: np.ndarray
    com: np.ndarray
    rating: float
    g_pert: GeometricPerturbationV6
    espec: ElasticInstallationSpecV6


class RuntimeV6:
    """Validated execution context for GER-v6 dataset generation."""

    def __init__(self, root: Path, protocol_path: Path, manifest_path: Path):
        self.root = Path(root).resolve()
        self.protocol_path = Path(protocol_path).resolve()
        self.manifest_path = Path(manifest_path).resolve()
        self.protocol_hash = digest_file(self.protocol_path)
        self.manifest_hash = digest_file(self.manifest_path)
        self.generator_hash = digest_file(Path(__file__))
        self.r_sampler_hash = digest_file(Path(__file__).parent / "r_field_v6.py")

        self.protocol = read_json(self.protocol_path)
        if not str(self.protocol.get("version", "")).startswith("6.0"):
            raise ValueError("RuntimeV6 requires a GER-v6.0 protocol JSON")
        self.params = self.protocol["parameters"]
        self.manifest = read_json(self.manifest_path)
        recipe = self.manifest["recipe"]
        if list(BUDGETS) != recipe["support_budgets"]:
            raise ValueError("Support budgets differ from frozen BUDGETS contract")
        if [
            recipe["installations_per_representative"],
            recipe["configurations_per_installation"],
            recipe["loads_per_configuration"],
            recipe["repeats_per_condition"],
        ] != [200, 400, NUM_LOADS_V6, NUM_REPEATS_V6]:
            raise ValueError("Manifest recipe does not match GER-v6 (200, 400, 8, 3)")

        index = {g["signature"]: (g, m) for g, m in load_frozen_models()}
        self.assets: dict[str, tuple[dict, dict]] = {}
        self.slots: dict[str, dict[int, str]] = {}
        partitions = {"ID": set(), "OOD": set()}
        for row in self.manifest["models"]:
            group, asset = index[row["signature"]]
            for key in ("path", "structure", "partition"):
                if group[key] != row[key]:
                    raise ValueError(f"Frozen registry mismatch for {row['model']}: {key}")
            name = row["model"]
            if name != asset["label"] or name in self.assets:
                raise ValueError(f"Unexpected or duplicate model representative: {name}")
            partitions[row["partition"]].add(row["structure"])
            self.assets[name] = (group, asset)
            roles = {
                int(slot): role
                for role, slots in row["installations_by_role"].items()
                for slot in slots
            }
            if sorted(roles) != list(range(200)):
                raise ValueError(f"Invalid production slots for {name}")
            self.slots[name] = roles

        if len(self.assets) != 65 or set(self.assets) != set(ROBOT_PROFILES):
            raise ValueError("GER-v6 ROBOT_PROFILES must cover all 65 representatives exactly")
        if partitions["ID"] & partitions["OOD"] or len(partitions["ID"] | partitions["OOD"]) != 57:
            raise ValueError("Invalid ID/OOD structure cluster partition")

        self.stages = {}
        with (self.root / "docs/geu_v5_1/stage_mass.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                self.stages[item["path"]] = item

    def build_case(self, name: str, slot: int) -> InstallationCaseV6:
        group, asset = self.assets[name]
        stage = self.stages[group["path"]]
        chain = compile_chain(asset)
        rows_m, terms = inspect_mass(asset, stage)
        require_complete_mass(rows_m, terms)
        tool = flange_point("v6-fixed-tool", TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M, chain["flange"])
        mass, com = aggregate_mass([*terms, tool])
        rating = candidate_rating(asset, group, stage)
        limits = np.deg2rad(np.asarray(asset["audit"]["limits"], dtype=float))
        prof, tier = get_profile(name)

        entropy = int.from_bytes(hashlib.sha256(group["signature"].encode("utf-8")).digest()[:8], "big")
        g_seq, e_seq = np.random.SeedSequence([60521, entropy, int(slot)]).spawn(2)
        z48 = sample_z48(g_seq, float(self.params["g_truncation"]))
        g_pert = perturb_chain_v6(chain, z48, tier, self.params)
        e_seed = int(e_seq.generate_state(1)[0])
        espec = build_elastic_spec_v6(chain, mass, com, rating, tier, e_seed, self.params)

        return InstallationCaseV6(
            model=name,
            signature=group["signature"],
            structure=group["structure"],
            partition=group["partition"],
            tier_name=prof.tier,
            tier=tier,
            iso9283_mm=prof.iso9283_repeatability_mm,
            slot=int(slot),
            chain=chain,
            limits=limits,
            mass=mass,
            com=com,
            rating=rating,
            g_pert=g_pert,
            espec=espec,
        )


def sample_full_grid_v6(case: InstallationCaseV6, q_seed: int):
    """Sample 400 stratified configurations (global/local/boundary/high_torque/IK) legal in all 4 states & 8 loads."""
    chain = case.chain
    g_pert = case.g_pert
    espec = case.espec

    def valid(q_cand: np.ndarray) -> np.ndarray:
        if not len(q_cand):
            return np.zeros(0, dtype=bool)
        legal = np.ones(len(q_cand), dtype=bool)
        q_pert = q_cand + g_pert.delta_q0_rad[None, :]

        for q_in, arm, base in (
            (q_cand, chain["before"], None),
            (q_pert, g_pert.before_perturbed, g_pert.base_offset),
        ):
            _, delta, _ = deform_v6(
                q_in, chain, arm, case.mass, case.com, espec, base=base, check_stability=False
            )
            target = np.broadcast_to(q_in[:, None, :], delta.shape)
            for angle in (target, target + delta):
                legal &= ((angle >= case.limits[:, 0]) & (angle <= case.limits[:, 1])).all(axis=(1, 2))
                if case.model in LOAD_SCREEN:
                    legal &= load_screen_v6(case.model, chain, angle, arm, espec, base)[0].all(axis=1)
            legal &= (np.abs(delta) < 0.015).all(axis=(1, 2))
        return legal

    def torque_score(q_cand: np.ndarray) -> np.ndarray:
        body, axis, origin = chain_frames(q_cand, chain["before"], chain["axes"], chain["after"])
        flange = body[:, -1] @ chain["flange"]
        tau = gravity_torques(
            body[:, None], axis[:, None], origin[:, None],
            case.mass, case.com, flange[:, None],
            espec.payload_masses_kg, espec.payload_com_m, GRAVITY,
        )
        return np.max(np.abs(tau), axis=(1, 2))

    grid = sample_configuration_grid(chain, case.limits, MODES, q_seed, valid, torque_score)
    if not grid.metrics["complete"]:
        raise ValueError(f"Incomplete GER-v6 sampling quotas for {case.model}.{case.slot}: {grid.metrics['counts']}")
    return grid


def generate_physics_v6(
    runtime: RuntimeV6,
    case: InstallationCaseV6,
    q: np.ndarray,
    r_seed: int,
):
    """Evaluate 4-state G/E physics and installation-unique R distribution field + arrival realizations."""
    nominal, g, e, diag, states = evaluate_four_states_v6(
        case.model, case.chain, case.limits, case.mass, case.com, q, case.g_pert, case.espec
    )
    if diag["status"] != "PASS":
        raise ValueError(f"GER-v6 static physical audit failed for {case.model}.{case.slot}: {diag}")

    r_field = InstallationRFieldV6(
        case.model,
        case.chain,
        case.limits,
        MODES,
        runtime.params,
        global_seed=r_seed,
        signature=case.signature,
        slot=case.slot,
    )
    r_out = r_field.sample_arrivals(q, NUM_LOADS_V6, NUM_REPEATS_V6)
    total_chart, pose = compose_v6(nominal, g, e, r_out["R"])
    recovered = recover_v6(nominal, pose)
    if float(np.max(np.abs(recovered - total_chart))) >= 1e-8:
        raise ValueError("SE(3) pose does not reconstruct left-chart total labels")

    # Verify exact TCP 3D positional closure and compute physical TCP energy decomposition (mm^2)
    p00, p10, p01, p11 = np.moveaxis(states[..., :3, 3], 2, 0)  # each (400, 8, 3) in metres
    dg_mm = ((p10 - p00) + (p11 - p01)) * 500.0
    de_mm = ((p01 - p00) + (p11 - p10)) * 500.0
    dr_mm = (pose[..., :3, 3] - p11[:, :, None, :]) * 1000.0
    tot_mm = (pose[..., :3, 3] - p00[:, :, None, :]) * 1000.0
    if float(np.max(np.abs(dg_mm[:, :, None, :] + de_mm[:, :, None, :] + dr_mm - tot_mm))) > 1e-8:
        raise ValueError("TCP 3D positional source decomposition failed to close")

    # Decompose R's TCP energy into systematic field mean mu_R(q) vs stochastic per-arrival fluctuation
    pose_mean = compose_v6(
        nominal, g, e, np.broadcast_to(r_out["R_mean"][:, None, None, :], r_out["R"].shape)
    )[1]
    dr_sys_mm = (pose_mean[..., 0, :3, 3] - p11) * 1000.0
    dr_stoch_mm = dr_mm - dr_sys_mm[:, :, None, :]

    energies = {
        "G": float(np.mean(np.sum(dg_mm ** 2, axis=-1))),
        "E": float(np.mean(np.sum(de_mm ** 2, axis=-1))),
        "R": float(np.mean(np.sum(dr_mm ** 2, axis=-1))),
        "R_systematic_mean": float(np.mean(np.sum(dr_sys_mm ** 2, axis=-1))),
        "R_stochastic_arrival": float(np.mean(np.sum(dr_stoch_mm ** 2, axis=-1))),
        "total": float(np.mean(np.sum(tot_mm ** 2, axis=-1))),
    }
    truth = {
        "G": g,
        "E": e,
        "R": r_out["R"],
        "R_mean": r_out["R_mean"],
        "R_chol": r_out["R_chol"],
        "total": total_chart,
    }
    return nominal, truth, pose, diag, r_field, energies


def validate_shard_v6(directory: Path, receipt: dict | None = None) -> dict:
    """Verify cryptographic hashes, tensor shapes, finiteness, and exact tangent closure of a GER-v6 shard."""
    receipt = receipt or read_json(directory / "receipt.json")
    for fname, expected in receipt["shards"].items():
        if digest_file(directory / fname) != expected:
            raise ValueError(f"Shard checksum mismatch: {directory / fname}")

    with np.load(directory / "observations.npz", allow_pickle=False) as public, np.load(
        directory / "truth.npz", allow_pickle=False
    ) as truth:
        if set(public.files) != {"q_rad", "nominal_m", "pose_m", "payload_kg", "payload_com_m"}:
            raise ValueError("Unexpected observation fields in GER-v6 shard")
        if set(truth.files) != {"G", "E", "R", "R_mean", "R_chol", "total"}:
            raise ValueError("Unexpected truth fields in GER-v6 shard")
        if (
            public["q_rad"].shape != (400, 6)
            or public["nominal_m"].shape != (400, NUM_LOADS_V6, 4, 4)
            or public["pose_m"].shape != (400, NUM_LOADS_V6, NUM_REPEATS_V6, 4, 4)
            or public["payload_kg"].shape != (NUM_LOADS_V6,)
            or public["payload_com_m"].shape != (NUM_LOADS_V6, 3)
            or truth["G"].shape != (400, NUM_LOADS_V6, 6)
            or truth["E"].shape != (400, NUM_LOADS_V6, 6)
            or truth["R"].shape != (400, NUM_LOADS_V6, NUM_REPEATS_V6, 6)
            or truth["R_mean"].shape != (400, 6)
            or truth["R_chol"].shape != (400, 6, 6)
        ):
            raise ValueError("Invalid tensor shapes in GER-v6 shard")
        if not all(np.isfinite(public[k]).all() for k in public.files) or not all(
            np.isfinite(truth[k]).all() for k in truth.files
        ):
            raise ValueError("Non-finite values found in GER-v6 shard")
        total = truth["G"][:, :, None, :] + truth["E"][:, :, None, :] + truth["R"]
        if not np.allclose(total, truth["total"], rtol=0.0, atol=1e-12):
            raise ValueError("Tangent G + E + R closure mismatch in truth.npz")
    return receipt


def generate_installation_v6(
    runtime: RuntimeV6,
    name: str,
    slot: int,
    output: Path,
    *,
    resume: bool = False,
) -> dict:
    """Generate and atomically publish one complete GER-v6 installation shard."""
    started = time.perf_counter()
    group, _ = runtime.assets[name]
    namespace = "production-v6" if slot < 200 else "diagnostic-v6"
    role = runtime.slots[name][slot] if slot < 200 else "diagnostic"
    signature = group["signature"]
    prof, _ = get_profile(name)

    seeds = {
        purpose: installation_seed_v6(namespace, signature, slot, purpose)
        for purpose in ("q", "R", "episode")
    }
    request = {
        "version": "6.0.0",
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
        "r_sampler_sha256": runtime.r_sampler_hash,
        "seeds": seeds,
    }

    directory = output / f"{signature}.{slot}"
    if directory.exists():
        if not resume:
            raise FileExistsError(directory)
        receipt = validate_shard_v6(directory)
        if receipt["request"] != request:
            raise ValueError(f"Refusing to resume {directory} with changed generation inputs")
        return receipt

    case = runtime.build_case(name, slot)
    grid = sample_full_grid_v6(case, seeds["q"])
    nominal, truth, pose, diag, r_field, energies = generate_physics_v6(
        runtime, case, grid.q, seeds["R"]
    )
    ep_builder = InstallationEpisodeBuilderV6(grid.q, case.limits, MODES, grid.pairs)
    episodes = ep_builder.build_tables(seeds["episode"])

    temporary = Path(tempfile.mkdtemp(prefix=f".{signature}.{slot}.", dir=output))
    try:
        write_npz_exclusive(
            temporary / "observations.npz",
            q_rad=grid.q,
            nominal_m=nominal,
            pose_m=pose,
            payload_kg=case.espec.payload_masses_kg,
            payload_com_m=case.espec.payload_com_m,
        )
        write_npz_exclusive(temporary / "truth.npz", **truth)
        write_npz_exclusive(temporary / "episodes.npz", **episodes)
        shards = {p.name: digest_file(p) for p in sorted(temporary.iterdir())}
        receipt = {
            "request": request,
            "shards": shards,
            "observations": int(400 * NUM_LOADS_V6 * NUM_REPEATS_V6),
            "energy_mm2": energies,
            "bytes": int(sum(p.stat().st_size for p in temporary.iterdir())),
            "sample": grid.metrics,
            "static": diag,
            "G_physical_48": case.g_pert.physical_vector.tolist(),
            "R_field_summary": r_field.summary_metadata(),
            "elapsed_s": float(time.perf_counter() - started),
        }
        write_json_atomic(temporary / "receipt.json", receipt)
        validate_shard_v6(temporary, receipt)
        try:
            temporary.rename(directory)
        except OSError:
            if not directory.exists():
                raise
            committed = validate_shard_v6(directory)
            if committed["request"] != request or committed["shards"] != shards:
                raise
            return committed
        return receipt
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def write_parameter_mapping_csv(runtime: RuntimeV6, output: Path) -> None:
    rows = []
    for name in runtime.assets:
        case = runtime.build_case(name, 0)
        rows.append({
            "model": name,
            "tier": case.tier_name,
            "partition": case.partition,
            "fk_signature": case.signature,
            "reach_m": round(characteristic_reach(case.chain), 4),
            "payload_rating_kg": case.rating,
            "moving_mass_with_fixture_kg": round(float(case.mass.sum()), 4),
            "iso9283_repeatability_mm": case.iso9283_mm,
            "rated_torque_bound_Nm": json.dumps(np.round(case.espec.rated_torque_bound_nm, 3).tolist()),
            "sample_K_slot0_Nm_rad": json.dumps(np.round(case.espec.stiffness_nm_rad, 1).tolist()),
            "sample_lost_motion_slot0_mrad": json.dumps(
                np.round(case.espec.lost_motion_rad * 1e3, 4).tolist()
            ),
            "payload_schedule_kg": json.dumps(np.round(case.espec.payload_masses_kg, 4).tolist()),
        })
    with (output / "parameter_mapping_v6.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bind_output_v6(runtime: RuntimeV6, output: Path) -> dict:
    identity = {
        "version": "6.0.0",
        "protocol_sha256": runtime.protocol_hash,
        "manifest_sha256": runtime.manifest_hash,
        "generator_sha256": runtime.generator_hash,
        "r_sampler_sha256": runtime.r_sampler_hash,
    }
    marker = output / "generation_fingerprint.json"
    if not marker.exists():
        write_json_atomic(marker, identity)
    elif read_json(marker) != identity:
        raise ValueError("Refusing to mix different GER-v6 dataset fingerprints in output directory")
    return identity


def build_audit_report_v6(runtime: RuntimeV6, dataset_dir: Path, report_dir: Path) -> dict:
    """Build cryptographic installation_manifest-*.jsonl and summary report matching audited reader rules."""
    report_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = report_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    fingerprint = read_json(dataset_dir / "generation_fingerprint.json")
    write_json_atomic(report_dir / "generation_fingerprint_manifest.json", fingerprint)

    records = []
    role_counts: dict[str, int] = {}
    energies_by_tier: dict[str, list[list[float]]] = {}
    all_energies: list[list[float]] = []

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
                        "directory": dname,
                        "model": name,
                        "tier": prof.tier,
                        "fk_signature": sig,
                        "slot": int(slot),
                        "role": role,
                        "status": "MISSING",
                        "shards": {},
                    })
                    continue
                receipt = validate_shard_v6(dpath)
                e = receipt["energy_mm2"]
                vec = [e["G"], e["E"], e["R"], e["R_systematic_mean"], e["R_stochastic_arrival"], e["total"]]
                all_energies.append(vec)
                energies_by_tier.setdefault(prof.tier, []).append(vec)
                role_counts[role] = role_counts.get(role, 0) + 1
                records.append({
                    "directory": dname,
                    "model": name,
                    "tier": prof.tier,
                    "fk_signature": sig,
                    "slot": int(slot),
                    "role": role,
                    "status": "VERIFIED",
                    "shards": receipt["shards"],
                    "energy_mm2": e,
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
        manifest_parts.append({"path": part_name, "sha256": digest_file(part_path), "rows": len(records[idx:idx + chunk_size])})

    arr = np.asarray(all_energies, dtype=float)
    shares = arr[:, :3] / np.maximum(arr[:, :3].sum(axis=1, keepdims=True), 1e-12)
    tier_summary = {}
    for tname, trows in sorted(energies_by_tier.items()):
        ta = np.asarray(trows, dtype=float)
        ts = ta[:, :3] / np.maximum(ta[:, :3].sum(axis=1, keepdims=True), 1e-12)
        tier_summary[tname] = {
            "verified_installations": len(trows),
            "mean_shares_GER": np.round(ts.mean(axis=0), 5).tolist(),
            "rms_mm_GER_total": np.round(np.sqrt(ta[:, [0, 1, 2, 5]].mean(axis=0)), 4).tolist(),
        }

    summary = {
        "version": "6.0.0",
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


_WORKER_RUNTIME: RuntimeV6 | None = None


def _init_worker(root: Path, protocol: Path, manifest: Path) -> None:
    global _WORKER_RUNTIME
    _WORKER_RUNTIME = RuntimeV6(root, protocol, manifest)


def _run_job(job: tuple[str, int, Path, bool]) -> dict:
    assert _WORKER_RUNTIME is not None
    name, slot, output, resume = job
    try:
        rec = generate_installation_v6(_WORKER_RUNTIME, name, slot, output, resume=resume)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/generation_parameter_protocol.v6.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--start", type=int, default=21000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    runtime = RuntimeV6(args.source_root, args.protocol, args.manifest)
    if args.audit_only:
        if args.report_dir is None:
            parser.error("--audit-only requires --report-dir")
        summary = build_audit_report_v6(runtime, args.output, args.report_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return

    if args.production and runtime.protocol.get("full_generation_authorized") is not True:
        parser.error("Production generation requires full_generation_authorized=true in protocol")
    if not args.production and (args.start < 200 or not 1 <= args.slots <= 32):
        parser.error("Diagnostic mode requires --start >= 200 and 1 <= --slots <= 32")

    names = args.models or list(runtime.assets)
    if len(set(names)) != len(names) or not set(names) <= runtime.assets.keys():
        parser.error("Invalid or duplicate model names")
    if args.production and (args.models or args.slots != 1 or args.start != 21000):
        parser.error("--production generates the complete frozen 65x200 manifest without subset flags")

    args.output.mkdir(parents=True, exist_ok=True)
    bind_output_v6(runtime, args.output)
    write_parameter_mapping_csv(runtime, args.output)

    jobs = [
        (name, slot, args.output, args.resume)
        for name in names
        for slot in (
            sorted(runtime.slots[name])
            if args.production
            else range(args.start, args.start + args.slots)
        )
    ]

    started = time.perf_counter()
    successes, failures = [], []
    total_jobs = len(jobs)
    print(f"[GER-v6] Starting {total_jobs} installation jobs with {args.workers} workers -> {args.output}", flush=True)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.source_root, args.protocol, args.manifest),
    ) as pool:
        for idx, result in enumerate(pool.map(_run_job, jobs), 1):
            if "error" in result:
                failures.append(result)
                print(f"[FAIL {idx}/{total_jobs}] {json.dumps(result, ensure_ascii=False)}", flush=True)
            else:
                successes.append(result)
                if idx % 250 == 0 or idx == total_jobs:
                    dt = time.perf_counter() - started
                    rate = idx / max(dt, 1e-6)
                    eta_m = (total_jobs - idx) / max(rate, 1e-6) / 60.0
                    print(
                        f"[GER-v6 {idx:5d}/{total_jobs}] passed={len(successes)} failed={len(failures)} "
                        f"rate={rate:.2f} inst/s elapsed={dt/60.0:.1f}m eta={eta_m:.1f}m",
                        flush=True,
                    )

    elapsed = time.perf_counter() - started
    run_summary = {
        "version": "6.0.0",
        "passed": len(successes),
        "failed": failures,
        "elapsed_s": elapsed,
        "workers": args.workers,
        "production": args.production,
    }
    write_json_atomic(args.output / "run_summary.json", run_summary)

    if args.production and args.report_dir is not None:
        audit_summary = build_audit_report_v6(runtime, args.output, args.report_dir)
        print("[GER-v6 Audit Complete]", json.dumps(audit_summary, ensure_ascii=False, indent=2), flush=True)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
