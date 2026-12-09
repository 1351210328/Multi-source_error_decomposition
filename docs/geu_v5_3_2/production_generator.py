"""Frozen G/E/R installation generator. The CLI defaults to bounded diagnostics."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Runtime:
    def __init__(self, root, protocol, manifest):
        self.root = root
        self.protocol_path, self.manifest_path = protocol, manifest
        docs = root / "docs"
        self.version_hash = digest(Path(__file__))
        self.protocol_hash, self.manifest_hash = digest(protocol), digest(manifest)
        sys.path[:0] = [str(docs / f"geu_v{v}") for v in ("5_3_1", "5_2_1", "5_2", "5")]
        from field_cases import models
        import random_field
        from parameterized_cases import load_protocol
        from geu_v5.tasks import BUDGETS

        self.protocol = load_protocol(protocol)
        self.sampler_hash = digest(random_field.__file__)
        self.p = self.protocol["parameters"]
        self.manifest = read_json(manifest)
        self.recipe = self.manifest["recipe"]
        if list(BUDGETS) != self.recipe["support_budgets"]:
            raise ValueError("Support budgets differ from the frozen task contract")
        if [self.recipe[k] for k in ("installations_per_representative",
                                    "configurations_per_installation", "loads_per_configuration",
                                    "repeats_per_condition")] != [200, 400, 6, 3]:
            raise ValueError("Unexpected installation recipe")
        index = {g["signature"]: (g, m) for g, m in models()}
        self.assets = {}
        self.slots = {}
        partitions = {"ID": set(), "OOD": set()}
        for row in self.manifest["models"]:
            group, asset = index[row["signature"]]
            for key in ("path", "structure", "partition"):
                if group[key] != row[key]:
                    raise ValueError(f"Frozen registry mismatch for {row['model']}: {key}")
            name = row["model"]
            partitions[row["partition"]].add(row["structure"])
            if name != asset["label"] or name in self.assets:
                raise ValueError("Unexpected or repeated representative")
            self.assets[name] = (group, asset)
            roles = {slot: role for role, slots in row["installations_by_role"].items()
                     for slot in slots}
            if sorted(roles) != list(range(200)):
                raise ValueError(f"Invalid production slots for {name}")
            self.slots[name] = roles
        if len(self.assets) != 65 or set(self.assets) != self.p["r_covariance_by_model"].keys():
            raise ValueError("R mappings must cover the frozen representatives exactly")
        if partitions["ID"] & partitions["OOD"] or len(partitions["ID"] | partitions["OOD"]) != 57:
            raise ValueError("Invalid structure partition")
        if self.p["r_length"] != self.protocol["R"]["length"]:
            raise ValueError("Inconsistent R lengths")
        if "g_truncation" not in self.p:
            raise ValueError("Missing frozen G truncation")
        self.stages = {}
        with (docs / "geu_v5_1/stage_mass.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                self.stages[row["path"]] = row

    def case(self, name, slot):
        from candidate_cases import setup_candidate
        from geometry import TRUNCATION
        if self.p["g_truncation"] != TRUNCATION:
            raise ValueError("Frozen protocol and standardized G sampler disagree")
        group, model = self.assets[name]
        return setup_candidate(model, group, self.stages[group["path"]], slot)

    def spec(self, name):
        from random_field import Field
        item = self.p["r_covariance_by_model"][name]
        sigma = np.array([item["sigma_translation_mm"]] * 3 + [item["sigma_rotation_rad"]] * 3)
        if not (sigma > 0).all():
            raise ValueError(f"Invalid R standard deviation for {name}")
        return Field(self.protocol["R"]["kernel"], tuple(self.p["r_length"]),
                     tuple(map(tuple, np.diag(sigma ** 2))),
                     self.protocol["R"].get("repeat_shared_fraction", 0))


def installation_seed(namespace, signature, slot, purpose):
    return int.from_bytes(hashlib.sha256(f"{namespace}|{signature}|{slot}|{purpose}".encode()).digest()[:8], "big")


def full_grid(runtime, case, seed):
    from geu_v5.installation import LOADS, LOAD_COM, GRAVITY, MODES, LOAD_SCREEN, deform, load_screen
    from geu_v5.physics import chain_frames, gravity_torques
    from geu_v5.sampling import generate
    from geometry import perturb_scaled
    from parameterized_cases import _stiffness

    chain = case.chain
    p = runtime.p
    before, _ = perturb_scaled(chain, case.z, p["alpha"], p["beta_rad"])
    stiffness = _stiffness(case, p)

    def valid(q):
        if not len(q):
            return np.zeros(0, dtype=bool)
        legal = np.ones(len(q), dtype=bool)
        for arm in (chain["before"], before):
            _, delta, _ = deform(q, chain, arm, case.mass, case.com, case.rating, stiffness)
            target = np.broadcast_to(q[:, None], delta.shape)
            for angle in (target, target + delta):
                legal &= ((angle >= case.limits[:, 0]) & (angle <= case.limits[:, 1])).all(axis=(1, 2))
                if case.model in LOAD_SCREEN:
                    legal &= load_screen(case.model, chain, angle, arm, case.rating)[0].all(axis=1)
            legal &= (np.abs(delta) < .01).all(axis=(1, 2))
        return legal

    def score(q):
        body, axis, origin = chain_frames(q, chain["before"], chain["axes"], chain["after"])
        flange = body[:, -1] @ chain["flange"]
        tau = gravity_torques(body[:, None], axis[:, None], origin[:, None], case.mass,
                              case.com, flange[:, None], LOADS * case.rating, LOAD_COM, GRAVITY)
        return np.max(np.abs(tau), axis=(1, 2))

    grid = generate(chain, case.limits, MODES, seed, valid, score)
    if not grid.metrics["complete"]:
        raise ValueError(f"Incomplete frozen sampling quotas: {grid.metrics['counts']}")
    return grid


def generate_physics(runtime, case, q, field_seed, *, pairs=None):
    from geu_v5.installation import MODES
    from parameterized_cases import ge_case
    from field_sampling import sample
    from observations import labels, recover
    from same_field import Installation

    nominal, g, e, diag, states = ge_case(case, q, runtime.protocol, return_states=True)
    if diag["status"] != "PASS":
        raise ValueError(f"Static gates failed: {diag}")
    identity = dict(global_seed=field_seed, representative=case.signature, slot=case.slot)
    spec = runtime.spec(case.model)
    if pairs is not None:
        episode = Installation(q, case.limits, MODES, pairs, nominal, g, e, spec, identity=identity)
        truth, pose = episode.truth, episode.pose
    else:
        truth, pose = labels(nominal, g, e, sample(q, case.limits, MODES, spec, **identity))
        episode = None
    recovered = recover(nominal, pose)
    if np.max(np.abs(recovered - truth["total"])) >= 1e-8:
        raise ValueError("Pose does not reconstruct the SE(3) labels")
    position = states[..., :3, 3]
    p00, p10, p01, p11 = np.moveaxis(position, 2, 0)
    dg = ((p10 - p00) + (p11 - p01)) * 500
    de = ((p01 - p00) + (p11 - p10)) * 500
    dr = (pose[..., :3, 3] - p11[:, :, None]) * 1000
    total = (pose[..., :3, 3] - p00[:, :, None]) * 1000
    if np.max(np.abs(dg[:, :, None] + de[:, :, None] + dr - total)) > 1e-8:
        raise ValueError("TCP source decomposition failed to close")
    energies = {key: float(np.mean(np.sum(data ** 2, axis=-1)))
                for key, data in zip(("G", "E", "R"), (dg, de, dr))}
    return nominal, truth, pose, diag, episode, energies, total


def encode_episodes(episode, seed):
    from geu_v5.tasks import BUDGETS
    tables = {}
    for index in episode.episodes(seed):
        key = f"fold{index.fold}_R{index.repeats}"
        if index.budget == BUDGETS[-1]:
            tables[key + "_support"] = np.array(index.support, dtype=np.int16)
            tables[key + "_query"] = np.array(index.query, dtype=np.int16)
    tables["budgets"] = np.array(BUDGETS)
    return tables


def write_npz(path, **data):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)
        stream.flush()
        os.fsync(stream.fileno())


def validate_shard(directory, receipt=None):
    receipt = receipt or read_json(directory / "receipt.json")
    for fname, expected in receipt["shards"].items():
        if digest(directory / fname) != expected:
            raise ValueError(f"Shard checksum changed: {directory / fname}")
    with np.load(directory / "observations.npz") as public, np.load(directory / "truth.npz") as truth:
        if set(public.files) != {"q_rad", "nominal_m", "pose_m", "payload_kg", "payload_com_m"}:
            raise ValueError("Unexpected observation fields")
        if (public["q_rad"].shape != (400, 6) or public["pose_m"].shape != (400, 6, 3, 4, 4)
                or truth["R"].shape != (400, 3, 6)
                or not all(np.isfinite(public[key]).all() for key in public.files)):
            raise ValueError("Invalid observation shapes or units")
        total = truth["G"][:, :, None] + truth["E"][:, :, None] + truth["R"][:, None]
        if not np.isfinite(total).all() or not np.array_equal(total, truth["total"]):
            raise ValueError("Corrupt tangent labels")
    return receipt


def model_input(directory, fold, repeats, budget, *, support):
    """Query input only contains commanded data and episode-local sweep identifiers."""
    with np.load(directory / "episodes.npz") as index, np.load(directory / "observations.npz") as data:
        if fold not in (0, 1) or repeats not in (1, 2, 3) or budget not in index["budgets"]:
            raise ValueError("Unregistered episode")
        key = f"fold{fold}_R{repeats}"
        refs = index[key + "_support"][:budget] if support else index[key + "_query"]
        q, load, sweep = refs.T
        result = dict(q_cmd_rad=data["q_rad"][q], nominal_pose_m=data["nominal_m"][q, load],
                      episode_sweep=sweep)
        if support:
            result["obs_pose_m"] = data["pose_m"][q, load, sweep]
        return result


def generate_installation(runtime, name, slot, output, *, resume=False, failure=False):
    from geu_v5.installation import LOADS, LOAD_COM

    started = time.perf_counter()
    group, _ = runtime.assets[name]
    namespace = "production" if slot < 200 else "preflight-dec02-2026"
    role = runtime.slots[name][slot] if slot < 200 else "diagnostic"
    signature = group["signature"]
    seeds = {purpose: installation_seed(namespace, signature, slot, purpose)
             for purpose in ("q", "R", "episode")}
    request = dict(model=name, fk_signature=signature, structure=group["structure"], slot=slot,
                   role=role, protocol_sha256=runtime.protocol_hash, manifest_sha256=runtime.manifest_hash,
                   generator_sha256=runtime.version_hash, seeds=seeds)
    from random_field import shared_seed
    fraction = runtime.spec(name).repeat_shared_fraction
    request.update(repeat_shared_fraction=fraction, sampler_sha256=runtime.sampler_hash,
                   R_shared_seed=shared_seed(seeds["R"], signature, slot) if fraction else None)
    directory = output / f"{signature}.{slot}"
    if directory.exists():
        if not resume:
            raise FileExistsError(directory)
        receipt = validate_shard(directory)
        if receipt["request"] != request:
            raise ValueError("Refusing to resume with changed inputs")
        return receipt

    case = runtime.case(name, slot)
    grid = full_grid(runtime, case, seeds["q"])
    nominal, truth, pose, diag, episode, energies, _ = generate_physics(
        runtime, case, grid.q, seeds["R"], pairs=grid.pairs)
    episodes = encode_episodes(episode, seeds["episode"])
    from geometry import physical_scales
    temporary = Path(tempfile.mkdtemp(prefix=f".{signature}.{slot}.", dir=output))
    import shutil
    try:
        write_npz(temporary / "observations.npz", q_rad=grid.q, nominal_m=nominal, pose_m=pose,
                  payload_kg=LOADS * case.rating, payload_com_m=LOAD_COM)
        if failure:
            raise RuntimeError("Injected failure before shard commit")
        write_npz(temporary / "truth.npz", **truth)
        write_npz(temporary / "episodes.npz", **episodes)
        shards = {path.name: digest(path) for path in temporary.iterdir()}
        receipt = dict(request=request, shards=shards, observations=7200, energy_mm2=energies,
                       bytes=sum(path.stat().st_size for path in temporary.iterdir()),
                       sample=grid.metrics, static=diag, elapsed_s=time.perf_counter() - started,
                       G=(case.z * physical_scales(case.chain, runtime.p["alpha"], runtime.p["beta_rad"])).tolist(),
                       R_covariance=runtime.spec(name).covariance, R_length=runtime.spec(name).length)
        write_json(temporary / "receipt.json", receipt)
        validate_shard(temporary, receipt)
        try:
            temporary.rename(directory)
        except OSError:
            if not directory.exists():
                raise
            committed = validate_shard(directory)
            if committed["request"] != request or committed["shards"] != shards:
                raise
            return committed
        return receipt
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def mappings(runtime, output):
    from geometry import physical_scales
    rows = []
    p = runtime.p
    half = p["e_installation_common_log_half_width"] + p["e_joint_log_half_width"]
    for name in runtime.assets:
        case = runtime.case(name, 0)
        center = case.bound / p["dref_rad"]
        rows.append(dict(model=name, fk_signature=case.signature, payload_kg=case.rating,
                         moving_mass_with_fixture_kg=float(case.mass.sum()),
                         G_scales=json.dumps(physical_scales(case.chain, p["alpha"], p["beta_rad"]).tolist()),
                         torque_bound_Nm=json.dumps(case.bound.tolist()),
                         K_center=json.dumps(center.tolist()), K_min=json.dumps((center * np.exp(-half)).tolist()),
                         K_max=json.dumps((center * np.exp(half)).tolist()),
                         R_covariance=json.dumps(runtime.spec(name).covariance)))
    with (output / "parameter_mapping.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


_WORKER = None


def initialize(root, protocol, manifest):
    global _WORKER
    _WORKER = Runtime(root, protocol, manifest)


def run_job(job):
    name, slot, output, resume = job
    try:
        return generate_installation(_WORKER, name, slot, output, resume=resume)
    except Exception as exc:
        return {"model": name, "slot": slot, "error": f"{type(exc).__name__}: {exc}"}


def bind_output(runtime, output):
    """Pin the whole directory before writing any shard, including a missing slot."""
    identity = dict(protocol_sha256=runtime.protocol_hash, manifest_sha256=runtime.manifest_hash,
                    generator_sha256=runtime.version_hash, sampler_sha256=runtime.sampler_hash)
    marker = output / "generation_fingerprint.json"
    if not marker.exists():
        # The formal launcher writes its own identity before invoking this CLI.
        formal = output / "production_run_identity.json"
        if formal.exists():
            pinned = read_json(formal)["inputs"]
            if any(pinned[k] != identity[k] for k in ("protocol_sha256", "manifest_sha256", "generator_sha256")):
                raise ValueError("Production directory has different inputs")
        if any(p.name not in (formal.name, marker.name) for p in output.iterdir()):
            raise ValueError("Unmarked dataset with existing files; use its original release or a fresh directory")
        # Atomic no-replace publication, even for concurrent initializers.
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(json.dumps(identity, sort_keys=True).encode())
        try:
            try:
                os.link(temp, marker)
            except FileExistsError:
                pass
        finally:
            temp.unlink()
    if read_json(marker) != identity:
        raise ValueError("Refusing to mix different dataset fingerprints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source-root", "protocol", "manifest", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--start", type=int, default=21000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()
    if args.production and read_json(args.protocol).get("full_generation_authorized") is not True:
        parser.error("Production requires an owner-approved protocol")
    if not args.production and (args.start < 200 or not 1 <= args.slots <= 16):
        parser.error("Diagnostics require an independent starting slot and at most 16 slots per model")
    runtime = Runtime(args.source_root, args.protocol, args.manifest)
    names = args.models or list(runtime.assets)
    if len(set(names)) != len(names) or not set(names) <= runtime.assets.keys():
        parser.error("Use unique frozen representative names")
    if args.production and (args.models or args.slots != 1 or args.start != 21000):
        parser.error("Production uses the complete frozen manifest")
    args.output.mkdir(parents=True, exist_ok=True)
    bind_output(runtime, args.output)
    mappings(runtime, args.output)
    jobs = [(name, slot, args.output, args.resume) for name in names
            for slot in (sorted(runtime.slots[name]) if args.production else range(args.start, args.start + args.slots))]
    started = time.perf_counter()
    successes, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.source_root, args.protocol, args.manifest)) as pool:
        for result in pool.map(run_job, jobs):
            if "error" in result:
                failures.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            else:
                successes.append(result)
    write_json(args.output / "run_summary.json",
               dict(passed=len(successes), failed=failures, elapsed_s=time.perf_counter() - started,
                    workers=args.workers, production=args.production))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
