"""Fit R amplitudes from the completed full-grid development installations."""
from collections import defaultdict
import argparse
from pathlib import Path

import numpy as np

from production_generator import Runtime, digest, read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source-root", "protocol", "manifest", "design-output", "candidate"):
        p.add_argument("--" + arg, required=True, type=Path)
    args = p.parse_args()
    design = read_json(args.design_output / "acceptance.json")
    runtime = Runtime(args.source_root, args.protocol, args.manifest)
    from geu_v5.physics import chart_exp

    if (design["protocol_sha256"] != runtime.protocol_hash or not design["gates"]["coverage"]
            or design["gates"]["R_cap"] or args.candidate.exists()):
        raise ValueError("Expected the complete failed baseline and a new output file")
    names = list(runtime.assets)
    lever = defaultdict(list)
    for receipt in read_json(args.design_output / "diagnostic_receipts.json"):
        job = receipt["request"]
        directory = args.design_output / "diagnostic_shards" / f"{job['fk_signature']}.{job['slot']}"
        with np.load(directory / "observations.npz") as public, np.load(directory / "truth.npz") as truth:
            p11 = chart_exp(truth["G"] + truth["E"]) @ public["nominal_m"]
            lever[job["model"]].append(float(np.mean(np.sum((p11[..., :3, 3] * 1000) ** 2, axis=-1))))
    deterministic = np.array([sum(design["models"][m]["energy_mm2"][:2]) for m in names])
    # Leave Monte Carlo margin measured against the independent 27.5% threshold.
    # Choose the highest common A0 that yields the target mean with the lower cap.
    cap, target = .225, .195
    ceilings = (cap / (1 - cap)) * deterministic
    low, high = 0., float(ceilings.max())
    for _ in range(64):
        mid = (low + high) / 2
        energy = np.minimum(mid, ceilings)
        if np.mean(energy / (energy + deterministic)) < target:
            low = mid
        else:
            high = mid
    a0 = high
    target_energy = np.minimum(a0, ceilings)
    phi = runtime.p["r_rotation_rad"]
    rotation_energy = np.array([2 * phi ** 2 * np.mean(lever[name]) for name in names])
    if np.any(target_energy <= rotation_energy):
        raise ValueError("Shared angular variance exceeds an R target")
    sigma = np.sqrt((target_energy - rotation_energy) / 3)
    for i, name in enumerate(names):
        runtime.p["r_covariance_by_model"][name].update(
            D_mm2=float(deterministic[i]), A_R_target_mm2=float(target_energy[i]),
            lever_mm2=float(np.mean(lever[name])), sigma_translation_mm=float(sigma[i]),
            expected_P_R=float(target_energy[i] / (deterministic[i] + target_energy[i])))
    runtime.p.update(r_shared_A0_mm2=a0, r_ratio_cap_design=cap,
                     r_translation_reference_mm=float(sigma.mean()))
    runtime.protocol["calibration"].update(
        status="PRODUCTION_PREFLIGHT_CANDIDATE", owner_approval="PENDING",
        production_preflight_R_adjustment={
            "design_acceptance_sha256": digest(args.design_output / "acceptance.json"),
            "previous_protocol_sha256": runtime.protocol_hash,
            "design_installations": design["installs"], "design_target_mean": target,
            "design_cap": cap, "A0_mm2": a0,
            "scope": "model translation scales only, from preflight full-grid design energies"})
    write_json(args.candidate, runtime.protocol)
    print(f"Design R cap {cap:.3f}, mean {target:.3f}, A0 {a0:.9f} mm², UR5 sigma_p {sigma[names.index('UR5')]:.9f} mm")


if __name__ == "__main__":
    main()
