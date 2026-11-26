"""Run a V9 candidate from the same public input schema as V8."""

import argparse
import json
from pathlib import Path

from V8.training.public_api import released


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("simulation", "real-total"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    if args.profile == "real-total" and args.calibration is not None:
        parser.error("--calibration is only supported by the simulation profile")

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    public = payload.get("inputs", payload)
    net = released()
    if args.profile == "simulation":
        from V9.sim.attitude import public_interval
        from V9.sim.public import public_forward

        sim_dir = Path(__file__).with_name("sim")
        calibration_file = args.calibration or sim_dir / "calibration.json"
        calibration = json.loads(calibration_file.read_text(encoding="utf-8"))
        result = public_forward(net, public, calibration)
        attitude_file = sim_dir / "joint_attitude_calibration.json"
        if attitude_file.is_file():
            attitude = json.loads(attitude_file.read_text(encoding="utf-8"))
            center = [parts[1][3:] for parts in result["parts"]]
            interval = public_interval(
                net, public, center, attitude, result["candidate_variant"], calibration["prior"]
            )
            if interval is not None:
                result["joint_bias_attitude_uncertainty"] = interval
    else:
        from V9.real.universal import predict_total

        result = predict_total(net, public)

    serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(serialized + "\n")


if __name__ == "__main__":
    main()
