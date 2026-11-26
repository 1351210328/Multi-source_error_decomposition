"""Frozen unbuffered training-maximum envelope candidate, all budgets and robot types. Only the fourth position field can move."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import torch
from rebuild_v7_20261121.training import public_api
from rebuild_v7_20261121.training.model import predict
from .field_gate import correction
H = Path(__file__).resolve().parent

@lru_cache(None)
def policy():
    return json.loads((H / "envelope_max_release" / "policy.json").read_text())

@torch.inference_mode()
def forward(net, packed):
    """Run on the standard world-frame packed public inputs."""
    return correction(net, packed, predict(net, packed), policy())[0]

@torch.inference_mode()
def public_forward(net, public):
    """Run on the standard user-facing JSON, preserving all original completion outputs."""
    packed = public_api.adapt(public)
    result = public_api.run_model(net, public)
    return correction(net, packed, result, policy())[0]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = json.loads(args.input.read_text())
    out = public_forward(public_api.released(), request.get("inputs", request))
    values = dict(frame="world", source_order=["installation_translation", "effective_joint_bias", "payload", "unknown"], units=["mm", "rotvec_degree"], total=out["total"].tolist(), parts=out["parts"].tolist(), completion=out["completion"])
    args.output.write_text(json.dumps(values, allow_nan=False))

if __name__ == "__main__":
    main()
