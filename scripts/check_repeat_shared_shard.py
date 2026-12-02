"""Validate one real formal-slot shard or create an isolated one-installation pilot."""
import argparse
import json
from pathlib import Path

from audit_production_dataset import (audit_installation, check_fingerprint, expected_fingerprint,
                                     expected_request, load_generator)
from launch_production import ASSETS, SHARED_APPROVED, FROZEN
from sync_common import json_bytes, write_exclusive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Create a fresh isolated directory and one UR5 slot")
    args = parser.parse_args()
    root, dataset = args.release.resolve(), args.dataset.resolve()
    generator = load_generator(root)
    runtime = generator.Runtime(root, root / SHARED_APPROVED, root / ASSETS)
    from geu_v5.sampling import QUOTAS

    fingerprint = expected_fingerprint(runtime)
    if args.pilot:
        dataset.mkdir(exist_ok=False)
        generator.bind_output(runtime, dataset)
        model, slot = "UR5", 0
        generator.generate_installation(runtime, model, slot, dataset)
    else:
        directory = next(p.parent for p in dataset.glob("*/receipt.json") if not p.parent.name.startswith("."))
        signature, slot_string = directory.name.split(".")
        model, = [n for n, (g, _) in runtime.assets.items() if g["signature"] == signature]
        slot = int(slot_string)
    check_fingerprint(dataset, fingerprint)
    request = expected_request(runtime, model, slot, fingerprint)
    key = f"{request['fk_signature']}.{slot}"
    def audit(expected):
        return audit_installation(key, expected, dataset, runtime, generator, False, QUOTAS, 7200, 2400)
    result = audit(request)
    if result["entry"]["status"] != "VERIFIED" or result["episode_count"] != 78:
        raise ValueError(result)
    rejected = []
    if args.pilot:
        for field in ("repeat_shared_fraction", "sampler_sha256", "R_shared_seed"):
            bad = dict(request)
            bad[field] = {"repeat_shared_fraction": 0., "sampler_sha256": "0"*64, "R_shared_seed": -1}[field]
            if audit(bad)["error"] is None:
                raise AssertionError("Incorrect expected field accepted: " + field)
            rejected.append(field)
        for field in fingerprint:
            try:
                check_fingerprint(dataset, {**fingerprint, field:"0"*64})
            except ValueError:
                rejected.append("fingerprint." + field)
            else:
                raise AssertionError("Wrong fingerprint was accepted")
        wrong = generator.Runtime(root, root / FROZEN, root / ASSETS)
        try:
            generator.bind_output(wrong, dataset)
        except ValueError:
            rejected.append("resume with historical config")
        else:
            raise AssertionError("Wrong configuration could resume")
    report = dict(status="PASS", scope="single shard", pilot=args.pilot, request=request,
                  fingerprint=fingerprint, checks=result["entry"], episode_checks=result["episode_count"],
                  mismatches_rejected=rejected, release=str(root), dataset=str(dataset))
    write_exclusive(args.report, json_bytes(report))
    print(json.dumps({"model":model, "slot":slot, "status":"PASS", "report":str(args.report)}))


if __name__ == "__main__":
    main()
