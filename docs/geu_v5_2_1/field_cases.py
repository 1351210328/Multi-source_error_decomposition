"""Reproduce the historical accepted configurations for the Experiment A audit."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
V5 = ROOT.parent / "geu_v5"
V52 = ROOT.parent / "geu_v5_2"
sys.path[:0] = [str(V5), str(V52)]
from geu_v5.installation import FIXTURES, physical_cases
from representatives import load_representatives


def digest(array):
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()


def models():
    return load_representatives(V5/"split_manifest.json", V5/"evidence/usd_snapshot.json.gz")


def extract(index, cache):
    entries = models()
    name = FIXTURES[index]
    (group, model), = [e for e in entries if e[1]["label"] == name]
    stages = [json.loads(row) for row in (V5.parent/"geu_v5_1/stage_mass.jsonl").read_text().splitlines()]
    stage, = [s for s in stages if s["path"] == group["path"]]
    ref = json.loads(gzip.decompress((V52/"bounded_metrics.json.gz").read_bytes()))
    hashes = {(r["model"],r["index"]): r for r in ref["installations"]}
    cache.mkdir(parents=True, exist_ok=True)
    for case in physical_cases(model, index, stage):
        slot = case["index"]
        if case["status"] != "PASS":
            raise ValueError(case["status"])
        sample = case["sample"]
        if digest(sample.q) != hashes[name,slot]["q_sha256"]:
            raise ValueError("Replay grid hash differs from v5.2")
        np.savez_compressed(cache/f"grid_{index}_{slot}.npz", q=sample.q, bounds=case["limits"],
                            pairs=np.asarray([sorted(pair) for pair in sample.pairs],int),
                            g=case["g"], e=case["e"], nominal=case["nominal"])
        print(name,slot, digest(sample.q), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("index", type=int, choices=range(3))
    args=p.parse_args()
    extract(args.index, args.cache)

