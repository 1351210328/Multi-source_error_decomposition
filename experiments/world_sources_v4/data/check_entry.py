"""Smoke test the registered world training sampler and real public-input prediction path."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))
from experiments.world_sources_v4.budgets import world_budget as sampler
from experiments.world_sources_v4.data import world_data
from experiments.world_sources_v4.predict_world import get_predictor, predict


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    marker = PROJECT / "manifests/active_world_dataset.json"
    registry = json.loads(marker.read_bytes())
    assert registry["manifest_sha256"] == digest(PROJECT / registry["standard_cohort_manifest"])
    assert sampler.open_world is world_data.open_scene
    release = json.loads((HERE.parent / "release.json").read_bytes())
    checkpoint = PROJECT / release["checkpoint"]
    assert digest(checkpoint) == release["checkpoint_sha256"]
    model = get_predictor()
    fid = sampler.scene_ids("development")[0]
    scene = sampler.open_world(fid, "development")
    pass_cases = []
    for budget in (8, 256):
        episode = sampler.episodes(scene, budget, 41, profile="mixed", layout="paired")[0]
        q = episode.task(episode.query_rows[:2])["inputs"]
        result = predict(model, q)
        assert result["output_frame"] == "world" and len(result["query"]) == 2
        assert len(q["support"]) == budget
        assert all(set(r["contributions"]) == {"installation", "joint", "payload", "unknown"} for r in result["query"])
        pass_cases.append(dict(support=budget, query=2, plan=episode.plan_digest))
    refused = []
    for reason, block in (("robot_base", "frame"), ("missing_target_orientation", "orientation"), ("missing_target_position", "position")):
        bad = copy.deepcopy(q)
        if block == "frame":
            bad["scene"]["coordinate_system"]["output_frame"] = "actual_base"
        else:
            del bad["query"][0]["target_pose"]["orientation_wxyz" if block == "orientation" else "position_mm"]
        try:
            predict(model, bad)
        except (KeyError, ValueError):
            refused.append(reason)
        else:
            raise AssertionError(reason)
    report = dict(status="passed", development_scene=fid, sampler=sampler.__file__, physical_audit_sha256=digest(HERE / "world_validation.json"),
                  checkpoint=str(checkpoint.relative_to(PROJECT)), checkpoint_sha256=digest(checkpoint), affirmative=pass_cases, rejected=refused,
                  physical_root=str((HERE / "physical/standard").relative_to(PROJECT)), independent_physical_csv=not (HERE / "physical/standard/data" / (fid + ".csv")).is_symlink(),
                  marker_sha256=digest(marker), source_files={p.name: digest(p) for p in (Path(__file__), HERE / "world_data.py", HERE.parent / "predict_world.py", Path(sampler.__file__))})
    assert report["independent_physical_csv"]
    out = HERE / "entry_verification.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(out)
    print(report["status"], report["checkpoint_sha256"], report["affirmative"], report["rejected"])


if __name__ == "__main__":
    main()
