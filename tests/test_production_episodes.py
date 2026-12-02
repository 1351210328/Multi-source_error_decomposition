"""Audit all persisted Experiment A indices in a bounded set of shards."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "source-root", "manifest", "protocol", "shards"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.code))
    from production_generator import Runtime, model_input, validate_shard
    runtime = Runtime(args.source_root, args.protocol, args.manifest)
    from geu_v5.installation import MODES
    from geu_v5.tasks import BUDGETS, configuration_groups, select_special

    checked = 0
    for shard in sorted(args.shards.glob("*/receipt.json")):
        directory = shard.parent
        receipt = validate_shard(directory)
        case = runtime.case(receipt["request"]["model"], receipt["request"]["slot"])
        pairs = {frozenset((a, b)) for a, b, *_ in receipt["sample"]["inverse_pairs"]}
        with np.load(directory / "observations.npz") as obs, np.load(directory / "episodes.npz") as ids:
            _, equivalent, near = configuration_groups(obs["q_rad"], MODES, np.ptp(case.limits, axis=1), pairs)
            np.testing.assert_array_equal(ids["budgets"], BUDGETS)
            for fold in (0, 1):
                for repeats in (1, 2, 3):
                    key = f"fold{fold}_R{repeats}"
                    a, b = ids[key + "_support"], ids[key + "_query"]
                    select_special("regular", a[:, 0], b[:, 0], equivalence=equivalent, near=near,
                                   inverse_pairs=pairs)
                    assert set(a[:, 2]) == set(b[:, 2]) == set(range(repeats))
                    latest = None
                    for budget in BUDGETS:
                        support = model_input(directory, fold, repeats, budget, support=True)
                        query = model_input(directory, fold, repeats, budget, support=False)
                        np.testing.assert_array_equal(support["q_cmd_rad"], obs["q_rad"][a[:budget, 0]])
                        assert set(support) == {"q_cmd_rad", "nominal_pose_m", "episode_sweep", "obs_pose_m"}
                        assert set(query) == {"q_cmd_rad", "nominal_pose_m", "episode_sweep"}
                        assert len(support["episode_sweep"]) == budget
                        if latest is not None:
                            np.testing.assert_array_equal(latest, query["q_cmd_rad"])
                        latest = query["q_cmd_rad"]
                        checked += 1
    if not checked:
        raise ValueError("No committed shards")
    print(f"PASS: {checked} support/query budget checks")


if __name__ == "__main__":
    main()
