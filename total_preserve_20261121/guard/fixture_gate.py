"""Standalone smoke test using only synthetic evaluation records in a temporary directory."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from component_gate import AXES, SOURCES, file_hash, run


def main():
    with TemporaryDirectory(prefix="source_guard_") as temp:
        root = Path(temp)
        dirs = [root / s for s in ("reference", "same", "degraded", "improved", "broken")]
        for d in dirs:
            d.mkdir()
        cases = []
        for split in ("synthetic", "real_without_source_labels"):
            name = split + ".npz"
            n = 4
            # Different truth and public inputs in a real study must have independent provenance.
            public = dict(scene=split, budgets=8, query_ids=list(range(n)))
            context = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
            info = dict(row_id=np.arange(n), context_sha256=context)
            ref = np.zeros((n, 4, 6), np.float64)
            ref[:, 0, 0] = 0.15
            truth = np.zeros_like(ref)
            for i, d in enumerate(dirs):
                parts = ref.copy()
                if i == 2:
                    parts[:, 0, 0] += 0.1
                if i == 3:
                    parts[:, 0, 0] -= 0.1
                total = parts.sum(axis=1)
                if i == 4:
                    total[:, 2] += 0.01
                labels = {"truth": truth} if split == "synthetic" and i == 0 else {}
                np.savez(d/name, parts=parts, total=total, **info, **labels)
            cases.append(dict(path=name, split=split, model="fixture_arm", scene=split + "_one",
                              budget=8, profile="position_only", n=n, context_sha256=context,
                              source_truth="full" if split == "synthetic" else "none",
                              base_sha256=file_hash(dirs[0]/name)))
        manifest = root / "panel.json"
        manifest.write_text(json.dumps(dict(source_order=SOURCES, axes=AXES, position_tolerance_mm=.158004,
                                            orientation_tolerance_deg=.0035938768489664867, cases=cases)))
        examples = [
            ("frozen", dirs[1], 0, "passed"), ("frozen", dirs[3], 1, "failed"),
            ("nonregression", dirs[2], 1, "failed"), ("nonregression", dirs[3], 0, "passed"),
            ("nonregression", dirs[4], 1, "invalid"),
        ]
        for i, (mode, candidate, expected, status) in enumerate(examples):
            args = SimpleNamespace(manifest=manifest, baseline=dirs[0], candidate=candidate,
                                   mode=mode, out=root/f"result_{i}", per_scene=True)
            assert run(args) == expected
            doc = json.loads((args.out/"summary.json").read_bytes())
            assert doc["status"] == status
            if status == "passed":
                assert doc["source_labels_by_split"]["real_without_source_labels"]["none"] == 1
        print("5 synthetic guard checks passed")


if __name__ == "__main__":
    main()
