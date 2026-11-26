"""Materialize and verify every indexed world source and audit all position/orientation rows."""
import hashlib
import io
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import world_data as world
from make_inventory import atomic, GEOMETRY


def materialize(path, expected=None):
    # Atomic per-file transition from an indexed historical world file to independent bytes.
    linked = path.is_symlink()
    source = path.resolve() if linked else path
    blob = source.read_bytes()
    actual = hashlib.sha256(blob).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"Wrong file digest: {path}")
    if linked:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".world-", delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(blob)
                f.flush()
                shutil.copystat(source, tmp)
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        # Compare the persisted destination bytes, independent of the archived file.
        if hashlib.sha256(path.read_bytes()).hexdigest() != actual:
            raise IOError(f"Materialization digest changed: {path}")
    return blob


def validate(row):
    fid = row["physical_id"]
    root = world.HERE / "physical" / row["collection"]
    d = row["digests"]
    csv = materialize(root / "data" / (fid + ".csv"), d["raw"])
    header, line_count = csv[:csv.index(b"\n")].decode("utf-8-sig").strip().split(","), csv.count(b"\n") - 1
    if not csv.endswith(b"\n"):
        line_count += 1
    del csv
    cfg = json.loads(materialize(root / "scenes" / (fid + ".json"), d["scenes"]))
    meta = json.loads(materialize(root / "fast_cache" / (fid + ".json"), d["fast_cache"]))
    seal = json.loads(materialize(root / "receipts" / (fid + ".json"), d["physical_receipt"]))
    blob = materialize(root / "fast_cache" / (fid + ".npz"), d["cache_npz"])
    with np.load(io.BytesIO(blob), allow_pickle=False) as a:
        values = a["values"]
        fields = a["fields"].tolist()
        if str(a["scene"]) != fid or str(a["source"]) != d["raw"]:
            raise ValueError(f"Cache/CSV identity mismatch for {fid}")
    numbers = [row["rows"], line_count, meta["rows"], seal["dataset"]["rows"], cfg["rows"], len(values)]
    if any(n != numbers[0] for n in numbers):
        raise ValueError(f"Row mismatch for {fid}: {numbers}")
    if any(f not in header for f in fields) or not np.isfinite(values).all():
        raise ValueError(f"Numeric schema mismatch for {fid}")
    if (cfg["scene_frame"]["datum"], cfg["scene_frame"]["up_axis"]) != ("workstation", "Z"):
        raise ValueError(f"World datum missing for {fid}")
    if not all(v == d["raw"] for v in [seal["dataset"]["sha256"], cfg["data_sha256"], meta["source_sha256"]]):
        raise ValueError(f"Broken provenance for {fid}")

    def cols(template, axes="xyz"):
        return values[:, [fields.index(template.format(axis)) for axis in axes]]

    total_pos = cols("position_error_total_{}_mm")
    total_rot = cols("orientation_error_total_{}_deg")
    sources = ("installation", "joint", "payload", "unknown")
    observed = cols("tcp_position_actual_{}_mm") - cols("tcp_position_ideal_{}_mm")
    pos_sum = sum(cols("position_error_" + s + "_{}_mm") for s in sources)
    rot_sum = sum(cols("orientation_error_" + s + "_{}_deg") for s in sources)
    qr = [cols("tcp_quaternion_" + side + "_{}", "xyzw") for side in ("ideal", "actual")]
    ri, ra = [Rotation.from_quat(q) for q in qr]
    world_rot = np.rad2deg((ra * ri.inv()).as_rotvec())
    checks = {
        "measured_minus_target_mm": float(np.abs(observed - total_pos).max()),
        "observed_source_closure_mm": float(np.abs(pos_sum - total_pos).max()),
        "world_rotation_vs_quaternion_deg": float(np.abs(world_rot - total_rot).max()),
        "orientation_source_closure_deg": float(np.abs(rot_sum - total_rot).max()),
        "quaternion_unit_length_error": max(float(np.abs(np.linalg.norm(q, axis=1) - 1).max()) for q in qr),
    }
    if any(v > 2e-6 for v in checks.values()):
        raise ValueError(f"World coordinate consistency violation for {fid}: {checks}")
    return row["collection"], checks


def main():
    all_rows = list(world.inventory().values())
    summary = {}
    for collection in world.COLLECTIONS:
        rows = [r for r in all_rows if r["collection"] == collection]
        root = world.HERE / "physical" / collection
        geometry = {}
        for folder in GEOMETRY:
            for p in sorted((root / folder).glob("*.json")):
                geometry[str(p.relative_to(root))] = hashlib.sha256(materialize(p)).hexdigest()
        maxima = {}
        with ThreadPoolExecutor(max_workers=6) as pool:
            for j, (_, checks) in enumerate(pool.map(validate, rows), start=1):
                for key, val in checks.items():
                    maxima[key] = max(maxima.get(key, 0), val)
                if j % 400 == 0:
                    print(collection, j, flush=True)
        role_rows = defaultdict(int)
        for row in rows:
            role_rows[row["role"]] += row["rows"]
        summary[collection] = dict(scenes=len(rows), rows=sum(role_rows.values()), models=len({r["robot_model"] for r in rows}),
                                   roles=dict(Counter(r["role"] for r in rows)), role_rows=dict(role_rows),
                                   maximum_absolute_discrepancies=maxima, geometry_sha256=geometry)
        print(collection, "verified", summary[collection]["rows"], flush=True)
    roots = world.HERE / "physical"
    if any(p.is_symlink() for p in roots.rglob("*")) or list(roots.rglob("base_views*")):
        raise ValueError("Active physical tree contains an unresolved link or a base-coordinate view")
    report = {"status": "passed", "manifest_sha256": (world.HERE / "world_manifest.sha256").read_text().strip(),
              "datasets": summary, "physical_files": sum(p.is_file() for p in roots.rglob("*")),
              "world_registration": {"frame": "fixed workstation world", "eligible_real_datasets": 0,
                                     "unregistered": ["UR5", "KR240-R3330", "KR210-R2700-2", "KR210-R3100", "KR300"]}}
    atomic(world.HERE / "world_validation.json", (json.dumps(report, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
