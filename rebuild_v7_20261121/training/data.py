"""Load only the newly generated split and verify generation receipts before official use."""

from pathlib import Path
import hashlib, json
import numpy as np
from .bridge import make_scene, PROFILES, BUDGETS, stable

R = Path(__file__).resolve().parents[1]
G = R / "generation"
T = R / "training"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    f = p.with_suffix(".tmp")
    f.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    f.replace(p)


def plans():
    return [json.loads(line) for line in (G / "plan.jsonl").read_text().splitlines()]


def load(rec):
    sid = rec["scene_id"]
    meta = read(G / "scenes" / (sid + ".json"))
    robot = read(G / "models" / (rec["model"] + ".json"))
    if not (G / "receipts" / (sid + ".json")).is_file():
        raise RuntimeError("Uncommitted scene " + sid)
    with np.load(G / "arrays" / (sid + ".npz"), allow_pickle=False) as z:
        return make_scene(z, meta, robot)


def split(role):
    return [r for r in plans() if r["role"] == role]


def profile(rec, epoch=0):
    return PROFILES[
        (stable(rec["model"], "profile") + int(rec["instance_index"]) + epoch)
        % len(PROFILES)
    ]


def budget(rec, epoch):
    return BUDGETS[
        (stable(rec["model"], rec["scene_id"], "budget") + epoch) % len(BUDGETS)
    ]


def seal():
    p = plans()
    expected = {
        "train": 2590,
        "development": 370,
        "calibration": 370,
        "test": 370,
        "heldout_model": 600,
    }
    if any(sum(r["role"] == role for r in p) != n for role, n in expected.items()):
        raise ValueError("Split sizes changed")
    audit = R / "audit/complete_validation.json"
    snap = R.parent / "snapshots/V7_adopted_20261121/COMPLETE.json"
    report = read(audit)
    if (
        not snap.is_file()
        or report["mode"] != "full"
        or report["installs"] != expected
        or not report["all_rows"] > 0
    ):
        raise ValueError("Incomplete independent corpus audit or historical snapshot")
    sealed = {
        "denso_cobotta_pro900",
        "fanuc_m900ib280",
        "fanuc_m900ib400l",
        "kawasaki_rs013n",
        "ur30",
        "yaskawa_nhc12",
    }
    if {r["model"] for r in p if r["role"] == "heldout_model"} != sealed:
        raise ValueError("Changed embargoed model list")
    seen = {r["model"] for r in p if r["role"] == "train"}
    unseen = {r["model"] for r in p if r["role"] == "heldout_model"}
    if (
        seen & unseen
        or len(seen) != 37
        or len(unseen) != 6
        or len({r["scene_id"] for r in p}) != 4300
    ):
        raise ValueError("Training leakage")
    receipts = {
        r["scene_id"]: sha(G / "receipts" / (r["scene_id"] + ".json")) for r in p
    }
    out = {
        "full_audit_sha256": sha(audit),
        "original_snapshot_sha256": sha(snap),
        "plan_sha256": sha(G / "plan.jsonl"),
        "roles": expected,
        "trained_models": sorted(seen),
        "heldout_models": sorted(unseen),
        "receipts": receipts,
    }
    if (T / "data_lock.json").exists() and read(T / "data_lock.json") != out:
        raise ValueError("Data lock changed")
    save(T / "data_lock.json", out)
    return out
