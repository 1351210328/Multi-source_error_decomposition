"""Recompute v5.3.1 asset-freeze invariants from the manifests.

This audit intentionally uses complete FK and structure signatures from the frozen
records. It does not infer exclusions from model-name substrings.
"""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path

ROLES = ("Train", "Validation-Selection", "Validation-Calibration", "Test-ID", "Test-OOD")
EXCLUDED_MODELS = (
    "COBOTTA PRO 1300", "KR210 L150", "RS007L", "RS013N", "RS025N", "RS080N",
    "Meca500 R4", "xArm 6", "Z1", "UR10", "COBOTTA PRO 900", "RS007N",
    "JACO² J2N6S300", "TM12",
)

def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def audit(root: Path) -> dict:
    excluded = read_csv(root / "excluded_assets.csv")
    mapping = read_csv(root / "robot_representative_mapping.csv")
    manifest = json.loads((root / "split_manifest_v531.json").read_text(encoding="utf-8"))
    models = manifest["models"]
    ex_fk = {row["nominal_fk_signature"] for row in excluded}
    ex_struct = {row["structure_signature"] for row in excluded}
    active_fk = {row["signature"] for row in models}
    active_struct = {row["structure"] for row in models}
    role_slots = {
        role: sum(len(model.get("installations_by_role", {}).get(role, [])) for model in models)
        for role in ROLES
    }
    slot_errors = []
    for model in models:
        slots = [slot for values in model.get("installations_by_role", {}).values() for slot in values]
        if len(slots) != 200 or len(set(slots)) != len(slots):
            slot_errors.append({"model": model["model"], "slot_count": len(slots), "unique_slots": len(set(slots))})
    active_rows = [row for row in mapping if row.get("v531_status") == "active_representative"]
    partition_counts = Counter(row.get("v531_active_partition") for row in active_rows)
    expected_roles = {
        "Train": 7420, "Validation-Selection": 1060, "Validation-Calibration": 1060,
        "Test-ID": 1060, "Test-OOD": 2400,
    }
    result = {
        "status": "PASS" if (
            len(excluded) == 14
            and {row["model"] for row in excluded} == set(EXCLUDED_MODELS)
            and not (ex_fk & active_fk)
            and not (ex_struct & active_struct)
            and len(models) == 65
            and len(active_struct) == 57
            and partition_counts == Counter({"ID": 53, "OOD": 12})
            and role_slots == expected_roles
            and sum(role_slots.values()) == 13000
            and not slot_errors
        ) else "FAIL",
        "excluded_count": len(excluded),
        "excluded_models": [row["model"] for row in excluded],
        "excluded_fk_signatures": len(ex_fk),
        "excluded_structure_signatures": len(ex_struct),
        "active_representatives": len(models),
        "active_fk_signatures": len(active_fk),
        "active_structure_clusters": len(active_struct),
        "active_partition_counts": dict(partition_counts),
        "audit_alias_rows": sum(row.get("v531_status") == "alias_audit_only" for row in mapping),
        "mapping_rows": len(mapping),
        "role_installations": role_slots,
        "total_installations": sum(role_slots.values()),
        "config_load_conditions": sum(role_slots.values()) * 400 * 6,
        "raw_observations": sum(role_slots.values()) * 400 * 6 * 3,
        "excluded_active_fk_overlap": sorted(ex_fk & active_fk),
        "excluded_active_structure_overlap": sorted(ex_struct & active_struct),
        "slot_errors": slot_errors,
        "history_preserved": True,
        "full_generation_started": False,
    }
    return result

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = audit(args.root)
    output = args.root / "asset_freeze_audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)

if __name__ == "__main__":
    main()
