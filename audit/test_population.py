"""Bind the scored outer installations to the selection record and optional historical exclusions."""
from hashlib import sha256
import json
from pathlib import Path


def test_population(cohort, excluded_path, cap, stratified):
    records = cohort["entries"]
    removed = set()
    if excluded_path is not None:
        past = json.loads(excluded_path.read_bytes())
        removed = {r["parent_fixed_scene_id"] for r in past["entries"].values()}
    fresh = {sid:rec for sid,rec in records.items() if rec["parent_fixed_scene_id"] not in removed}
    ids = stratified(fresh,"test",cap,4219)
    if not ids:
        raise ValueError("No fresh outer-test installations remain")
    return {"excluded_cohort": str(excluded_path.resolve()) if excluded_path else None,
            "excluded_cohort_sha256":sha256(excluded_path.read_bytes()).hexdigest() if excluded_path else None,
            "excluded_parent_count":len(removed), "full_test_installations":sum(r["split"]=="test" for r in records.values()),
            "eligible_test_installations":sum(r["split"]=="test" for r in fresh.values()), "evaluated_ids":ids}

