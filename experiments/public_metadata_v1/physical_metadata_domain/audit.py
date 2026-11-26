"""Read frozen manifests, acquisition fields from archived inputs, and raw CSV headers only."""
from collections import Counter, defaultdict
import ast
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRICT = ROOT / "production/strict_v1"
E2 = ROOT / "production/e2_v1"
ADAPTER = next((ROOT / "sources").glob("*/任务数据适配/build_tasks.py"))
PUBLIC = ("measurement_method", "measurement_precision_mm", "data_quality", "batch_token")
PROFILES = ("full", "scene_hidden", "load_hidden", "position_only", "mixed", "orientation_hidden")
VISIBLE_METHOD = {"value": "synthetic_gaussian_observation", "observed_mask": 1}
HIDDEN = {"value": None, "observed_mask": 0}

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def records(path, key):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate record in " + str(path))
    return result

def check(condition, message):
    if not condition:
        raise ValueError(message)

def common(path, fid, raw_sha, expected_rows, source_hash):
    physical = read(path / "receipts" / (fid + ".json"))
    cache = read(path / "fast_cache" / (fid + ".json"))
    data = physical["dataset"]
    check(data["scene_id"] == cache["physical_id"] == fid, "Physical ID")
    check(data["sha256"] == cache["source_sha256"] == raw_sha, "Source chain")
    check(data["rows"] == cache["rows"] == expected_rows, "Row count")
    check(cache["adapter_sha256"] == source_hash, "Official task builder")
    with (path / data["csv"]).open(encoding="ascii", newline="") as handle:
        fields = next(csv.reader(handle))
    check(len(fields) == data["columns"] == 119, "Raw schema")
    check(set(PUBLIC).isdisjoint(fields), "Native CSV contains an acquisition metadata field")
    return digest(",".join(fields).encode()), physical["version"]

def exported_inputs(fid, cohort, adapter_hash, counters):
    receipt = read(STRICT / "adapter_receipts" / (fid + ".json"))
    blob = (STRICT / receipt["task_file"]).read_bytes()
    check(digest(blob) == receipt["task_sha256"], "Archived input view fingerprint")
    check(receipt["adapter_sha256"] == adapter_hash, "Archived task builder fingerprint")
    check(tuple(receipt["profiles"]) == PROFILES, "Unexpected template order")
    lines = blob.decode("utf-8").splitlines()
    check(len(lines) == receipt["tasks"] == len(PROFILES), "Template count")
    decoder = json.JSONDecoder()
    for profile, line in zip(PROFILES, lines):
        head, token, rest = line.partition('"inputs":')
        check(bool(token) and "schema_version" in head, "Missing public inputs")
        # Parse only the inputs object. Neither targets nor predictions are decoded.
        inp, _ = decoder.raw_decode(rest)
        check(len(inp["query"]) == 4 and len(inp["support"]) == 8, "Unexpected archive budget")
        for q in inp["query"]:
            check(set(PUBLIC).isdisjoint(q), "Acquisition fields leaked into a query")
        counts = counters[cohort][profile]
        counts["templates"] += 1
        counts["query_records"] += len(inp["query"])
        for s in inp["support"]:
            check(all(s[k] == HIDDEN for k in PUBLIC[1:]), "Visible precision, quality or batch")
            value = s[PUBLIC[0]]
            check(value == VISIBLE_METHOD or (profile == "mixed" and value == HIDDEN), "Unexpected method")
            counts["support_records"] += 1
            counts["method_visible" if value == VISIBLE_METHOD else "method_hidden"] += 1

def contracts():
    tree = ast.parse(ADAPTER.read_text())
    row = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "row_input")
    mapping = {}
    for d in (n for n in ast.walk(row) if isinstance(n, ast.Dict)):
        for key, val in zip(d.keys, d.values):
            if isinstance(key, ast.Constant) and key.value in PUBLIC:
                check(isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id == "masked", "Non-constant field construction")
                mapping[key.value] = [ast.literal_eval(arg) for arg in val.args]
    check(mapping == {PUBLIC[0]: ["synthetic_gaussian_observation"], **{k: [None, False] for k in PUBLIC[1:]}}, "Acquisition field constant mismatch")
    return mapping

def main():
    frozen = STRICT / "freeze_audit_v1"
    manifest = frozen / "standard4300.jsonl"
    allfile = frozen / "union4305.jsonl"
    pilotfile = frozen / "pilot430.jsonl"
    report = read(frozen / "final_report.json")
    for path in (manifest, allfile, pilotfile):
        check(digest(path.read_bytes()) == report["plans"][path.stem]["manifest_sha256"], "Changed frozen manifest")
    standard = records(manifest,"physical_id")
    union = records(allfile,"physical_id")
    pilot = records(pilotfile,"physical_id")
    check(set(standard) | set(pilot) == set(union), "Planned union")
    header = Counter()
    version = Counter()
    counters = defaultdict(lambda: defaultdict(Counter))
    h = digest(ADAPTER.read_bytes())
    for fid, rec in union.items():
        csv_header, gen = common(STRICT, fid, rec["digests"]["raw"], rec["rows"], h)
        header[csv_header] += 1
        version[gen] += 1
        exported_inputs(fid, "standard" if fid in standard else "pilot_only", h, counters)
    plan = records(E2 / "plans/scenes.jsonl", "physical_instance_id")
    accepted = {p.stem for p in (E2 / "receipts").glob("*.json")}
    summary = read(E2 / "validation_summary.json")
    check(set(plan)-set(summary["rejected_physics"])-set(summary["rejected_adapter"]) == accepted, "E2 coverage")
    e2_rows = 0
    for fid in sorted(accepted):
        data = read(E2 / "receipts" / (fid + ".json"))["dataset"]
        csv_header, gen = common(E2, fid, data["sha256"], data["rows"], h)
        header[csv_header] += 1; version[gen] += 1; e2_rows += data["rows"]
    pairs = {}
    for name in ("development_paired","test_locked_paired"):
        path = E2 / (name+".jsonl")
        families = records(path,"paired_parent_id")
        variants = {x["id"] for f in families.values() for x in f["interventions"]}
        check(set(families) <= set(union) and variants <= accepted and len(variants) == 3*len(families), "E2 pairing")
        pairs[name] = {"sha256": digest(path.read_bytes()), "baseline_parents": len(families), "accepted_interventions": len(variants)}
    check(len(header) == 1 and sum(header.values()) == len(union)+len(accepted), "Schema coverage")
    check(e2_rows == summary["accepted_rows"], "E2 rows")
    paths = [ADAPTER,ROOT/"production/fast_scene.py",ROOT/"production/task_frame_adapter.py",ROOT/"production/e2_paired.py",
             ROOT/"experiments/final_protocol_v1/score_scenes.py",ROOT/"experiments/final_protocol_v1/select_model.py",
             ROOT/"experiments/v001/e2_effects.py",ROOT/"experiments/v002_support_study/support_design.py",
             ROOT/"production/v034_reverse_workers/generate_plan.py",ROOT/"production/v025_e2/generate_plan.py",
             ROOT/"inference/observability.py",ROOT/"inference/runtime_validation.py"]
    out = {
        "scope":"Physical and official input artifacts only. Read no predictions. Did not run a model or score any held-out examples.",
        "raw_schemas":dict(header),"official_field_constructors":contracts(),"physical_generation_versions":dict(version),
        "standard":{"physical_scenes":len(standard),"raw_rows":sum(x["rows"] for x in standard.values())},
        "pilot":{"total":len(pilot),"shared_with_standard":len(set(pilot)&set(standard)),"pilot_only":len(set(pilot)-set(standard))},
        "union":{"physical_scenes":len(union),"raw_rows":sum(x["rows"] for x in union.values())},
        "e2":{"planned":len(plan),"accepted":len(accepted),"raw_rows":e2_rows,"plans_sha256":digest((E2/"plans/scenes.jsonl").read_bytes()),"paired":pairs},
        "archived_templates":counters,
        "manifests":{p.stem:digest(p.read_bytes()) for p in (manifest,allfile,pilotfile)},
        "sources":{str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in paths}}
    (HERE / "evidence.json").write_text(json.dumps(out,indent=2,sort_keys=True,ensure_ascii=False)+"\n")
    print(json.dumps({k:out[k] for k in ("standard","union","e2")},ensure_ascii=False))
if __name__ == "__main__":
    main()
