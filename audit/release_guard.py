"""Release eligibility for a fully recorded strict-data training run and its ancestors."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRICT = ROOT / "production" / "strict_v1"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_completed(run):
    """Return a reproducible certificate or raise before any held-out prediction."""
    run = Path(run).resolve()
    require(run.parent == ROOT / "runs", "Unknown run directory")
    index = {r["physical_id"]: r for line in (STRICT / "dataset_index.jsonl").read_text().splitlines()
             if (r := json.loads(line))["final_eligible"] and r["verified_collision"]}
    return _verify(run, index, set(), None)


def _verify(run, index, lineage, outer):
    require(run not in lineage, "Cycle in training ancestry")
    require(not (run / "discontinued.json").exists(), "Discontinued training run")
    cfg = load(run / "config.json")
    args = cfg["arguments"]
    require("genshin/bin/python" in cfg["interpreter"], "Unexpected training interpreter")
    manifest = run / "physical_splits.json"
    inventory = load(manifest)
    require(inventory.get("collision_audited") and Path(inventory["physical_root"]).resolve() == STRICT,
            "Training manifest lacks strict physical qualification")
    require(cfg["cohort_sha256"] == digest(manifest), "Training cohort hash mismatch")
    entries = inventory["entries"]
    splits = {v["parent_fixed_scene_id"]: v["split"] for v in entries.values()}
    require(len(splits) == len(entries), "Two records share one installation parent")
    for sid, row in entries.items():
        r = index.get(sid, {})
        require(row["accepted_full_collision_check"] and r.get("parent_fixed_scene_id") == row["parent_fixed_scene_id"]
                and r.get("data_sha256") == row["csv_sha256"], f"Unverified physical data {sid}")
    outer = splits if outer is None else outer
    pool_path = run / "consumed_pool.json"
    pool = load(pool_path)
    train, dev = set(pool["train"]), set(pool["development_selection"])
    require(train and dev and train.isdisjoint(dev), "Training/development scene pools overlap or are empty")
    require(len(train) == len(pool["train"]) == cfg["train_installations"], "Training pool count mismatch")
    require(all(entries[s]["split"] == "train" and outer.get(entries[s]["parent_fixed_scene_id"]) == "train"
                for s in train), "Training parent occurs outside outer training partition")
    require(all(entries[s]["split"] == "development" and outer.get(entries[s]["parent_fixed_scene_id"]) == "development"
                for s in dev), "Checkpoint selection used a different outer partition")
    finish = load(run / "finished.json")
    expected = int(args["steps"])
    require(expected > 0 and expected == finish["steps"], "Truncated training schedule")
    observed = 0
    seen = set()
    checkpoints = {}
    log = run / "events.jsonl"
    with log.open() as file:
        for line in file:
            require(line.endswith("\n"), "Incomplete training event")
            e = json.loads(line)
            if e["kind"] == "train":
                observed += 1
                require(e["step"] == observed and e["scene"] in train,
                        f"Optimization outside training pool or out of order at {e['step']}")
                seen.add(e["scene"])
            elif e["kind"] == "development":
                require(e["step"] == observed and e["step"] not in checkpoints, "Invalid validation timeline")
                require({v["scene"] for v in e["details"]} == dev, "Unexpected checkpoint-selection identities")
                checkpoints[e["step"]] = e["model_macro_objective"]
            else:
                raise ValueError(f"Unknown event {e['kind']}")
    require(observed == expected and expected in checkpoints, "Incomplete optimizer/checkpoint log")
    selection = load(run / "selected.json")
    require(checkpoints.get(selection["step"]) == selection["score"] == min(checkpoints.values()) ==
            finish["best_development_objective"], "Best checkpoint score differs from training record")
    source = {p.name:digest(p) for p in (run / "code").glob("*.py")}
    require(source == cfg["source_sha256"], "Run source hashes differ")
    weights = {name:digest(run/name) for name in ("best.pt", "last.pt")}
    parent = None
    if cfg.get("warmstart_sha256"):
        path = Path(args["warmstart"])
        path = (ROOT/path).resolve() if not path.is_absolute() else path.resolve()
        require(path.name in weights and path.parent.parent == ROOT / "runs", "Unknown parent checkpoint")
        require(digest(path) == cfg["warmstart_sha256"], "Warm-start checkpoint hash mismatch")
        parent = _verify(path.parent, index, lineage | {run}, outer)
    else:
        require(args.get("warmstart") in (None,"None"), "Missing parent checkpoint digest")
    return {"run":run.name, "optimizer_steps":observed, "scheduled_steps":expected,
            "declared_train_scenes":len(train), "visited_train_scenes":len(seen),
            "development_scenes":len(dev), "selection_step":selection["step"],
            "cohort_sha256":digest(manifest), "training_pool_sha256":digest(pool_path),
            "events_sha256":digest(log), "config_sha256":digest(run/"config.json"),
            "weights_sha256":weights, "guard_sha256":digest(Path(__file__)), "parent":parent}

