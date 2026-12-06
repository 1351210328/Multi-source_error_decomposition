"""Resolve Phase 3 tradeoffs or turn reviewed evidence into one formal launch file.

Run as python -B -m scripts.build_full_training_manifest. All paths in choices
and gate are relative to the pilot run. No training or scoring callback is run.
The first --plan pass produces a blocked review with a digest for the owner.
Use a new --output and an owner attestation bound to that digest on the next pass.
"""
import argparse
import math
from pathlib import Path
import re
from zipfile import BadZipFile

from scripts.summarize_neural_readiness import benchmark, test_groups, trial
from src.model_competition import anp_gate, pilot
from src.model_competition.formal import SEEDS, verify_artifacts
from src.model_competition.full_training import _checkpoint_folder, _validate_launch
from src.model_competition.selection import shortlist
from src.model_competition.training import config_hash, record
from src.models.ger_v0.data import ROOT, digest, json_read
from src.models.ger_v0.train import revision


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_scope(protocol):
    expected = dict(formal_seeds=list(SEEDS), train=7419, validation=2120, monitor=424,
                    pilot=212, pilot_seed=17, outer_folds=3, inner_folds=5, loo_per_model=1,
                    screen_epochs=3, refine_epochs=6, formal_probe=848, formal_epoch_cap=60)
    require(all(protocol.get(k) == v for k, v in expected.items()), "Unexpected frozen scope")


class Evidence:
    """Pin inputs as they are read. The formal entry point rechecks this map."""

    def __init__(self):
        self.artifacts = {}

    def pin(self, path, expected=None):
        path = Path(path).resolve(strict=True)
        value = digest(path)
        require(expected is None or value == expected, f"Hash mismatch: {path}")
        require(self.artifacts.setdefault(str(path), value) == value, f"File changed: {path}")
        return value

    def read(self, path, expected=None):
        self.pin(path, expected)
        return json_read(path)

    def result(self, path, status="complete"):
        receipt = self.read(path.parent / "receipt.json")
        require(receipt["status"] == status, f"Unfinished receipt: {path.parent}")
        return self.read(path, receipt["result_sha256"]), receipt


def owner(attestation, field, expected):
    require(all(isinstance(attestation.get(k), str) and attestation[k].strip()
                for k in ("owner", "rationale")), "Named owner and rationale required")
    require(attestation[field] == expected, "Approval refers to a different review")


def resolve_keys(decision, selected, limit):
    fixed, front = set(decision["selected"]), set(decision["review"])
    require(front and len(selected) == len(set(selected)) == limit
            and fixed <= set(selected) <= fixed | front, "Selection outside unresolved front or quota")
    return dict(decision, selected=selected, review=[])


def refinement(config, key, base, decision, folder):
    """Same preregistered conditional variant as pilot.choose for a manual parent."""
    inactive = False
    if config["model"] == "F":
        kl, loading = anp_gate.trajectory(folder, config)
        inactive = max(kl + loading) < .001
    evidence = decision["evidence"][0]
    harmed = key in evidence["gains"][base.name]
    if harmed:
        pair = next(row for row in evidence["pairs"] if row["a"] == base.name and row["b"] == key)
        harmed = min(pair["upper"][:4]) < 0
    original = json_read(base / f"completed_{config['epochs']:03}.json")
    initial = json_read(base / original["path"] / "report.json")["train_probe"]
    probe = json_read(folder / "report.json")["train_probe"]
    return pilot.refine(config, harmed and probe < initial, inactive)


def stage(evidence, path, trials, configs, name, attestation=None):
    """Replay the existing paired decision from stored endpoints, never model inference."""
    saved = evidence.read(path)
    if "resolution" in saved:
        require(attestation is None, "Already resolved")
        resolution = saved["resolution"]
        original = Path(resolution["original"])
        attestation = evidence.read(Path(resolution["approval"]), resolution["approval_sha256"])
    else:
        original = path
    result, receipt = evidence.result(original)
    if original != path:
        _, manual = evidence.result(path)
        require(manual["approval_sha256"] == resolution["approval_sha256"]
                and manual["original_sha256"] == digest(original)
                and all(manual[k] == receipt[k] for k in ("commit", "protocol", "seed", "fingerprint")),
                "Manual decision receipt mismatch")
    protocol = evidence.read(pilot.CONFIG)
    check_scope(protocol)
    require(name in ("screen", "refine") and len(configs) == 4 and "choose" in receipt["command"]
            and receipt["protocol"] == digest(pilot.CONFIG)
            and all(cfg["epochs"] == protocol[f"{name}_epochs"] for cfg in configs),
            "Expected four registered choices from this protocol and stage")
    candidates, folders = zip(*(pilot.endpoint(trials, cfg) for cfg in configs))
    identities = []
    for cfg, folder in zip(configs, folders, strict=True):
        identity = evidence.read(folder.parent / "config.json")
        require(identity.pop("config") == cfg and identity["seed"] == 17
                and identity["commit"] == receipt["commit"], "Mismatched choice provenance")
        identities.append(identity)
    require(all(x == identities[0] for x in identities), "Unpaired choice inputs")
    limit = 2 if name == "screen" else 1
    decision = shortlist(candidates, limit)
    require(all(result["decision"][k] == decision[k] for k in ("selected", "review")),
            "Recorded decision differs from endpoints")
    if attestation is not None:
        owner(attestation, "choice_sha256", digest(original))
        decision = resolve_keys(decision, attestation["selected"], limit)
    require(not decision["review"], f"Owner must resolve {name} tradeoff")
    out = dict(decision=decision, next=[], endpoints={c.key:str(f) for c,f in zip(candidates, folders)})
    by_key = {c.key:(cfg, folder) for c,cfg,folder in zip(candidates, configs, folders, strict=True)}
    for key in decision["selected"]:
        config, folder = by_key[key]
        if name == "screen":
            out["next"].extend(refinement(config, key, folders[0].parent, decision, folder))
        else:
            out.update(candidate=config, checkpoint=str(folder))
    if original != path or attestation is None:
        require(all(out.get(k) == saved.get(k) for k in ("candidate", "checkpoint", "next"))
                and saved["decision"]["selected"] == decision["selected"] and not saved["decision"]["review"],
                "Selection or derived configurations changed")
    return out


def resolve(path, trials, approval):
    evidence = Evidence()
    result, receipt = evidence.result(path)
    keys = result["decision"]["evidence"][0]["scores"]
    require(len(keys) == 4 and all(re.fullmatch("[a-f0-9]{64}", k) for k in keys), "Invalid trial key")
    configs = [evidence.read(trials / key / "config.json")["config"] for key in keys]
    kind = configs[0]["model"]
    protocol = evidence.read(pilot.CONFIG)
    check_scope(protocol)
    if configs[0]["epochs"] == protocol["screen_epochs"]:
        name, configs = "screen", pilot.screen(kind)
    else:
        require(configs[0]["epochs"] == protocol["refine_epochs"], "Wrong diagnostic endpoint")
        name = "refine"
        args = receipt["command"]
        parent = Path(args[args.index("--selection")+1])
        configs = stage(evidence, parent, trials, pilot.screen(kind), "screen")["next"]
    out = stage(evidence, path, trials, configs, name, evidence.read(approval))
    out["resolution"] = dict(original=str(path), approval=str(approval),
                             approval_sha256=digest(approval))
    return out


def publish_resolution(path, output, result):
    """Preserve the trial release for the matching LOO verifier and record the resolver separately."""
    receipt = json_read(path.parent / "receipt.json")
    target = output.parent / "receipt.json"
    if target.exists() or target == output:
        raise FileExistsError(target)
    original = digest(path)
    approval = json_read(Path(result["resolution"]["approval"]))
    owner(approval, "choice_sha256", original)
    require(receipt["result_sha256"] == original and receipt["status"] == "complete"
            and digest(Path(result["resolution"]["approval"])) == result["resolution"]["approval_sha256"],
            "Manual decision inputs changed")
    metadata = {key:receipt[key] for key in ("commit", "protocol", "seed", "fingerprint")}
    record(output, result)
    record(target, dict(metadata, status="complete", run_id=output.parent.name,
                        original_sha256=original, approval_sha256=result["resolution"]["approval_sha256"],
                        resolver_commit=revision(), result_sha256=digest(output)))


def epoch_cap(curves, protocol):
    check_scope(protocol)
    require(curves and all(len(x) == protocol["refine_epochs"] and all(math.isfinite(v) for v in x)
                           for x in curves), "Missing six-epoch Train probe")
    return protocol["formal_epoch_cap"]


def dependency(evidence, folder, training, config):
    """G follows exactly the same retained B epoch and seed as FullTraining.set_seed."""
    bound = evidence.read(folder / "identity.json")["config"]
    _validate_launch(bound)
    require(bound["training"] == training and bound["output"] == str(folder)
            and all(bound[k] == config[k] for k in ("dataset", "reference", "prerequisites", "commit")),
            "B formal run differs from reviewed configuration")
    summary = evidence.read(folder / "v1.json")
    require(summary["status"] == "V1_COMPLETE" and summary["model"] == "B"
            and summary["seeds"] == list(SEEDS), "G requires completed three-seed B")
    epoch = min(summary["decision"]["keep"], key=int)
    for seed in SEEDS:
        files = summary["retained_artifacts"][epoch][str(seed)]
        receipt = evidence.read(folder / f"monitor_{int(epoch):03d}_{seed}/receipt.json")
        require(receipt["artifacts"] == files and receipt["seed"] == seed
                and receipt["epoch"] == int(epoch), "Mismatched B seed or epoch")
        weights = _checkpoint_folder(files)
        for fold in pilot.FOLDS:
            path = weights / f"{fold}.pt"
            evidence.pin(path, files[str(path)])
            evidence.pin(path.with_suffix(".json"), files[str(path.with_suffix(".json"))])
    config["fallback"] = str(folder)


def check_reports(evidence, reports, protocol):
    index = evidence.read(reports / "checkpoint_manifest.json")
    require(index["protocol_sha256"] == digest(pilot.CONFIG), "Changed readiness protocol")
    for group, expected in test_groups().items():
        filename = f"{group}_report.json"
        report = evidence.read(reports / filename, index["reports"][filename])
        require(expected and report["status"] == "PASS" and all(report["cases"].get(k) == "ok"
                                                              for k in expected), f"Incomplete {group}")
    for filename in ("resource_benchmark_report.csv", "hyperparameter_selection_report.csv"):
        evidence.pin(reports / filename, index["reports"][filename])
    check_scope(protocol)
    return index


def check_trial(evidence, root, cfg, protocol, index, prereq, reference):
    key = config_hash(cfg)
    folder = root / key
    row, verified = {}, {}
    trial(folder, row, verified, protocol)
    require(row["status"] == "COMPLETE" and index["trials"][key] == verified[key],
            f"Missing or changed diagnostic trajectory: {key}")
    identity = evidence.read(folder / "config.json")
    require(identity["inputs"] == digest(prereq) and identity["reference"] == digest(reference)
            and identity["config"] == cfg and identity["seed"] == 17, "Mismatched trial scope")
    curve = []
    for epoch, meta in enumerate(verified[key]["epochs"], 1):
        pointer = evidence.read(folder / f"completed_{epoch:03}.json", meta["pointer_sha256"])
        location = folder / pointer["path"]
        report = evidence.read(location / "report.json", pointer["files"]["report.json"])
        curve.append(report["train_probe"])
        if epoch == cfg["epochs"]:
            evidence.pin(location / "full.npz", pointer["files"]["full.npz"])
            for branch in pilot.FOLDS:
                evidence.pin(location / f"{branch}.pt", meta["weights"][branch])
    return curve


def check_loo(evidence, path, selection, chosen, protocol):
    result, receipt = evidence.result(path)
    check_scope(protocol)
    count = 53 * protocol["loo_per_model"]
    require(receipt["protocol"] == digest(pilot.CONFIG)
            and receipt["selection"] == digest(selection) and result["model"] == chosen["candidate"]["model"]
            and result["loo_per_model"] == protocol["loo_per_model"]
            and result["budgets"] == protocol["budgets"]
            and result["methods"] == ["five_fold", "leave_one_command_out"]
            and all(result[k]["installations"] == count for k in ("Train", "Validation")),
            "Missing paired 53/53 LOO probe")
    evidence.pin(path.parent / "paired.npz", result["paired_sha256"])
    for name in [f"{fold}.{ext}" for fold in pilot.FOLDS for ext in ("pt", "json")] + ["X6b/stats.json"]:
        evidence.pin(Path(chosen["checkpoint"]) / name, result["checkpoints"][name])


def review_trials(plan, evidence):
    run, reports, data, work = (Path(plan[name]).resolve() for name in ("run", "reports", "dataset", "work"))
    require(not any(work.is_relative_to(p) for p in (run, reports, data, ROOT)),
            "Independent formal workspace required")
    protocol = evidence.read(pilot.CONFIG)
    index = check_reports(evidence, reports, protocol)
    require(not index["errors"], "Resolve diagnostic report errors before launch")
    reference = run / "prep1/reference.json"
    prerequisite = run / "prerequisites/receipt.json"
    fingerprint = evidence.read(data / "generation_fingerprint.json")
    pre = evidence.read(prerequisite, index["attempts"]["prerequisites"]["receipt_sha256"])
    require(fingerprint == pre["fingerprint"] == evidence.read(reference)["fingerprint"]
            and pre["status"] == "complete" and pre["config_sha256"] == digest(pilot.CONFIG)
            and [x["fit"] for x in pre["fits"]] == [212, 141, 141, 142]
            and [x["held"] for x in pre["fits"]] == [0, 71, 71, 70]
            and all(fit["kernel"][key]["converged"] and fit["kernel"][key]["eta"] == .3
                    for fit in pre["fits"] for key in ("visible", "hidden")),
            "Invalid pilot preprocessing or fingerprint")
    prep, prep_receipt = evidence.result(run / "prep1/result.json")
    require(prep_receipt["fingerprint"] == fingerprint and len(prep["graph"]) == len(pilot.FOLDS),
            "Mismatched graph preparation")
    for fold, fit, graph in zip(pilot.FOLDS, pre["fits"], prep["graph"], strict=True):
        require(graph["fit_hash"] == fit["fit_hash"], "Mismatched graph fitting complement")
        evidence.pin(prerequisite.parent / fold / "inputs.npz", fit["input_sha256"])
        evidence.pin(reference.parent / fold / "graph.npz", graph["graph_sha256"])
        evidence.pin(reference.parent / fold / "graph_stats.json", graph["stats_sha256"])
    trials = run / "trials"
    chosen, curves = {}, {}
    for kind in "BEGF":
        paths = plan["choices"][kind]
        bench = run / paths["benchmark"]
        measurement = benchmark(bench, kind)
        require(measurement["status"] == "complete" and measurement["device"].startswith("cuda")
                and measurement["train_gpu_peak_bytes"] > 0, f"Invalid {kind} resource probe")
        evidence.pin(bench / "receipt.json", index["attempts"][bench.name]["receipt_sha256"])
        evidence.pin(bench / "measurement/benchmark.json", measurement["benchmark_sha256"])
        for name in ("epoch1", "epoch2"):
            evidence.pin(bench / "measurement" / f"{name}.pt", index["attempts"][bench.name]["weights"][name])
        configs = pilot.screen(kind)
        first = stage(evidence, run / paths["screen"], trials, configs, "screen")
        selection = run / paths["refine"]
        final = stage(evidence, selection, trials, first["next"], "refine")
        selected = final["candidate"]
        for cfg in configs + first["next"]:
            curve = check_trial(evidence, trials, cfg, protocol, index, prerequisite, reference)
            if cfg == selected:
                curves[kind] = curve
        if kind == "G":
            fallback = evidence.read(Path(final["checkpoint"]).parent / "config.json")["fallback"]
            require(Path(fallback).resolve() == Path(chosen["B"]["checkpoint"]).resolve(),
                    "G pilot did not use the selected B fallback")
        if kind == "F":
            gate = anp_gate.decide(final, trials)
            require(gate["status"] in ("promote", "exit"), "F promotion decision unresolved")
            decision, receipt = evidence.result(run / plan["gate"], gate["status"])
            require(receipt["selection"] == digest(selection)
                    and decision["candidate_sha256"] == config_hash(selected)
                    and decision["status"] == gate["status"], "Unmatched F gate")
            for cfg in gate["required"]:
                check_trial(evidence, trials, cfg, protocol, index, prerequisite, reference)
            if gate["status"] == "exit":
                del curves[kind]
                continue
        check_loo(evidence, run / paths["loo"], selection, final, protocol)
        chosen[kind] = final
    require(not plan.get("reserve_100") and set(chosen) == set(curves), "Invalid formal cohort or cap")
    cap = epoch_cap(list(curves.values()), protocol)
    return {key:dict(value["candidate"], epochs=cap) for key,value in chosen.items()}


def launch_config(plan, evidence, training):
    model = plan["model"]
    require(model in training, "Requested model did not qualify")
    work = Path(plan["work"]).resolve()
    data = Path(plan["dataset"]).resolve()
    reference = Path(plan["run"]).resolve() / "prep1/reference.json"
    config = dict(model=model, training=training[model], training_sha256=config_hash(training[model]),
                  seeds=list(SEEDS), commit=revision(), f_promoted="F" in training, dataset=str(data),
                  reference=str(reference), prerequisites=str(work / "prerequisites"), output=str(work / model),
                  device=plan.get("device", "cuda"), workers=plan.get("workers", 16),
                  cohort={key:config_hash(value) for key,value in training.items()},
                  test_authorized=False, artifacts=evidence.artifacts)
    require(not Path(config["output"]).exists(), "Use the issued manifest to resume an existing run")
    require(type(config["workers"]) is int and config["workers"] > 0 and
            re.fullmatch(r"cuda(?::\d+)?", config["device"]), "Invalid device or workers")
    return config


def review(plan, evidence):
    training = review_trials(plan, evidence)
    config = launch_config(plan, evidence, training)
    if config["model"] == "G":
        dependency(evidence, Path(plan["work"]).resolve() / "B", training["B"], config)
    return config


def preflight(plan_path):
    """Verify the Phase 3 cohort once. No member of this schedule authorizes a job."""
    evidence = Evidence()
    plan = evidence.read(plan_path)
    training = review_trials(plan, evidence)
    verify_artifacts(evidence.artifacts)
    tasks = {}
    for model in training:
        config = launch_config(dict(plan, model=model), evidence, training)
        task = dict(training=config["training"], training_sha256=config["training_sha256"],
                    output=config["output"], requires=["shared_preparation"])
        if model == "G":
            task["requires"].append("B/v1.json and retained seed-matched B checkpoints")
        else:
            task["approval_sha256"] = config_hash(config)
        tasks[model] = task
    return dict(commit=revision(), plan=str(plan_path.resolve()), plan_sha256=digest(plan_path),
                prerequisites=str(Path(plan["work"]).resolve() / "prerequisites"),
                verified_files=len(evidence.artifacts), evidence_sha256=config_hash(evidence.artifacts),
                seeds=list(SEEDS), workers=plan.get("workers", 16), device=plan.get("device", "cuda"),
                tasks=tasks, phase3_evidence="PASS", launch_authorized=False, test_authorized=False)


def authorize_scope(approval, binding):
    if "cohort_sha256" in approval:
        from src.model_competition.preflight import LAUNCH, cohort_digest
        require(approval.get("action") == "authorize_formal_training" and
                approval.get("test_authorized") is False, "Wrong owner scope")
        owner(approval, "cohort_sha256", cohort_digest(json_read(LAUNCH)))
    else:
        owner(approval, "approval_sha256", binding)


def verify(config):
    """Validate before formal.main attaches its separately verified preparation receipt."""
    _validate_launch(config)
    require(config["training"]["epochs"] == 60, "Formal cap must be 60")
    review_config = dict(config)
    path = Path(review_config.pop("approval_path"))
    approval = json_read(path)
    hashes = dict(review_config["artifacts"])
    require(hashes.pop(str(path)) == digest(path), "Missing owner receipt")
    review_config["artifacts"] = hashes
    for key in ("owner_approval", "rationale", "readiness", "approval_sha256"):
        del review_config[key]
    binding = config_hash(review_config)
    authorize_scope(approval, binding)
    require(binding == config["approval_sha256"] and approval["owner"] == config["owner_approval"]
            and approval["rationale"] == config["rationale"], "Manifest differs from owner review")


def build(plan_path, approval=None, model=None):
    evidence = Evidence()
    result = dict(readiness="BLOCKED", test_authorized=False)
    try:
        from src.model_competition.preflight import LAUNCH, gate, check_b
        require(plan_path.resolve() == LAUNCH and model in ("B", "E", "G"), "Canonical v3 task required")
        require(gate(plan_path)["status"] == "PASS", "Preflight did not pass")
        spec = evidence.read(LAUNCH)
        task = spec["tasks"][model]
        seal = evidence.read(ROOT / spec["seal"], spec["seal_sha256"])
        for path, checksum in seal["files"].items():
            evidence.pin(path, checksum)
        evidence.pin(spec["execution_pin"])
        evidence.pin(Path(spec["dataset"]) / "generation_fingerprint.json")
        evidence.pin(LAUNCH.parent / (model + ".json"), task["config_sha256"])
        result.update(model=model, commit=revision())
        config = {k:spec[k] for k in ("run_id", "seeds", "dataset", "prerequisites", "device",
                                      "workers", "reference", "test_authorized", "preparation_commit")}
        config.update(model=model, commit=revision(), training=task["training"], output=task["output"],
                      training_sha256=task["training_sha256"], formal_config_sha256=task["config_sha256"],
                      f_promoted=False, gp_seal=spec["seal_sha256"], launch_sha256=digest(LAUNCH),
                      cohort={k:v["training_sha256"] for k,v in spec["tasks"].items()},
                      artifacts=evidence.artifacts)
        require(not Path(config["output"]).exists(), "Resume only with the original signed manifest")
        if model == "G":
            dependency(evidence, Path(spec["tasks"]["B"]["output"]), spec["tasks"]["B"]["training"], config)
            check_b(config, spec)
        verify_artifacts(config["artifacts"])
        binding = config_hash(config)
        result.update(approval_sha256=binding, review=config)
        require(approval is not None, "Owner attestation required for this review digest")
        signature = json_read(approval)
        authorize_scope(signature, binding)
        approved = dict(config, approval_sha256=binding, owner_approval=signature["owner"],
                        approval_path=str(approval.resolve()),
                        rationale=signature["rationale"], readiness="PASS",
                        artifacts={**config["artifacts"], str(approval.resolve()):digest(approval)})
        verify(approved)
        return approved
    except (KeyError, IndexError, OSError, TypeError, ValueError, RuntimeError, StopIteration,
            AttributeError, EOFError, BadZipFile) as error:
        result["reason"] = f"{type(error).__name__}: {error}"
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path)
    mode.add_argument("--preflight", type=Path)
    mode.add_argument("--resolve", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--trials", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--model", choices=list("BEFG"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.model and not args.plan:
        parser.error("--model requires --plan")
    if args.verify:
        verify(json_read(args.verify))
        print("VERIFIED", digest(args.verify))
        return
    if not args.output:
        parser.error("--output required")
    if args.preflight:
        schedule = preflight(args.preflight)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        record(args.output, schedule)
        print("EVIDENCE VERIFIED", digest(args.output))
        return
    if args.resolve:
        if not args.trials or not args.approval:
            parser.error("--resolve requires --trials and --approval")
        result = resolve(args.resolve.resolve(), args.trials.resolve(), args.approval.resolve())
    else:
        result = build(args.plan, args.approval, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resolve:
        publish_resolution(args.resolve.resolve(), args.output.resolve(), result)
    else:
        record(args.output, result)
    print(result.get("readiness", "RESOLVED"), digest(args.output))
    if result.get("readiness") == "BLOCKED":
        print(result["reason"])
        raise SystemExit(2)


if __name__ == "__main__":
    main()
