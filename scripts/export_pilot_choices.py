"""Export a compact diagnostic snapshot from JSON receipts. No model or dataset imports."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import fmean

if __package__:
    from .summarize_neural_readiness import CONFIG, CORE, FOLDS, config_hash, sha
else:
    from summarize_neural_readiness import CONFIG, CORE, FOLDS, config_hash, sha


FILENAME = "pilot_choice_summary.json"
PROTOCOL = CONFIG / "protocol.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path, expected=None):
    if not path.is_file():
        raise FileNotFoundError(path.name)
    require(path.suffix == ".json", "Expected a JSON receipt")
    if expected is not None:
        require(sha(path) == expected, f"Hash mismatch in {path.name}")
    return json.loads(path.read_text(encoding="utf8"))


def result(path, *, gate=False):
    receipt = load(path.parent / "receipt.json")
    valid = {"promote", "exit", "pending", "owner_review_F7"} if gate else {"complete"}
    require(receipt["status"] in valid, "Unsuccessful result receipt")
    if not gate:
        require(receipt["protocol"] == sha(PROTOCOL), "Different diagnostic protocol")
    payload = load(path, receipt["result_sha256"])
    return payload, receipt


def vector(values, size):
    require(len(values) == size and all(math.isfinite(x) for x in values), "Invalid score vector")
    return values


def core(values):
    # coordinates() writes 14 pooled values before its 13 budget-specific blocks.
    return vector(values[:len(CORE)], len(CORE))


def identity(run, key, kind, epochs, receipt):
    require(re.fullmatch("[0-9a-f]{64}", key), "Invalid trial key")
    trial = load(run / "trials" / key / "config.json")
    cfg = trial["config"]
    require(config_hash(cfg) == key and cfg["model"] == kind and cfg["epochs"] == epochs
            and trial["commit"] == receipt["commit"] and trial["seed"] == receipt["seed"] == 17,
            "Trial identity differs from stage")
    return cfg


def choice(run, path, kind, epochs, limit):
    payload, receipt = result(path)
    decision = payload["decision"]
    selected, front = decision["selected"], decision["review"]
    scores = decision["evidence"][0]["scores"]
    require(len(scores) == 4 and len(set(selected)) == len(selected)
            and set(selected + front) <= scores.keys(), "Invalid shortlist")
    summary = dict(commit=receipt["commit"], result_sha256=receipt["result_sha256"],
                   receipt_sha256=sha(path.parent / "receipt.json"), selected=selected, review=front)
    if "resolution" in payload:
        resolution = payload["resolution"]
        original = (run / resolution["original"]).resolve()
        require(original.is_relative_to(run), "Original choice outside pilot run")
        raw, previous = result(original)
        fixed, options = set(raw["decision"]["selected"]), set(raw["decision"]["review"])
        require(options and fixed <= set(selected) <= fixed | options and not front
                and receipt["original_sha256"] == previous["result_sha256"]
                and receipt["approval_sha256"] == resolution["approval_sha256"]
                and all(previous[k] == receipt[k] for k in ("commit", "seed", "fingerprint")),
                "Invalid manual resolution")
        summary.update(original_sha256=receipt["original_sha256"], approval_sha256=receipt["approval_sha256"])
    if front:
        summary["status"] = "OWNER_REVIEW"
        return summary, payload
    require(len(selected) == limit, "Incomplete selection")
    picks = [dict(config_sha256=k, config=identity(run, k, kind, epochs, receipt),
                  full=core(scores[k])) for k in selected]
    if limit == 2:
        summary["parents"] = picks
    else:
        require(payload["candidate"] == picks[0]["config"], "Mismatched refinement candidate")
        summary["winner"] = picks[0]
    summary["status"] = "COMPLETE"
    return summary, payload


def trajectory(run, winner, summary, protocol):
    root = run / "trials" / winner["config_sha256"]
    timeline = summary["trajectory"] = []
    for n in range(1, protocol["refine_epochs"]+1):
        pointer = root / f"completed_{n:03}.json"
        closed = load(pointer)
        require(re.fullmatch(f"epoch_{n:03}_[0-9a-f]+", closed["path"]), "Invalid epoch pointer")
        folder, files = root / closed["path"], closed["files"]
        report = load(folder / "report.json", files["report.json"])
        logs = [load(folder / f"{k}.json", files[f"{k}.json"]) for k in FOLDS]
        main = logs[0]
        last = n == protocol["refine_epochs"]
        require(report["count"] == protocol["validation" if last else "monitor"]
                and all(m["epoch"] == n and not m["failed"] and not m["invalid"]
                        and m["sha256"] == files[f"{k}.pt"] for m,k in zip(logs, FOLDS, strict=True))
                and sum(main["tasks"].values()) == 2*protocol["pilot"], "Incomplete epoch receipts")
        entry = dict(epoch=n, pointer_sha256=sha(pointer), main_sha256=main["sha256"],
                     losses=main["losses"], updates=main["update_count"], lr=main["learning_rate"],
                     gradient_norm=main["gradient_norm"], parameter_change=main["parameter_change"],
                     train_probe=report["train_probe"], monitor=core(report["monitor"]),
                     main_s=main["elapsed_s"], shadows_s=sum(m["elapsed_s"] for m in logs[1:]),
                     monitor_s=report["monitor_seconds"], gpu_peak_bytes=max(m["gpu_peak_bytes"] for m in logs))
        for mode in (("X6a", "X6b") if last else ("X6a",)):
            name = f"{mode}/ledger.json"
            ledger = load(folder / name, files[name])
            require(ledger["status"] == "complete" and ledger["installations"] == protocol["pilot"]
                    and ledger["requests"] == 2*protocol["pilot"]*len(protocol["budgets"]),
                    "Incomplete innovation fit")
            entry[f"{mode}_oof_s"] = ledger["seconds"]
        timeline.append(entry)
    full = core(report["full"])
    require(report["cross"]["count"] == protocol["monitor"]
            and all(math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-11)
                    for x,y in zip(full, winner["full"], strict=True)), "Endpoint score mismatch")
    summary.update(full=full, cross_monitor=core(report["cross"]["monitor"]),
                   full_including_monitor_s=report["full_seconds"],
                   cross_monitor_s=report["cross"]["monitor_seconds"], params=report["params"],
                   median_latency_by_budget_s=vector(report["median_latency"], len(protocol["budgets"])),
                   main_total_s=sum(x["main_s"] for x in timeline),
                   shadows_total_s=sum(x["shadows_s"] for x in timeline),
                   recorded_hashes={name:files[name] for name in
                                    [*(f"{k}.pt" for k in FOLDS), "full.npz", "report.json",
                                     "X6a/stats.json", "X6b/stats.json"]})


def loo_summary(path, kind, summary, protocol):
    data, receipt = result(path)
    require(data["model"] == kind and receipt["selection"] == summary["refine"]["result_sha256"]
            and data["methods"] == ["five_fold", "leave_one_command_out"]
            and data["budgets"] == protocol["budgets"] and data["loo_per_model"] == protocol["loo_per_model"]
            and all(data["checkpoints"][name] == checksum for name,checksum in summary["recorded_hashes"].items()
                    if name.endswith(".pt") or name == "X6b/stats.json"), "Unmatched LOO evidence")
    out = dict(result_sha256=receipt["result_sha256"], seconds=data["seconds"], workers=data["workers"],
               methods=data["methods"], columns=data["columns"], paired_sha256=data["paired_sha256"])
    for role in ("Train", "Validation"):
        panel = data[role]
        deltas = panel["loo_minus_five"]
        require(panel["installations"] == 53*protocol["loo_per_model"]
                and len(deltas) == len(protocol["budgets"]), "Incomplete LOO panel")
        values = [vector(row, len(data["columns"])) for row in deltas]
        out[role] = dict(installations=panel["installations"],
                         total_complement_fits=vector(panel["total_complement_fits"], 2),
                         total_center_worker_s=vector(panel["total_center_worker_s"], 2),
                         mean_loo_minus_five=[fmean(col) for col in zip(*values, strict=True)])
    return out


def gate_summary(path, summary):
    data, receipt = result(path, gate=True)
    winner = summary["refine"]["winner"]
    require(receipt["selection"] == summary["refine"]["result_sha256"]
            and receipt["status"] == data["status"] and data["candidate_sha256"] == winner["config_sha256"],
            "Unmatched F gate")
    rows = data["comparisons"]
    if data["status"] != "pending":
        require(rows and rows[0]["checkpoint"] == summary["recorded_hashes"]["main.pt"]
                and rows[0]["promote"] == (data["status"] == "promote"), "F gate mismatch")
    return dict(status=data["status"], result_sha256=receipt["result_sha256"],
                matched_e_sha256=data.get("e_sha256"), missing_controls=len(data["missing"]),
                comparisons=[{k:row[k] for k in ("checkpoint", "kl_per_dim", "loading", "improved",
                                                "harmed", "require_F7", "promote")} for row in rows])


def family(run, plan, kind, protocol, summary):
    summary["phase"] = "screen"
    paths = plan["choices"].get(kind)
    if not paths:
        summary["missing"] = "choice paths"
        return
    screen, first = choice(run, run / paths["screen"], kind, protocol["screen_epochs"], 2)
    summary["screen"] = screen
    if screen["review"]:
        return
    summary["phase"] = "refine"
    if not paths.get("refine"):
        return
    refined, last = choice(run, run / paths["refine"], kind, protocol["refine_epochs"], 1)
    summary["refine"] = refined
    require({config_hash(cfg) for cfg in first["next"]} == set(last["decision"]["evidence"][0]["scores"]),
            "Refinement does not match selected screen parents")
    if refined["review"]:
        return
    summary["phase"] = "trajectory"
    winner = refined["winner"]
    trajectory(run, winner, summary, protocol)
    if kind == "F":
        summary["phase"] = "gate"
        if not plan.get("gate"):
            return
        gate = summary["gate"] = gate_summary(run / plan["gate"], summary)
        if gate["status"] == "exit":
            summary.update(status="EXIT", phase="closed", loo="NOT_REQUIRED")
            return
        if gate["status"] != "promote":
            return
    summary["phase"] = "loo"
    if not paths.get("loo"):
        return
    summary["loo"] = loo_summary(run / paths["loo"], kind, summary, protocol)
    cfg = dict(winner["config"], epochs=protocol["formal_epoch_cap"])
    summary.update(status="COMPLETE", phase="closed",
                   formal=dict(config=cfg, config_sha256=config_hash(cfg), seeds=protocol["formal_seeds"]))


def export(plan_path, output):
    plan, protocol = load(plan_path), load(PROTOCOL)
    run = (plan_path.parent / plan["run"]).resolve()
    snapshot = dict(run=run.name, plan_sha256=sha(plan_path), protocol_sha256=sha(PROTOCOL),
                    pilot_seed=protocol["pilot_seed"], train_panel=protocol["pilot"],
                    monitor_panel=protocol["monitor"], validation=protocol["validation"],
                    budgets=protocol["budgets"], columns=CORE, formal_epoch_cap=protocol["formal_epoch_cap"],
                    formal_seeds=protocol["formal_seeds"], families={}, selection_only=True)
    for kind in "BEGF":
        summary = dict(status="PENDING")
        snapshot["families"][kind] = summary
        try:
            family(run, plan, kind, protocol, summary)
            json.dumps(summary, allow_nan=False)
        except FileNotFoundError as exc:
            summary["missing"] = str(exc)
        except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            snapshot["families"][kind] = dict(status="INVALID", phase=summary["phase"],
                                              error=type(exc).__name__ + " " + str(exc)[:120])
    target = output if output.name == FILENAME else output / FILENAME
    content = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf8") as stream:
        stream.write(content + "\n")
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=CONFIG / "launch_review.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot = export(args.plan, args.output)
    print({kind:row["status"] for kind,row in snapshot["families"].items()})


if __name__ == "__main__":
    main()
