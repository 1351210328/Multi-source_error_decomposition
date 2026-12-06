"""Snapshot existing Phase 3 evidence without importing a model or opening any dataset."""
import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/deep_learning_competition"
MODELS = "BEFG"
FOLDS = ("main", "shadow0", "shadow1", "shadow2")
CORE = ("G_t", "G_r", "E_t", "E_r") + tuple(
    f"{task}_{name}" for task in "AB"
    for name in ("position_mm", "rotation_deg", "R_t", "R_r", "joint_nll"))


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def write(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def table(path, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def error_text(value):
    # Tracebacks can contain absolute paths, installation keys and command arguments.
    last = str(value).strip().splitlines()[-1:] or [""]
    text = re.sub(r"\S*[/\\]\S*|\b[0-9a-fA-F]{8,}\.\d+\b", "<redacted>", last[0])
    return text[:230]


def test_groups():
    expected = set()
    for pattern in ("test_neural*.py", "test_dl*.py", "test_innovation*.py", "test_launch_manifest.py"):
        for path in (ROOT / "tests").glob(pattern):
            for cls in ast.parse(path.read_text(encoding="utf8")).body:
                if isinstance(cls, ast.ClassDef):
                    expected.update(f"{path.stem}.{cls.name}.{fn.name}" for fn in cls.body
                                    if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_"))
    isolation = ("rating_hidden", "masked_request_and_data_boundary", "frozen_membership", "held_group",
                 "f_prior_isolation", "public_grid_equivalence", "train_scoped_physics",
                 "no_access_to_held", "train_boundary", "complement_isolation", "prefix_boundary")
    return dict(unit_test=expected,
                physics_test={key for key in expected if key.startswith("test_neural_physics.")},
                probability_test={key for key in expected if key.startswith("test_innovation")
                                  or key.endswith("test_joint_nll_and_units")},
                data_isolation={key for key in expected if any(word in key for word in isolation)})


def tests(run, output, prefix):
    logs = sorted((run / "logs").glob("tests_*/*/stderr.log"), key=lambda p: p.stat().st_mtime_ns)
    if not prefix and logs:
        prefix = logs[-1].parents[1].name.removeprefix("tests_")
    cases, attempts = {}, []
    # A library warning can split unittest's case header and trailing status.
    pattern = re.compile(r"^(test_\w+) \((?:tests\.)?(test_\w+\.\w+)(?:\.\1)?\) \.\.\. "
                         r"(?:(?!^test_|^Ran ).*?\n)*?"
                         r"(ok|FAIL|ERROR|skipped|expected failure|unexpected success)\b", re.M)
    for path in logs:
        folder = path.parents[1].name.removeprefix("tests_")
        if not (folder.startswith(prefix) or prefix.startswith(folder)):
            continue
        finish = read(path.parent / "finish.json")
        commit = finish.get("git_commit", folder)
        text = path.read_text(encoding="utf8", errors="replace")
        matches = pattern.findall(text)
        count = re.search(r"^Ran (\d+) tests? in ([\d.]+)s", text, re.M)
        status = finish.get("status", "OPEN")
        if finish and (not commit.startswith(prefix) or not commit.startswith(folder)):
            status = "SHA_MISMATCH"
        elif status == "PASS" and (finish.get("returncode") != 0 or not count
                                   or int(count[1]) != len(matches) or not re.search("^OK\\b", text, re.M)):
            status = "UNVERIFIED"
        attempts.append(dict(log=path.relative_to(run).as_posix(), sha256=sha(path), commit=commit,
                             status=status, returncode=finish.get("returncode"), parsed=len(matches),
                             ran=int(count[1]) if count else None, seconds=float(count[2]) if count else None,
                             errors=[error_text(line) for line in text.splitlines()
                                     if re.match(r"^(?:\w+Error|\w+Exception|FAIL|ERROR):", line)][:10]))
        for name, cls, result in matches:
            cases[f"{cls}.{name}"] = result if status == "PASS" or result != "ok" else status
    reports = {}
    for group, expected in test_groups().items():
        results = {name: cases.get(name, "MISSING") for name in sorted(expected)}
        passed = sum(value == "ok" for value in results.values())
        complete = bool(expected) and passed == len(expected)
        if group == "unit_test" and any(r["status"] != "PASS" for r in attempts):
            complete = False
        report = dict(test_sha=prefix, expected=len(expected), passed=passed,
                      status="PASS" if complete else "CHECK", cases=results)
        if group == "unit_test":
            report.update(attempts=attempts, other_cases={k:v for k,v in cases.items() if k not in expected})
        else:
            report["source"] = "unit_test_report.json"
            report["source_sha256"] = sha(output / "unit_test_report.json")
        write(output / f"{group}_report.json", report)
        reports[group] = report
    return reports


def benchmark(folder, model):
    receipt = read(folder / "receipt.json") or read(folder / "started.json")
    path = folder / "measurement/benchmark.json"
    result = read(path)
    row = dict(model=model, attempt=folder.name, commit=receipt.get("commit"),
               status=receipt.get("status", "OPEN"), error=error_text(receipt.get("error", "")),
               gpu=receipt.get("gpu"), seed=receipt.get("seed"), device=result.get("device"))
    if not result:
        if row["status"] == "complete":
            row.update(status="INVALID", error="missing benchmark.json")
        return row
    training, single, throughput = result["training"], result["single_512"], result["throughput"]
    first, second = training["epoch1"], training["epoch2"]
    row.update(benchmark_sha256=sha(path), config_sha256=training["config_sha256"],
               fit_installations=sum(first["tasks"].values())//2,
               train_probe_total=len(result["train"]), batch=training["effective_batch"],
               exact_resume=training["recovery_exact"], restore_s=training["restore_seconds"],
               epoch1_s=first["elapsed_s"], epoch2_s=second["elapsed_s"],
               loss1=first["losses"]["loss"], loss2=second["losses"]["loss"],
               train_gpu_peak_bytes=training["peak_bytes"], cpu_parent_peak_bytes=result["cpu_peak_bytes"],
               checkpoint_bytes=second["checkpoint_bytes"], checkpoint_write_s=second["write_hash_seconds"],
               elapsed_s=result["elapsed_s"], views=len(result["views"]), **single, **throughput)
    full = result["views"]["full"]
    row.update(x6a_center_s=full["center_seconds"]["X6a"], x6b_center_s=full["center_seconds"]["X6b"],
               x6a_gp_s=full["X6a_C"]["gp_seconds"], x6b_gp_s=full["X6b_C"]["gp_seconds"],
               control=full["control"]["code"], control_change=full["control"]["max_center_difference"])
    if (result["model"] != model or row["benchmark_sha256"] != receipt.get("result_sha256")
            or row["installations"] != len(result["monitor"]) or single["support_rows"] != 512
            or row["fit_installations"] != 4 or row["train_probe_total"] != 8
            or sha(path.parent / "throughput.npz") != throughput["sha256"]
            or len(result["views"]) != 5 or not training["recovery_exact"]):
        if row["status"] == "complete":
            row.update(status="INVALID", error="receipt, dimensions or recovery mismatch")
    return row


def resources(run):
    rows = []
    for model in MODELS:
        folders = sorted(p for p in run.glob(f"bench{model}*") if p.is_dir())
        if not folders:
            rows.append(dict(model=model, attempt="", status="MISSING"))
        for folder in folders:
            try:
                rows.append(benchmark(folder, model))
            except (KeyError, ValueError, OSError, TypeError) as exc:
                rows.append(dict(model=model, attempt=folder.name, status="INVALID", error=error_text(exc)))
    return rows


def checkpoints(folder, names, expected=None):
    found = {}
    for name in names:
        path = folder / (name + ".pt")
        side = path.with_suffix(".json")
        if not side.is_file() and expected is None:
            continue
        meta = read(side)
        if not meta or sha(path) != meta["sha256"] or path.stat().st_size != meta["checkpoint_bytes"]:
            raise ValueError(f"checkpoint mismatch {folder.name}/{name}")
        if expected and (expected[path.name] != meta["sha256"] or expected[side.name] != sha(side)):
            raise ValueError(f"epoch manifest mismatch {folder.name}/{name}")
        found[name] = meta["sha256"]
    return found


def trial(directory, row, manifest, protocol):
    monitor_n, validation_n = protocol["monitor"], protocol["validation"]
    identity = read(directory / "config.json")
    config = identity["config"]
    if directory.name != config_hash(config):
        raise ValueError("trial config SHA mismatch")
    row.update(config, commit=identity["commit"], seed=identity["seed"], status="OPEN")
    entry = dict(commit=identity["commit"], seed=identity["seed"], inputs=identity["inputs"],
                 reference=identity["reference"], manifest_sha256=sha(directory / "config.json"),
                 epochs=[])
    manifest[directory.name] = entry
    for epoch in range(1, config["epochs"]+1):
        pointer = directory / f"completed_{epoch:03}.json"
        closed = read(pointer)
        if not closed:
            # Failed attempts and partial saves are visible but never count towards selection.
            entry["open"] = {}
            for pending in sorted(directory.glob(f"epoch_{epoch:03}_*")):
                entry["open"][pending.name] = checkpoints(pending, FOLDS)
            row["partial_checkpoints"] = sum(map(len, entry["open"].values()))
            break
        if not re.fullmatch(f"epoch_{epoch:03}_[0-9a-f]+", closed["path"]):
            raise ValueError("invalid epoch directory")
        folder = directory / closed["path"]
        files = closed["files"]
        final = epoch == config["epochs"]
        required = ["report.json", "X6a_monitor.npz", "X6a/ledger.json"]
        if final:
            required.extend(["full.npz", "X6b_monitor.npz", "X6b/ledger.json"])
        for name in required:
            if sha(folder / name) != files[name]:
                raise ValueError(f"invalid epoch {epoch} {name}")
        saved = checkpoints(folder, FOLDS, files)
        report, main = read(folder / "report.json"), read(folder / "main.json")
        for mode in (("X6a", "X6b") if final else ("X6a",)):
            ledger = read(folder / mode / "ledger.json")
            if (ledger["status"] != "complete" or ledger["installations"] != protocol["pilot"]
                    or ledger["requests"] != protocol["pilot"] * 2 * len(protocol["budgets"])):
                raise ValueError(f"incomplete {mode} OOF extraction")
        if (main["epoch"] != epoch or report["count"] != (validation_n if final else monitor_n)
                or main["invalid"] or main["failed"] or sum(main["tasks"].values()) != 2*protocol["pilot"]):
            raise ValueError(f"invalid epoch {epoch} sample counts")
        if final and report["cross"]["count"] != monitor_n:
            raise ValueError("incomplete X6b panel")
        row.update(completed=epoch, fit_installations=sum(main["tasks"].values())//2,
                   monitor=monitor_n, full=validation_n if final else 0,
                   x6b=monitor_n if final else 0, status="COMPLETE" if final else "OPEN",
                   updates=main["update_count"], gradient=main["gradient_norm"],
                   parameter_change=main["parameter_change"], train_probe=report["train_probe"],
                   **main["losses"])
        for key, values in (("monitor", report["monitor"]), ("full", report.get("full", [])),
                            ("cross", report.get("cross", {}).get("monitor", []))):
            if values:
                row.update(zip((key + "_" + k for k in CORE), values[:14], strict=True))
        entry["epochs"].append(dict(path=closed["path"], pointer_sha256=sha(pointer), weights=saved,
                                    train_loss=main["losses"]["loss"], train_s=main["elapsed_s"],
                                    monitor_s=report["monitor_seconds"], monitor=report["monitor"][:14]))


def trials(run, protocol, errors):
    configs, decisions, manifest = {}, {}, {}
    for kind in MODELS:
        base = read(CONFIG / f"{kind}.json")
        for change in ({}, {"learning_rate": .0001}, {"learning_rate": .001}, {"batch": 2}):
            config = dict(base, epochs=protocol["screen_epochs"], **change)
            configs[config_hash(config)] = config
    for path in sorted([*run.glob("*/result.json"), *run.glob("*/choice/result.json")]):
        # Read only completed shortlist decisions. A trial endpoint cannot promote itself.
        receipt = read(path.parent / "receipt.json")
        if "choose" not in receipt.get("command", []):
            continue
        if receipt.get("status") != "complete" or sha(path) != receipt.get("result_sha256"):
            errors.append(f"{path.parent.name} invalid selection receipt")
            continue
        result = read(path)
        for key in ("selected", "review"):
            for digest in result["decision"][key]:
                decisions[digest] = key
        for config in result.get("next", []):
            configs[config_hash(config)] = config
    for path in sorted((run / "trials").glob("*/config.json")):
        configs[path.parent.name] = read(path).get("config", {})
    rows = []
    for key, config in configs.items():
        directory = run / "trials" / key
        row = dict(model=config.get("model"), stage="screen" if config.get("epochs") ==
                   protocol["screen_epochs"] else "refine", config_sha256=key, status="MISSING",
                   completed=0, decision=decisions.get(key, ""), error="")
        row.update(config)
        if directory.is_dir():
            try:
                trial(directory, row, manifest, protocol)
            except (KeyError, OSError, ValueError, TypeError) as exc:
                row.update(status="INVALID", error=error_text(exc))
                errors.append(f"{key[:12]} {row['error']}")
        rows.append(row)
    return rows, manifest


def resolved_choices(run, rows, plan):
    """Keep the automatic decision alongside the final, receipt-bound shortlist."""
    if Path(plan["run"]).resolve() != run:
        raise ValueError("Plan belongs to a different pilot")
    for kind in MODELS:
        for stage in ("screen", "refine"):
            path = run / plan["choices"][kind][stage]
            receipt = read(path.parent / "receipt.json")
            if receipt.get("status") != "complete" or receipt["result_sha256"] != sha(path):
                raise ValueError(f"Missing or changed {kind} {stage} receipt")
            payload = read(path)
            decision = payload["decision"]
            candidates = decision["evidence"][0]["scores"]
            selected = set(decision["selected"])
            if decision["review"] or len(selected) != (2 if stage == "screen" else 1):
                raise ValueError(f"Unresolved {kind} {stage}")
            if "resolution" in payload:
                resolution = payload["resolution"]
                approval = Path(resolution["approval"])
                if (sha(approval) != receipt["approval_sha256"]
                        or sha(Path(resolution["original"])) != receipt["original_sha256"]
                        or set(read(approval)["selected"]) != selected):
                    raise ValueError("Decision differs from authorization")
            for row in rows:
                key = row["config_sha256"]
                if key in candidates:
                    if row["model"] != kind or row["stage"] != stage:
                        raise ValueError("Decision refers to another model or stage")
                    row["resolved_decision"] = "selected" if key in selected else "excluded"
                    row["selection_sha256"] = receipt["result_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--test-sha", default="")
    parser.add_argument("--plan", type=Path, help="Include resolved decisions for a completed pilot")
    args = parser.parse_args()
    run, out = args.run.resolve(strict=True), args.output.resolve()
    if not run.is_dir() or (args.test_sha and not re.fullmatch("[0-9a-f]{7,40}", args.test_sha)):
        parser.error("Expected a run directory and a valid commit prefix")
    out.mkdir(parents=True, exist_ok=False)
    protocol = read(CONFIG / "protocol.json")
    stamp = datetime.now(timezone.utc).isoformat()
    errors = []
    reports = tests(run, out, args.test_sha)
    benches = resources(run)
    attempts = {}
    for path in sorted([*run.glob("*/receipt.json"), *run.glob("*/trial*/receipt.json"),
                        *run.glob("*/choice/receipt.json")]):
        receipt = read(path)
        name = path.parent.relative_to(run).as_posix()
        if receipt.get("status") == "failed":
            errors.append(f"{name} {error_text(receipt.get('error', 'failed'))}")
        keys = ("status", "commit", "seed", "fingerprint", "config_sha256", "protocol",
                "versions", "model_config", "result_sha256", "gpu")
        attempts[name] = {k:receipt[k] for k in keys if k in receipt}
        attempts[name]["receipt_sha256"] = sha(path)
        if name == "prerequisites":
            attempts[name]["fits"] = [
                {k:fit[k] for k in ("fold", "fit", "held", "fit_hash", "held_hash",
                                      "monitor_hash", "input_sha256", "seconds")}
                for fit in receipt.get("fits", [])]
            panels = read(path.parent / "panels.json")
            attempts[name]["counts"] = {k:len(panels[k]) for k in ("train", "monitor") if k in panels}
    for row in benches:
        attempt = row["attempt"]
        if attempt:
            try:
                saved = checkpoints(run / attempt / "measurement", ("epoch1", "epoch2"))
                attempts.setdefault(attempt, {})["weights"] = saved
                if row["status"] == "complete" and len(saved) != 2:
                    raise ValueError("missing benchmark checkpoints")
            except (OSError, KeyError, ValueError) as exc:
                row.update(status="INVALID", error=error_text(exc))
            if row["status"] == "INVALID":
                errors.append(f"{attempt} {row['error']}")
    table(out / "resource_benchmark_report.csv", benches)
    rows, checkpoints_by_config = trials(run, protocol, errors)
    if args.plan:
        resolved_choices(run, rows, read(args.plan))
    table(out / "hyperparameter_selection_report.csv", rows)
    write(out / "checkpoint_manifest.json",
          dict(run=run.name, created_utc=stamp, protocol_sha256=sha(CONFIG / "protocol.json"),
               script_sha256=sha(Path(__file__)), attempts=attempts, trials=checkpoints_by_config,
               errors=errors, monitor_order=CORE, formal_training_authorized=False,
               reports={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
    lines = ["# 深度学习诊断训练快照", "", f"运行 `{run.name}` · {stamp}",
             "", "## 已有证据", ""]
    for name in ("prerequisites", "prep1"):
        receipt = attempts.get(name, {})
        lines.append(f"- {name} {receipt.get('status', 'MISSING')} · {receipt.get('commit', '—')}")
    panels = attempts.get("prerequisites", {}).get("counts", {})
    lines.append(f"- Train 诊断面板 {panels.get('train', '—')}/{protocol['pilot']}，"
                 f"Validation 监控面板 {panels.get('monitor', '—')}/{protocol['monitor']}，"
                 f"完整 V1 要求 {protocol['validation']} 个安装。")
    for name, result in reports.items():
        lines.append(f"- {name} {result['status']} · {result['passed']}/{result['expected']}")
    lines += ["", "## 候选筛选", "", "|架构|测量完成/尝试|初筛完成/计划|精搜完成/已登记|闭合轮次|完整 V1 次数|",
              "|---|---:|---:|---:|---:|---:|"]
    for kind in MODELS:
        measured = [b for b in benches if b["model"] == kind and b["attempt"]]
        selected = [r for r in rows if r["model"] == kind]
        counts = []
        for stage in ("screen", "refine"):
            planned = [r for r in selected if r["stage"] == stage]
            counts.append(f"{sum(r['status']=='COMPLETE' for r in planned)}/{len(planned)}" if planned else "待登记")
        lines.append(f"|{kind}|{sum(b['status']=='complete' for b in measured)}/{len(measured)}|"
                     f"{counts[0]}|{counts[1]}|{sum(r['completed'] for r in selected)}|"
                     f"{sum(r.get('full',0)==protocol['validation'] for r in selected)}|")
    lines += ["", "测量使用独立的短程资源探针。CSV 按尝试列出实际安装数、设备、时间和内存，CPU 峰值仅统计父进程。"
              "初筛与精搜只计入完成权重、监控及终点评分哈希核验的轮次。未闭合权重单列。"
              "完整 V1 与 X6b 监控按各自分母报告。F 晋级以独立门槛回执为准。", "",
              "配置进度与指标见 [筛选表](hyperparameter_selection_report.csv)，"
              "资源见 [测量表](resource_benchmark_report.csv)，"
              "运行版本、分轮摘要与哈希见 [清单](checkpoint_manifest.json)。", "",
              "## 已记录的异常", ""]
    lines.extend([f"- {item}" for item in errors] or ["现有运行回执未记录错误。缺失及未闭合任务见表。"])
    with (out / "pilot_training_report.md").open("x", encoding="utf8") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
