"""Observe one unchanged frozen sampling attempt; never write dataset shards.

This diagnostic uses the exact production seed and static validity callback. It
only records sampling metrics and per-anchor rejection accounting. No random
draws, numerical limits, parameters or generator control flow are changed.
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from sync_common import (SyncError, file_hash, json_bytes, main_guard, now,
                         reject_symlink_parents, write_exclusive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "protocol", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--slot", required=True, type=int)
    args = parser.parse_args()
    for name in ("source_root", "protocol", "manifest", "output"):
        path = getattr(args, name).absolute()
        reject_symlink_parents(path)
        setattr(args, name, path.resolve())
    if args.output.exists():
        parser.error("Use a new diagnostic JSON path; existing files are never overwritten")
    if args.output.suffix.lower() != ".json" or args.source_root in args.output.parents:
        parser.error("Output must be a new JSON outside the immutable source release")
    if not 0 <= args.slot < 200:
        parser.error("Select one existing formal production installation slot 0..199")
    generator_path = args.source_root / "docs/geu_v5_3_2/production_generator.py"
    deployment_path = args.source_root / "DEPLOYMENT_MANIFEST.json"
    deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
    declared = {item["path"]: item["sha256"] for item in deployment["files"]}
    for path in (generator_path, args.protocol, args.manifest):
        if args.source_root not in path.parents or declared.get(path.relative_to(args.source_root).as_posix()) != file_hash(path):
            raise SyncError("Diagnostic input differs from the deployed release: " + str(path))
    spec = importlib.util.spec_from_file_location("sampling_diagnostic_generator", generator_path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    runtime = generator.Runtime(args.source_root, args.protocol, args.manifest)
    if args.model not in runtime.assets:
        parser.error("Model must be one of the frozen representatives")
    if args.slot not in runtime.slots[args.model]:
        parser.error("Installation slot is not present in the frozen manifest")
    case = runtime.case(args.model, args.slot)
    seed = generator.installation_seed("production", case.signature, args.slot, "q")
    import geu_v5.sampling as sampling

    original = sampling.generate
    sampling_path = Path(inspect.getsourcefile(original)).resolve()
    if declared.get(sampling_path.relative_to(args.source_root).as_posix()) != file_hash(sampling_path):
        raise SyncError("Sampling implementation differs from the deployed release")
    lines, first_line = inspect.getsourcelines(original)

    def find(text):
        matches = [first_line + i for i, line in enumerate(lines) if line.strip() == text]
        if len(matches) != 1:
            raise SyncError("Expected one frozen trace point: " + text)
        return matches[0]

    trace_lines = dict(anchor_start=find("accepted=0"), attempt=find("move=rng.normal(size=6)"),
                       guard=find("if np.any(q<lo) or np.any(q>hi):"),
                       accept=find('parents[len(xs)-1]=int(parent)'), local_end=find("n_boundary=0"))
    guard_continue = trace_lines["guard"] + 1
    if lines[guard_continue - first_line].strip() != "continue":
        raise SyncError("Unexpected frozen local guard block")
    trace_lines["guard_continue"] = guard_continue
    trace_records, metrics, active = [], {}, None

    def finish_anchor(frame):
        nonlocal active
        if active is None:
            return
        rejects = frame.f_locals["rejects"]
        active["invalid_rejections"] = int(rejects["local_invalid"]) - active.pop("invalid_before")
        active["equivalent_rejections"] = int(rejects["local_equivalent"]) - active.pop("equivalent_before")
        active["accounting_closed"] = active["attempts"] == sum(active[key] for key in
            ("accepted", "guard_rejections", "invalid_rejections", "equivalent_rejections"))
        trace_records.append(active)
        active = None

    def trace(frame, event, arg):
        nonlocal active
        if frame.f_code is not original.__code__:
            return None
        if event == "line":
            line = frame.f_lineno
            values = frame.f_locals
            if line == trace_lines["anchor_start"]:
                finish_anchor(frame)
                parent = int(values["parent"])
                anchor = values["anchors"][parent]
                span = values["span"]
                active = dict(parent=parent, attempts=0, accepted=0, guard_rejections=0,
                              invalid_before=int(values["rejects"]["local_invalid"]),
                              equivalent_before=int(values["rejects"]["local_equivalent"]),
                              lower_guard_distance_fraction=((anchor - values["lo"]) / span).tolist(),
                              upper_guard_distance_fraction=((values["hi"] - anchor) / span).tolist())
            elif active is not None:
                if line == trace_lines["attempt"]:
                    active["attempts"] += 1
                elif line == trace_lines["guard_continue"]:
                    active["guard_rejections"] += 1
                elif line == trace_lines["accept"]:
                    active["accepted"] += 1
                elif line == trace_lines["local_end"]:
                    finish_anchor(frame)
        elif event == "return":
            finish_anchor(frame)
        return trace

    def observe_return(*positional, **keywords):
        result = original(*positional, **keywords)
        metrics.update(result.metrics)
        return result

    if sys.gettrace() is not None:
        raise SyncError("An existing Python trace is active; refusing to replace it")
    report = dict(schema_version=1, status="DIAGNOSTIC_RUNNING", started_at_utc=now(),
                  code_commit=deployment["commit"], model=args.model, slot=args.slot,
                  fk_signature=case.signature, production_q_seed=seed,
                  source_root=str(args.source_root), protocol_sha256=file_hash(args.protocol),
                  manifest_sha256=file_hash(args.manifest), generator_sha256=file_hash(generator_path),
                  sampling_sha256=file_hash(sampling_path), trace_lines=trace_lines,
                  parameters_modified=False, random_draws_modified=False, dataset_shards_written=False,
                  execution="One call to unchanged production full_grid; trace only observes sampling.generate")
    started = time.perf_counter()
    sampling.generate = observe_return
    try:
        sys.settrace(trace)
        generator.full_grid(runtime, case, seed)
        report["status"] = "SAMPLING_COMPLETE"
    except Exception as exc:
        report.update(status="SAMPLING_FAILED", error_type=type(exc).__name__, error=str(exc))
    finally:
        sys.settrace(None)
        sampling.generate = original
    report.update(finished_at_utc=now(), elapsed_s=time.perf_counter() - started,
                  sampling_metrics=metrics, local_anchor_trace=trace_records,
                  local_trace_totals={key: sum(row[key] for row in trace_records) for key in
                                      ("attempts", "accepted", "guard_rejections", "invalid_rejections", "equivalent_rejections")},
                  local_accounting_closed=bool(trace_records) and all(row["accounting_closed"] for row in trace_records),
                  deficient_anchor_count=sum(row["accepted"] < 4 for row in trace_records))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_exclusive(args.output, json_bytes(report))
    print(json.dumps(dict(status=report["status"], output=str(args.output),
                          counts=metrics.get("counts"), local_trace_totals=report["local_trace_totals"],
                          deficient_anchor_count=report["deficient_anchor_count"]), ensure_ascii=False))
    # A successfully recorded expected sampling failure is a successful diagnostic.
    return 0 if metrics else 1


if __name__ == "__main__":
    main_guard(lambda: sys.exit(main()))
