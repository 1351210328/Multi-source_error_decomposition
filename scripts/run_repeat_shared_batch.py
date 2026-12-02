"""Supervise the approved shared-field production launcher and one read-only full audit."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from launch_production import ASSETS, SHARED_APPROVED
from sync_common import json_bytes, write_exclusive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "dataset", "records", "reports"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.release.resolve(strict=True)
    if json.loads((root/"DEPLOYMENT_MANIFEST.json").read_bytes())["commit"] != root.name:
        raise ValueError("Release directory must be named by its published commit")
    preflight = json.loads((args.reports/"launcher_check_summary.json").read_bytes())
    cleanup = json.loads((args.reports/"cleanup_result_summary.json").read_bytes())
    if (preflight["inputs"]["output"] != str(args.dataset) or preflight["inputs"]["release"] != str(root)
            or cleanup["status"] not in ("DELETED", "ALREADY_ABSENT") or Path(cleanup["target"]).exists()):
        raise ValueError("Preflight or cleanup does not match this batch")
    from shutil import disk_usage
    free = disk_usage(args.dataset.parent).free
    if not args.resume and free < 20_000_000_000:
        raise RuntimeError(f"Insufficient disk for historical 17.5 GB dataset: {free}")
    args.records.mkdir(exist_ok=True)
    def command(script, *params):
        return [sys.executable, "-B", str(root/"scripts"/script), *map(str, params)]
    launch = command("launch_production.py","--profile","repeat-shared","--release",root,
                     "--records",args.records,"--output",args.dataset,"--workers",args.workers)
    if args.resume:
        launch.append("--resume")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    def stamp():
        return datetime.now(timezone.utc).isoformat()
    print(json.dumps(dict(started=stamp(), free_bytes=free, launch=launch)), flush=True)
    proc = subprocess.Popen(launch, env=env, start_new_session=True)
    first = args.reports / "first_shard_validation.json"
    while True:
        rc = proc.poll()
        count = sum(1 for p in os.scandir(args.dataset) if not p.name.startswith(".") and p.is_dir()) if args.dataset.is_dir() else 0
        if count and not first.exists():
            try:
                subprocess.run(command("check_repeat_shared_shard.py","--release",root,"--dataset",args.dataset,
                                       "--report",first), env=env, check=True)
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                raise
        print(json.dumps(dict(at=stamp(), committed=count, launcher_returncode=rc)), flush=True)
        if rc is not None:
            break
        time.sleep(45 if first.exists() else 1)
    run = json.loads((args.dataset/"run_summary.json").read_bytes())
    if not first.is_file() or run["passed"] + len(run["failed"]) != 13000:
        raise RuntimeError("Batch interrupted before all planned slots were attempted")
    output = args.reports/"audit"
    audit_cmd = command("audit_production_dataset.py","--source-root",root,"--protocol",root/SHARED_APPROVED,
                        "--manifest",root/ASSETS,"--dataset",args.dataset,"--output",output,
                        "--code-commit",root.name,"--workers",16)
    audit_rc = subprocess.run(audit_cmd,env=env).returncode
    audit = json.loads((output/"production_audit_summary.json").read_bytes())
    result = dict(batch_status="ENDED", ended_utc=stamp(), physical_run=run,
                  returncode=rc, audit_returncode=audit_rc, completeness="PASS" if audit["completeness_status"]=="PASS" else "INCOMPLETE",
                  dataset=str(args.dataset), release=root.name, free_bytes_at_launch=free,
                  config_sha256=preflight["inputs"]["protocol_sha256"], actual_installations=audit["valid_installations"],
                  conditions=audit["actual_conditions"], observations=audit["actual_observations"],
                  missing=audit["missing_count"], audit_errors=audit["failure_count"],
                  identity_errors=audit["run_identity_errors"], ratios=audit["source_statistics"]["equal_model_ratios"],
                  highest_R=audit["source_statistics"]["R_max"], highest_model=audit["source_statistics"]["R_max_model"])
    write_exclusive(args.reports/"batch_completion_summary.json",json_bytes(result))
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
