#!/usr/bin/env python3
"""V12 多卡多路弹性 GPU 任务调度器（自动检测 nvidia-smi 空闲显存，空闲即抢占并支持每卡多路并发）。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


def query_gpu_free_mb() -> list[tuple[int, int, int]]:
    """返回 [(gpu_idx, free_mb, total_mb), ...]。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        )
    except Exception:
        return []
    res = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            res.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return res


def run_job_queue(
    jobs: list[dict[str, Any]],
    *,
    vram_per_job_mb: int = 8500,
    safety_margin_mb: int = 2500,
    max_per_gpu: int = 3,
    poll_interval_s: float = 20.0,
    log_dir: Path,
    allowed_gpus: list[int] | None = None,
) -> dict[str, Any]:
    """按队列顺序自动调度 GPU 作业：无空闲显存时静候，一旦释放立即抢占并发运行。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = list(jobs)
    running: list[dict[str, Any]] = []
    done: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    # 记录刚启动作业尚未完全占满显存的预留槽位（避免 5 秒内同一张卡被超发）
    launched_recent: dict[int, list[float]] = {}
    t0 = time.perf_counter()

    while pending or running:
        # 1. 收割已完成进程
        still_running = []
        for item in running:
            ret = item["proc"].poll()
            if ret is None:
                still_running.append(item)
            else:
                item["fh"].close()
                elapsed = time.perf_counter() - item["t_start"]
                rec = {
                    "name": item["name"],
                    "gpu": item["gpu"],
                    "returncode": int(ret),
                    "elapsed_s": round(elapsed, 2),
                    "log": str(item["log_path"]),
                }
                if ret == 0:
                    done.append(rec)
                    print(f"[SCHED DONE] {item['name']} (gpu={item['gpu']}, {elapsed/60.0:.2f}m) | done={len(done)}/{len(jobs)} fail={len(failed)}", flush=True)
                else:
                    failed.append(rec)
                    print(f"[SCHED FAIL rc={ret}] {item['name']} (gpu={item['gpu']}, {elapsed/60.0:.2f}m) log={item['log_path']}", flush=True)
        running = still_running

        # 2. 按实时空闲显存抢占并派发待跑作业
        if pending:
            now = time.perf_counter()
            gpus = query_gpu_free_mb()
            # 统计每张卡当前由本调度器运行的进程数
            active_on_gpu: dict[int, int] = {}
            for item in running:
                active_on_gpu[item["gpu"]] = active_on_gpu.get(item["gpu"], 0) + 1

            # 按空闲显存从多到少排序，优先抢最空闲的卡
            gpus.sort(key=lambda x: x[1], reverse=True)
            for gpu_id, free_mb, _ in gpus:
                if allowed_gpus is not None and gpu_id not in allowed_gpus:
                    continue
                if not pending:
                    break
                cur_n = active_on_gpu.get(gpu_id, 0)
                if cur_n >= max_per_gpu:
                    continue
                # 对过去 90 秒内刚启动但显存尚未爬满的本调度器作业预扣 vram_per_job_mb
                rec_times = [ts for ts in launched_recent.get(gpu_id, []) if (now - ts) < 90.0]
                launched_recent[gpu_id] = rec_times
                eff_free = free_mb - len(rec_times) * vram_per_job_mb
                if eff_free >= (vram_per_job_mb + safety_margin_mb):
                    job = pending.pop(0)
                    cmd = [str(c).replace("{GPU}", f"cuda:{gpu_id}") for c in job["cmd"]]
                    log_path = log_dir / f"{job['name']}.log"
                    fh = log_path.open("w", encoding="utf-8", newline="\n")
                    env = os.environ.copy()
                    env["TMPDIR"] = "/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/process_files/tmp"
                    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
                    running.append({
                        "name": job["name"],
                        "gpu": gpu_id,
                        "proc": proc,
                        "fh": fh,
                        "log_path": log_path,
                        "t_start": time.perf_counter(),
                    })
                    launched_recent.setdefault(gpu_id, []).append(time.perf_counter())
                    active_on_gpu[gpu_id] = cur_n + 1
                    print(
                        f"[SCHED START] {job['name']} -> cuda:{gpu_id} (free={free_mb} MiB, running={len(running)}, pending={len(pending)})",
                        flush=True,
                    )

        if pending or running:
            time.sleep(poll_interval_s)

    return {
        "total_jobs": len(jobs),
        "done": done,
        "failed": failed,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V12 弹性 GPU 作业队列调度器")
    parser.add_argument("--queue-json", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--vram-per-job-mb", type=int, default=3200)
    parser.add_argument("--safety-margin-mb", type=int, default=1200)
    parser.add_argument("--max-per-gpu", type=int, default=4)
    parser.add_argument("--poll-interval-s", type=float, default=20.0)
    parser.add_argument("--gpus", type=int, nargs="+", default=None)
    args = parser.parse_args()

    jobs = json.loads(args.queue_json.read_text(encoding="utf-8"))
    summary = run_job_queue(
        jobs,
        vram_per_job_mb=args.vram_per_job_mb,
        safety_margin_mb=args.safety_margin_mb,
        max_per_gpu=args.max_per_gpu,
        poll_interval_s=args.poll_interval_s,
        log_dir=args.log_dir,
        allowed_gpus=args.gpus,
    )
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SCHED ALL FINISHED] done={len(summary['done'])}/{summary['total_jobs']} fail={len(summary['failed'])}", flush=True)
    if summary["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
