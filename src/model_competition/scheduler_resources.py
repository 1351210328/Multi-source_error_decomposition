"""Linux resource admission for whole-model GPU leases (no CUDA initialization)."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import time


def smi(query, fields):
    out = subprocess.check_output(["nvidia-smi", f"--query-{query}={fields}",
                                   "--format=csv,noheader,nounits"], text=True, timeout=10)
    return [[v.strip() for v in row] for row in csv.reader(out.splitlines()) if row]


def gpu_inventory():
    devices = {}
    for index, uid, name, free, util in smi("gpu","index,uuid,name,memory.free,utilization.gpu"):
        devices[uid] = dict(index=int(index),uuid=uid,name=name,free_mib=int(free),
                            util_pct=int(util),processes=[])
    for uid,pid,name,mem in smi("compute-apps","gpu_uuid,pid,process_name,used_memory"):
        devices[uid]["processes"].append(dict(pid=int(pid),name=name,memory_mib=mem))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return [d for d in devices.values() if visible is None or
            {str(d["index"]),d["uuid"]}.intersection(visible.split(","))]


def cpu_ticks(affinity):
    totals = {}
    for line in Path("/proc/stat").read_text().splitlines():
        label, *fields = line.split()
        if label.startswith("cpu") and label[3:].isdigit() and int(label[3:]) in affinity:
            numbers = list(map(int, fields[:8]))
            totals[label] = sum(numbers),numbers[3]
    return totals


def snapshot(disk):
    affinity = os.sched_getaffinity(0)
    first = cpu_ticks(affinity)
    time.sleep(.3)
    second = cpu_ticks(affinity)
    free = sum((v[1]-first[k][1])/max(1,v[0]-first[k][0]) for k,v in second.items())
    ram = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
               if s.startswith("MemAvailable:")) / 2**20
    return dict(time=time.time(),gpus=gpu_inventory(),cpu_total=len(affinity),cpu_idle=free,
                load=os.getloadavg(),ram_gib=ram,disk_gib=shutil.disk_usage(disk).free/2**30)


def allocate(tasks, live, hw, rules):
    """Reserve a UUID through CPU scoring, even if it disappears from compute-apps."""
    reserved = {v["gpu"] for v in tasks.values() if v["state"]=="RUNNING"}
    allow_residents = rules.get("allow_resident_processes_at_zero", False)
    cards = sorted((g for g in hw["gpus"] if (not g["processes"] or (allow_residents and g["util_pct"] == 0))
                    and g["uuid"] not in reserved
                    and g["util_pct"] <= rules["max_gpu_util_pct"]),
                   key=lambda g:(g["util_pct"],-g["free_mib"],g["index"]))
    jobs = len(reserved)
    slots = min(int(hw["cpu_idle"] // rules["cpu_per_job"]),
                hw["cpu_total"] // rules["cpu_per_job"] - jobs,
                int(hw["ram_gib"] // rules["ram_gib_per_job"]) - jobs,
                int((hw["disk_gib"]-rules["disk_reserve_gib"]) // rules["disk_per_job_gib"]) - jobs)
    launches = []
    for m in live:
        allowed = rules.get("gpu_allowlist", {}).get(m)
        match = next((g for g in cards if (allowed is None or g["uuid"] in allowed)
                      and g["free_mib"]>=rules["gpu_mib"][m]),None)
        if len(launches)<slots and match is not None:
            launches.append((m,match["uuid"]))
            cards.remove(match)
    if rules.get("paired_start") and set(live) == {"B","E"} and len(launches) != 2:
        return []
    return launches
