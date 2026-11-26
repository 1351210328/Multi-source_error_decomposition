"""Launch predeclared strict-data growth experiments as the independently accepted inventory grows."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
STRICT=ROOT/"production"/"strict_v1"
PY=Path(sys.executable).resolve()
STAGES=(
    {"key":"strict_growth_1200", "minimum":1200, "models":40, "steps":4200, "queries":32, "seeds":[17,29,41,53,67]},
    {"key":"strict_growth_2500", "minimum":2500, "models":40, "steps":10000, "queries":48, "seeds":[17,41]},
    {"key":"strict_standard", "minimum":4300, "models":43, "steps":22000, "queries":64, "seeds":[17,29,41,53,67]}
)


def emit(event, **fields):
    row=dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**fields)
    with (HERE/"journal.jsonl").open("a",buffering=1) as f:f.write(json.dumps(row)+"\n")


def snapshot(stage):
    directory=HERE/stage["key"]
    directory.mkdir(exist_ok=True)
    manifest=directory/"physical_cohort.json"
    if manifest.is_file():return manifest
    idx=[json.loads(l) for l in (STRICT/"dataset_index.jsonl").read_text().splitlines()]
    ok=[r for r in idx if r["final_eligible"] and r["verified_collision"] and (STRICT/"base_views_v2"/(r["physical_id"]+".json")).exists()]
    if stage["key"]=="strict_standard":
        plan=[json.loads(l) for l in (STRICT/"plans"/"qualified_standard4300.jsonl").read_text().splitlines()]
        required={r.get("parent_fixed_scene_id",r["physical_instance_id"]) for r in plan}
        if len(required)!=4300:raise ValueError("Standard plan no longer contains 4,300 independent parents")
        ok=[r for r in ok if r["parent_fixed_scene_id"] in required]
    if len(ok)<stage["minimum"] or len({r["robot"] for r in ok})<stage["models"]:return None
    # Passing a frozen ID list prevents the indexer from adding other installations during manifest creation.
    eligible=directory/"accepted_ids.txt"
    eligible.write_text("\n".join(sorted(r["physical_id"] for r in ok))+"\n")
    tmp=directory/"cohort.building.json"
    if tmp.exists():
        raise RuntimeError(f"Partially built manifest needs review: {tmp}")
    subprocess.run([str(PY),str(HERE/"training"/"cohort.py"),"--strict","--protocol","scene","--require-base",
                    "--eligible-ids",str(eligible),"--output",str(tmp)],check=True,cwd=ROOT)
    data=json.loads(tmp.read_bytes())
    if set(data["entries"])!={r["physical_id"] for r in ok}:raise RuntimeError("Accepted physical IDs changed during freezing")
    os.replace(tmp,manifest)
    emit("cohort_frozen",stage=stage["key"],scenes=len(ok),models=len({r["robot"] for r in ok}),rows=sum(r["rows"] for r in ok))
    return manifest


def live_owned(pid,run):
    try:argv=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (OSError,ValueError):return False
    return run.encode() in argv and any(a.endswith(b"train_protocol.py") for a in argv)


def advance(max_jobs):
    if PY.parent.parent.name!="genshin":raise EnvironmentError("Run with the project genshin interpreter")
    lock=(HERE/"coordinator.lock").open("a")
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    own={}
    while True:
        for name,p in list(own.items()):
            rc=p.poll()
            if rc is not None:
                emit("process_finished",run=name,returncode=rc);del own[name]
        # Rolling next stage has priority once its data become available.
        choices=[]
        for stage in STAGES:
            manifest=snapshot(stage)
            if manifest is None:continue
            for seed in stage["seeds"]:
                run=f'{stage["key"]}_v009_s{seed}'
                pidfile=ROOT/"logs"/(run+".pid");runpath=ROOT/"runs"/run
                if (runpath/"finished.json").is_file():continue
                if pidfile.exists() and live_owned(int(pidfile.read_text()),run):continue
                if runpath.exists() or pidfile.exists():
                    reported=HERE/(run+".failed.json")
                    if not reported.exists():
                        reported.write_text(json.dumps({"run":run,"status":"needs diagnosis","stdout":str(ROOT/"logs"/(run+".log"))}))
                        emit("requires_review",run=run)
                    continue
                choices.append((stage,seed,run,manifest))
        live=0
        for p in (ROOT/"logs").glob("strict_*_v009_s*.pid"):
            if live_owned(int(p.read_text()),p.stem):live+=1
        for stage,seed,name,manifest in choices[:max(0,max_jobs-live)]:
            log=ROOT/"logs"/(name+".log")
            cmd=[str(PY),"-u",str(HERE/"training"/"train_protocol.py"),"--source",str(HERE/"network"),
                "--cohort",str(manifest),"--run",name,"--seed",str(seed),"--steps",str(stage["steps"]),"--queries",str(stage["queries"]),
                "--validate-every",str(stage["steps"]//5),"--val-scenes","20","--lr",".00045","--scene-block","3","--fixed-direct",
                "--threads","2","--support-pair-probability",".35"]
            with log.open("x") as f:
                child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            (ROOT/"logs"/(name+".pid")).write_text(str(child.pid)+"\n");own[name]=child
            emit("process_started",pid=child.pid,run=name,command=cmd)
        if all((ROOT/"runs"/f'{s["key"]}_v009_s{seed}'/"finished.json").is_file() for s in STAGES for seed in s["seeds"]):
            emit("scale_training_complete");return
        time.sleep(25)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--jobs",type=int,default=3)
    advance(p.parse_args().jobs)
