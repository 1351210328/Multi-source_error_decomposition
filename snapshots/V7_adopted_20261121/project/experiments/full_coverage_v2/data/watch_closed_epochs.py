"""Read-only watcher for named completed epochs. Author actual coverage receipts; never run a model."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

if __package__:
    from .audit_passes import atomic
    from .coverage import audit
    from .full_coverage import PROJECT, require
else:
    from audit_passes import atomic
    from coverage import audit
    from full_coverage import PROJECT, require

STAGE=Path(__file__).resolve().parents[1]
OUTPUT=STAGE/"data/runtime_audit"


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ready(ledger,workers):
    names=set(p.name for p in ledger.glob("worker_*.sqlite3"))
    if names!={f"worker_rank_{rank}.sqlite3" for rank in range(workers)}:
        return False
    for name in names:
        with sqlite3.connect((ledger/name).resolve().as_uri()+"?mode=ro",uri=True,timeout=2) as db:
            if db.execute("SELECT status FROM receipt").fetchone()!=("closed",):
                return False
    return True


def watch(args):
    targets={}
    for name in args.runs:
        require(Path(name).name==name,"Expected a run name")
        run=STAGE/"runs"/name
        cfg=read(run/"config.json")
        require(cfg["arguments"]["pilot_scenes"]==0,"Only entire training populations are accepted")
        for epoch in range(1,cfg["arguments"]["epochs"]+1):
            targets[(name,epoch)]=(run,cfg["arguments"]["workers"])
    done={}
    reports={}
    while len(done)<len(targets):
        for (name,epoch),(run,workers) in targets.items():
            key=f"{name}/epoch_{epoch}"
            if (name,epoch) in done:
                continue
            proof=run/f"epoch_{epoch}.json"
            weights=run/f"epoch_{epoch}.pt"
            ledger=run/f"coverage/epoch_{epoch}"
            if not proof.is_file() or not weights.is_file() or not ready(ledger,workers):
                continue
            digest=fingerprint(weights)
            require(digest==read(proof)["weights_sha256"],"Checkpoint differs from completed-epoch marker")
            result=audit(ledger,"train","either",workers=args.workers)
            result.update(run=name,epoch=epoch,checkpoint_sha256=digest,checkpoint_relative=str(weights.relative_to(PROJECT)),
                          checkpoint_marker_sha256=fingerprint(proof),training_config_sha256=fingerprint(run/"config.json"),
                          ledger_relative=str(ledger.relative_to(PROJECT)))
            path=OUTPUT/name/f"epoch_{epoch}.json"
            reports[key]={"passed":result["passed"],"report":str(path.relative_to(PROJECT)),
                          "sha256":atomic(path,result),"expected":result["expected_physical_rows"],
                          "observed":result["distinct_physical_query_rows"]}
            done[(name,epoch)]=result["passed"]
            print(json.dumps({"time":datetime.now(timezone.utc).isoformat(),"key":key,**reports[key]}),flush=True)
        state={"eligible_epochs":len(targets),"audited_epochs":len(done),"passed_epochs":sum(done.values()),
               "complete":len(done)==len(targets),"reports":reports}
        atomic(OUTPUT/"watch_status.json",state)
        if len(done)<len(targets):
            time.sleep(args.interval)
    return 0 if all(done.values()) else 2


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",nargs="+")
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--interval",type=int,default=30)
    args=p.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/"operator.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raise SystemExit(watch(args))
