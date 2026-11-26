"""Durable development-only scoring queue for registered full-data experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import subprocess
import time
from pathlib import Path
from common import ROOT, STAGE, MILESTONE, digest, read, write

QUEUE = STAGE / "development_queue"
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register", nargs="+")
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    QUEUE.mkdir(exist_ok=True)
    if args.register:
        with (QUEUE/"registry.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            names = read(QUEUE/"registry.json") if (QUEUE/"registry.json").exists() else []
            for name in args.register:
                if Path(name).name != name: raise ValueError("Invalid name")
                if name not in names: names.append(name)
            write(QUEUE/"registry.json",names)
    if not args.watch: return
    with (QUEUE/"operator.lock").open("a") as lock, ThreadPoolExecutor(max_workers=3) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active={}; completed=set(); failed={}; retry={}
        while True:
            jobs={}
            for name in read(QUEUE/"registry.json"):
                if name=="milestone_839":
                    jobs[name]=(MILESTONE/"deployment/best.pt",MILESTONE/"deployment/code")
                elif name=="standard_prior_s17":
                    jobs[name]=(ROOT/"runs/strict_standard_v012_s17/best.pt",MILESTONE/"deployment/code")
                else:
                    run=STAGE/"runs"/name
                    for epoch in (1,2):
                        tag=f"{name}_e{epoch}"
                        receipt=run/f"epoch_{epoch}.json"; weight=run/f"epoch_{epoch}.pt"
                        if tag in completed or tag in active or not receipt.exists(): continue
                        proof=read(receipt)
                        if proof["groups_in_epoch"]!=proof["total_groups_in_epoch"] or proof["weights_sha256"]!=digest(weight):
                            raise ValueError("Incomplete epoch or wrong weight")
                        jobs[tag]=(weight,run/"code")
            for tag,job in jobs.items():
                if tag in completed or tag in active or time.time()<retry.get(tag,0): continue
                out=STAGE/"virtual"/tag/"development_balanced"/"finished.json"
                if out.exists():
                    r=read(out)
                    if (r["rows"],r["installations"],r["models"])!=(865685,433,43):raise ValueError("Incomplete development cohort")
                    completed.add(tag)
                elif len(active)<3: active[tag]=pool.submit(run_score,tag,*job)
            for tag,job in list(active.items()):
                if job.done():
                    code=job.result()
                    if code:
                        failed[tag]=code;retry[tag]=time.time()+75
                    else:
                        failed.pop(tag,None)
                    del active[tag]
            write(QUEUE/"status.json",{"completed":sorted(completed),"active":sorted(active),"latest_failures":failed})
            time.sleep(12)

def run_score(tag,weight,code):
    log=QUEUE/(tag+".log")
    with log.open("a") as f:
        command=[ROOT/"scripts/network_python",STAGE/"score_coverage.py","--name",tag,"--checkpoint",weight,"--model-dir",code,
                 "--split","development","--preset","balanced","--workers","7"]
        return subprocess.run(list(map(str,command)),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
if __name__=="__main__":main()

