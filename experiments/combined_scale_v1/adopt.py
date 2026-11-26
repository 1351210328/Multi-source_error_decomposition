"""Adopt ongoing paired-scale jobs and run the five standard initializations concurrently."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import json
import time
from run import HERE, ROOT, STAGES, train


def active_trainers(expected):
    found=set()
    for node in Path("/proc").iterdir():
        if not node.name.isdecimal():continue
        try:
            argv=[s.decode() for s in (node/"cmdline").read_bytes().split(b"\0")]
            if not any(x.endswith("train_protocol.py") for x in argv) or "--run" not in argv:continue
            name=argv[argv.index("--run")+1]
            if name in expected and (node/"cwd").resolve()==ROOT:found.add(name)
        except (OSError,UnicodeError,ValueError,IndexError):continue
    return found


def main():
    lock=(HERE/"adopt.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks={f"{stage}_v012_s{seed}":(stage,steps,queries,seed) for stage,steps,queries,seeds in STAGES for seed in seeds}
    futures={};failed={}
    with ThreadPoolExecutor(max_workers=5) as pool:
        while True:
            for name,f in list(futures.items()):
                if not f.done():continue
                try:f.result()
                except Exception as exc:failed[name]=repr(exc)
                del futures[name]
            incomplete={name for name in tasks if not (ROOT/"runs"/name/"finished.json").exists()}
            if not incomplete:break
            live=active_trainers(incomplete)|set(futures)
            for name in sorted(incomplete-live-set(failed),key=lambda n:(-tasks[n][1],tasks[n][3])):
                if len(live)>=5:break
                stage,n,q,seed=tasks[name];cohort=ROOT/"experiments"/"scale_plan_v1"/stage/"physical_cohort.json"
                if not cohort.exists():continue
                if (ROOT/"runs"/name).exists() or (ROOT/"logs"/(name+".log")).exists():
                    failed[name]="An incomplete existing run has no matching live trainer; requires review"
                    continue
                futures[name]=pool.submit(train,stage,n,q,seed,cohort);live.add(name)
            if failed:(HERE/"adopt_issues.json").write_text(json.dumps(failed,indent=2)+"\n")
            time.sleep(20)
    (HERE/"adopt_complete.json").write_text(json.dumps({"finished":sorted(tasks),"failures":failed},indent=2)+"\n")


if __name__=="__main__":main()
