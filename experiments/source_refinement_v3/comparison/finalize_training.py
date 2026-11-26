"""Finish dataset-matched controls and authenticate their actual physical row coverage."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from common import digest,read,write
from methods import STAGE,ROOT

def wait_for(path,process):
    while not path.is_file():
        pid=int(process.read_text())
        if not Path(f"/proc/{pid}").is_dir():raise RuntimeError("Training stopped before final receipt: "+str(path))
        time.sleep(8)

def run(name,cmd):
    with (STAGE/"logs"/(name+".log")).open("a") as f:
        subprocess.run(cmd,cwd=ROOT,stderr=subprocess.STDOUT,stdout=f,check=True,env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))

def coverage(name):
    base=STAGE/"comparison/fullset"/("attention_parts_v2" if name=="attention_parts" else name)
    pid=STAGE/"logs"/("fullset_attention_v2.pid" if name=="attention_parts" else f"fullset_{name}.pid")
    wait_for(base/"finished.json",pid)
    audits={}
    for i in (1,2):
        p=base/f"coverage_audit_epoch_{i}.json"
        if not p.is_file():
            run(f"audit_{name}_e{i}",[sys.executable,str(ROOT/"experiments/full_coverage_v2/data/coverage.py"),str(base/f"coverage/epoch_{i}"),"--split","train","--frames","either","--workers","3","--output",str(p)])
        q=read(p)
        if not q["passed"] or q["distinct_physical_query_rows"]!=6024995 or q["expected_installations"]!=3013:raise ValueError("Training coverage failed")
        audits[str(i)]=digest(p)
    return audits

def main():
    s=STAGE/"comparison";out=s/"controls_done.json"
    with (s/"finalize_training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=6) as pool:
            audits={key:pool.submit(coverage,key) for key in ("set_total","set_parts","attention_parts")}
            wait_for(s/"fullset/set_parts/finished.json",STAGE/"logs/fullset_set_parts.pid")
            children={name:pool.submit(run,f"factorial_{name}",[sys.executable,str(s/"train_controls.py"),"--name",name]) for name in ("set_point","set_delta")}
            for v in children.values():v.result()
            for name in ("original_point","original_delta"):
                wait_for(s/"runs"/name/"finished.json",STAGE/"logs"/f"factorial_{name}.pid")
            finished={key:f.result() for key,f in audits.items()}
        four={key:read(s/"runs"/key/"finished.json") for key in ("original_point","original_delta","set_point","set_delta")}
        if len({r["merged_task_keys_sha256"] for r in four.values()})!=1:raise RuntimeError("Different paired training populations")
        write(out,dict(full_coverage=finished,matched_pair_controls=four,script=digest(Path(__file__))))
        print("All exhaustive controls and matched pair updates verified",flush=True)
if __name__=="__main__":main()

