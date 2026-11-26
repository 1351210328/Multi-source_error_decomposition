"""Coordinate frozen-weight native comparisons and public-API replays, without adapting the candidate."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import os
import subprocess
import sys
import time
from common import digest,read,write
from methods import STAGE,ROOT

def job(name,script,args):
    with (STAGE/"logs"/(name+".log")).open("a") as output:
        subprocess.run([sys.executable,str(STAGE/"comparison"/script),*map(str,args)],cwd=ROOT,
            env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"),
            stdout=output,stderr=subprocess.STDOUT,check=True)
def native():
    registry=STAGE/"selection/comparison_registry.json";store=STAGE/"comparison/panels/independent_final"
    job("independent_methods","score_panel.py",["--split","blind","--tag","independent_final","--registry",registry,"--workers","18"])
    job("independent_macro","summarize_panel.py",["--path",store])
def reproduce(which,setting):
    job("standard_"+which+"_"+setting,"score_standard.py",["--decision",STAGE/"selection/locked.json","--split",which,"--preset",setting,"--workers","8"])
def main():
    s=STAGE/"selection";decision=s/"locked.json"
    with (STAGE/"comparison/internal_runner.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not decision.is_file():time.sleep(7)
        d=read(decision)
        with ThreadPoolExecutor(max_workers=7) as pool:
            benchmark=pool.submit(native)
            reals=pool.submit(job,"real_replay","replay_real.py",["--decision",decision])
            studies=[pool.submit(reproduce,which,preset) for which,preset in (("development","balanced"),("test","balanced"),("test","site_scene"),("test","site_actual_base"))]
            benchmark.result()
            independent=STAGE/"pairs/response_study_v2/blind/finished.json"
            while not independent.exists():time.sleep(10)
            job("crosscheck_internal","internal_receipt.py",[])
            reals.result()
            for task in studies:task.result()
        root=STAGE/"standard_replay"/d["candidate"]
        proofs={str(p.relative_to(STAGE)):digest(p) for p in sorted(root.glob("*/finished.json"))}
        if len(proofs)!=4:raise ValueError("Standard corpus replay incomplete")
        write(STAGE/"selection/replays_complete.json",dict(checkpoint_sha256=d["checkpoint_sha256"],all_standard=proofs,
             real_sha256=digest(STAGE/"real_replay/finished.json"),blind_and_combined_sha256=digest(s/"external_unlock.json")))
if __name__=="__main__":main()

