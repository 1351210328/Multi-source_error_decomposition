"""Evaluate the combined v012 architecture across untrained brands, kinematic groups, families and compliance tails."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed
VISIBLE=ROOT/"experiments"/"scale_plan_v1"/"strict_growth_2500"/"physical_cohort.json"
EXCLUDE=ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json"
PROTO=HERE/"protocol"
BRANDS={"comau":"Comau","denso":"DENSO","fanuc":"FANUC","kawasaki":"Kawasaki","kuka":"KUKA",
        "techman":"Techman","ur":"Universal Robots","yaskawa":"Yaskawa"}


def call(script,args,log):
    with log.open("x") as f:subprocess.run([sys.executable,"-u",str(PROTO/script),*map(str,args)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT,check=True)


def run(key):
    scope="brand" if key in BRANDS else key
    cohort=HERE/(key+"_cohort.json")
    option=["--brand",BRANDS[key]] if key in BRANDS else []
    call("cohort.py",["--strict","--require-base","--ids-from",VISIBLE,"--protocol",scope,*option,"--output",cohort],HERE/(key+"_cohort.log"))
    name="strict_transfer2500_"+key+"_v012_s53";out=ROOT/"runs"/name
    job=["--source",HERE/"network","--cohort",cohort,"--run",name,"--steps","5200","--queries","32","--threads","1","--seed","53",
         "--lr",".00045","--validate-every","1040","--val-scenes","16","--fixed-direct","--scene-block","3","--support-pair-probability",".35"]
    call("train_protocol.py",job,ROOT/"logs"/(name+".log"))
    verify_completed(out)
    dest=ROOT/"experiments"/"results"/(name+"_fresh_test")
    common=["--cohort",cohort,"--checkpoint",out/"best.pt","--output",dest,"--frames","scene","actual_base","--profiles",
            "full","position_only","mixed","--budgets","8","64","--seeds","17","29","41","53","67","--queries","16","--max-scenes","40"]
    receipt=HERE/(key+"_freeze.json")
    call("freeze_virtual.py",[*common,"--exclude-test-parents-cohort",EXCLUDE,"--receipt",receipt,"--reason",
        "Combined v012 fixed by source-level development studies. Independent from-scratch weights for each outer group; fresh test parents postdate the 1213-installation development inventory."],HERE/(key+"_freeze.log"))
    call("virtual_eval.py",[*common,"--freeze",receipt,"--split","test"],ROOT/"logs"/(name+"_evaluation.log"))
    return str(dest)


if __name__=="__main__":
    if Path(sys.executable).parent.parent.name!="genshin":raise EnvironmentError("Use genshin")
    results={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(run,key):key for key in ["model","family","parameter",*BRANDS]}
        for future in as_completed(jobs):
            key=jobs[future]
            try:results[key]=future.result()
            except Exception as exc:results[key]={"failure":repr(exc)}
            (HERE/"outcomes.json").write_text(json.dumps(results,indent=2)+"\n")

