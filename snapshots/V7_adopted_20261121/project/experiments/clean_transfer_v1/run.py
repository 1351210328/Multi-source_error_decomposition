"""Replicate excluded-geometry, family and compliance-tail protocols on the expanded strict cohort."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PROTO=HERE/"protocol"
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed


def job(program,args,path):
    with path.open("x") as log:
        subprocess.run([sys.executable, "-u", str(PROTO/program), *map(str,args)],cwd=ROOT,
                       stdout=log,stderr=subprocess.STDOUT,check=True)


def run(protocol):
    name=f"clean_transfer_{protocol}_v009_s53"
    manifest=HERE/(protocol+"_cohort.json")
    job("cohort.py",["--strict","--require-base","--protocol",protocol,"--ids-from",
        "experiments/scale_plan_v1/strict_growth_1200/physical_cohort.json","--output",manifest],HERE/(protocol+"_cohort.log"))
    job("train_protocol.py",["--source",HERE/"v009","--cohort",manifest,"--run",name,"--steps","2600",
         "--seed","53","--lr",".00065","--threads","1","--queries","24","--validate-every","650",
         "--val-scenes","12","--support-pair-probability",".35","--fixed-direct"],ROOT/"logs"/(name+".log"))
    runpath=ROOT/"runs"/name
    verify_completed(runpath)
    out=ROOT/"experiments"/"results"/(name+"_new_outer_test")
    freeze=HERE/(protocol+"_freeze.json")
    common=["--cohort",manifest,"--checkpoint",runpath/"best.pt","--output",out,"--frames","scene","actual_base",
            "--profiles","full","position_only","mixed","--budgets","8","64","--seeds","17","29","41","53","67","--queries","16","--max-scenes","40"]
    job("freeze_virtual.py",[*common,"--receipt",freeze,"--exclude-test-parents-cohort","manifests/strict_stage2_pool.json","--reason",
        "Fixed matched v009 from scratch for all outer protocols; exclude every historical pilot parent from test scoring."],HERE/(protocol+"_freeze.log"))
    job("virtual_eval.py",[*common,"--split","test","--freeze",freeze],ROOT/"logs"/(name+"_test.log"))
    return str(out)


if __name__=="__main__":
    if Path(sys.executable).parent.parent.name!="genshin":raise EnvironmentError("Use genshin")
    outcomes={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(run,protocol):protocol for protocol in ("model","family","parameter")}
        for future in as_completed(jobs):
            try:outcomes[jobs[future]]=future.result()
            except Exception as exc:outcomes[jobs[future]]={"failed":repr(exc)}
            (HERE/"outcomes.json").write_text(json.dumps(outcomes,indent=2)+"\n")
    if any(isinstance(v,dict) for v in outcomes.values()):raise RuntimeError("Unfinished transfer fold")

