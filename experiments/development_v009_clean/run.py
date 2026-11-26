"""Record complete information, masking, workspace and mechanism comparisons on audited development only."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed

RUN=ROOT/"runs"/"strict_growth_1200_v009_s17"
MANIFEST=ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json"
COMMON=["--cohort",MANIFEST,"--checkpoint",RUN/"best.pt"]
PROTO=ROOT/"experiments"/"v001"


def execute(entry,args,log):
    with (HERE/log).open("x") as f:
        subprocess.run([sys.executable,"-u",str(entry),*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)


def score(name,args):
    if name=="ambiguity":
        execute(PROTO/"identifiability.py",[*COMMON,"--output",HERE/"ambiguity.json","--max-scenes","16"],name+".log")
    else:
        execute(PROTO/"virtual_eval.py",[*COMMON,"--output",HERE/name,"--split","development","--frames","scene","actual_base",
                "--seeds","17","29","41","53","67","--queries","16",*args],name+".log")
    if name=="main":
        execute(ROOT/"reports"/"figures.py",["--virtual",HERE/name,"--real",ROOT/"evaluation"/"v003"/"runs"/(RUN.name+"_dev"),
          "--output",ROOT/"reports"/"verified_growth1200_v009_development","--stage","development"],"figure.log")


if __name__=="__main__":
    proof=verify_completed(RUN)
    (HERE/"training_audit.json").write_text(json.dumps(proof,indent=2)+"\n")
    jobs={"main":["--max-scenes","24","--profiles","full","position_only","mixed","scene_hidden","load_hidden","orientation_hidden","--budgets","8","16","32","64"],
        "zero_support":["--max-scenes","16","--profiles","full","position_only","--budgets","0"],
        "region":["--max-scenes","16","--profiles","full","position_only","--budgets","16","64","--region"],
        "periodic":["--max-scenes","16","--profiles","full","position_only","--budgets","16","64","--periodic-std",".4"],
        "analytic_remainder":["--max-scenes","16","--profiles","full","position_only","--budgets","16","64","--remainder-std",".75"],"ambiguity":[]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        work={name:pool.submit(score,name,args) for name,args in jobs.items()};result={}
        for name,future in work.items():
            try:future.result();result[name]="complete"
            except Exception as exc:result[name]=repr(exc)
            (HERE/"outcomes.json").write_text(json.dumps(result,indent=2)+"\n")

