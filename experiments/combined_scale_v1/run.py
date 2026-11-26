"""Train the combined candidate at matched budgets on growing frozen strict cohorts."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed
STAGES=[("strict_growth_1200",4200,32,(29,41)),("strict_growth_2500",10000,48,(17,41)),("strict_standard",22000,64,(17,29,41,53,67))]


def train(stage,steps,queries,seed,cohort):
    name=f"{stage}_v012_s{seed}"
    args=[sys.executable,"-u",str(HERE/"protocol"/"train_protocol.py"),"--source",str(HERE/"network"),"--cohort",str(cohort),
         "--run",name,"--steps",str(steps),"--seed",str(seed),"--lr",".00045","--queries",str(queries),"--threads","2",
         "--validate-every",str(steps//5),"--val-scenes","20","--scene-block","3","--fixed-direct","--support-pair-probability",".35"]
    with (ROOT/"logs"/(name+".log")).open("x") as stream:
        subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    evidence=verify_completed(ROOT/"runs"/name)
    (HERE/(name+"_training_audit.json")).write_text(json.dumps(evidence,indent=2)+"\n")


def main():
    if Path(sys.executable).parent.parent.name!="genshin":raise RuntimeError("Use genshin")
    remaining={(stage,n,q,seed) for stage,n,q,seeds in STAGES for seed in seeds}
    running={};failures={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        while remaining or running:
            for task,f in list(running.items()):
                if f.done():
                    try:f.result()
                    except Exception as exc:failures[str(task)]=repr(exc)
                    del running[task]
            for row in sorted(remaining,key=lambda v:(-v[1],v[3])):
                if len(running)>=3:break
                stage,steps,queries,seed=row
                cohort=ROOT/"experiments"/"scale_plan_v1"/stage/"physical_cohort.json"
                if cohort.is_file():
                    running[row]=pool.submit(train,stage,steps,queries,seed,cohort);remaining.remove(row)
            if remaining or running:time.sleep(20)
    (HERE/"outcomes.json").write_text(json.dumps({"failures":failures},indent=2)+"\n")


if __name__=="__main__":main()
