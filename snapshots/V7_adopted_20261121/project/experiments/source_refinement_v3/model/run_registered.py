"""Start all registered comparative refinements only after the native physical panels close."""
import concurrent.futures
import json
import subprocess
import time
import sys
import os
from pathlib import Path
from tools_model import HERE,ROOT,STAGE,digest,atomic

def run(name,args):
    out=HERE/"runs"/name
    if (out/"done.json").exists():return
    with (HERE/"logs"/(name+".log")).open("a") as log:
        subprocess.run([sys.executable,str(HERE/"fit.py"),"--name",name,"--cache",str(HERE/"formal_cache"),*args],
            cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)

def ready():
    folder=HERE/"formal_cache"
    for role,seeds in (("train",(103,211)),("development",(397,))):
        receipt=STAGE/"pairs/audit"/f"closed_{role}.json"
        if not receipt.is_file():return False
        ids=set(json.loads(receipt.read_bytes())["accepted_ids"])
        for seed in seeds:
            found={f.stem.rsplit("_phys_",1)[1] for f in folder.glob(f"{role}_{seed}_*.pt")}
            if found!={s.removeprefix("phys_") for s in ids}:return False
    return True

def main():
    methods={"c_point":["--delta","0"],"c_delta4":["--delta","4"],"c_delta4_no_contrast":["--delta","4","--no-contrast"],
             "c_delta4_payload_only":["--delta","4","--payload-only"]}
    spec={"methods":methods,"candidate_epochs":[1,2],"order_sha":"sha256(49031/epoch_zero/episode_id)",
          "inputs":"native physically accepted siblings only; all eligible train and development parents",
          "dev_seed":397,"train_seeds":[103,211],"programs":{p.name:digest(p) for p in [HERE/"fit.py",HERE/"tools_model.py",HERE/"paired_objective.py",HERE/"runtime/allocation.py",HERE/"runtime/model.py"]}}
    f=HERE/"initial_candidates.json"
    if f.exists() and json.loads(f.read_bytes())!=spec:raise ValueError("Initial alternatives changed")
    atomic(f,spec)
    while not ready():time.sleep(12)
    print("Native training and dev receipts closed; features and labels complete.",flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futures=[ex.submit(run,n,args) for n,args in methods.items()]
        for x in futures:x.result()
    atomic(HERE/"runs/initial_training_done.json",{"candidates":list(methods),"spec_sha256":digest(f)})
if __name__=="__main__":main()
