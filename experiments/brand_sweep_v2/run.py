"""Independent leave-one-brand-out runs at fixed scale; each model sees seven brands."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import json
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
TRAIN=HERE/"protocol"
SOURCE=HERE/"network"
PARENT=ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json"
BRANDS={"comau":"Comau","denso":"DENSO","fanuc":"FANUC","kawasaki":"Kawasaki","kuka":"KUKA",
        "techman":"Techman","ur":"Universal Robots","yaskawa":"Yaskawa"}
PY=sys.executable


def command(args, logfile):
    with logfile.open("x") as out:
        proc=subprocess.run([PY,"-u",*map(str,args)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
    if proc.returncode:raise RuntimeError(f"See {logfile} (exit {proc.returncode})")


def fold(pair):
    key,name=pair
    tag="strict_lobo2_"+key+"_v009_s53"
    manifest=HERE/(key+"_cohort.json")
    if not manifest.exists():
        command([TRAIN/"cohort.py","--strict","--require-base","--protocol","brand","--brand",name,
                 "--ids-from",PARENT,"--output",manifest],HERE/(key+"_manifest.log"))
    data=json.loads(manifest.read_bytes())["entries"]
    train_brands={r["brand"] for r in data.values() if r["split"]=="train"}
    test_brands={r["brand"] for r in data.values() if r["split"]=="test"}
    if test_brands!={name} or name in train_brands or len(train_brands)!=7:raise ValueError(f"Held-out brand leakage {name}")
    run=ROOT/"runs"/tag
    if not (run/"finished.json").exists():
        command([TRAIN/"train_protocol.py","--source",SOURCE,"--cohort",manifest,"--run",tag,
                 "--steps","2600","--validate-every","650","--val-scenes","12","--lr",".00065","--queries","24",
                 "--seed","53","--scene-block","3","--threads","1","--support-pair-probability",".35","--fixed-direct"],ROOT/"logs"/(tag+".log"))
    out=ROOT/"experiments"/"results"/(tag+"_outer_test")
    common=["--cohort",manifest,"--checkpoint",run/"best.pt","--output",out,"--frames","scene","actual_base",
            "--profiles","full","position_only","mixed","--budgets","8","64","--seeds","17","29","41","53","67",
            "--queries","16","--max-scenes","40"]
    cert=HERE/(key+"_freeze.json")
    if not cert.exists():
        command([TRAIN/"freeze_virtual.py",*common,"--receipt",cert,"--reason",
                 "Fixed v009 held-out-brand experiment; same simulation-only checkpoint rule, initialization and schedule for all 8 folds."],HERE/(key+"_freeze.log"))
    if not (out/"finished.json").exists():
        command([TRAIN/"virtual_eval.py",*common,"--freeze",cert,"--split","test"],ROOT/"logs"/(tag+"_outer_test.log"))
    return name


if __name__=="__main__":
    lock=(HERE/"operator.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not PARENT.exists():time.sleep(20)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={name:pool.submit(fold,(key,name)) for key,name in BRANDS.items()}
        outcomes={}
        for name,f in futures.items():
            try:outcomes[name]=f.result()
            except Exception as exc:outcomes[name]={"failed":str(exc)}
            (HERE/"outcomes.json").write_text(json.dumps(outcomes,indent=2)+"\n")
    if any(isinstance(v,dict) for v in outcomes.values()):raise SystemExit(1)
