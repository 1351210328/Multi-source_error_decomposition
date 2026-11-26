"""Execute registered experiments after physics, all trainings and all development audits have completed."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from select_model import ROOT,HERE,CANDIDATES,sources,digest

PY=sys.executable
E2=ROOT/"experiments"/"v001"/"e2_effects.py"
REAL=ROOT/"evaluation"/"v007"/"locked_suite.py"


def log(event,**fields):
    with (HERE/"operations.jsonl").open("a",buffering=1) as f:f.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),event=event,**fields))+"\n")


def execute(name,program,args):
    path=HERE/(name+".log")
    with path.open("a",buffering=1) as f:
        f.write("\nStarted "+datetime.now(timezone.utc).isoformat()+"\n")
        result=subprocess.run([PY,"-u",str(program),*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    log("process_exit",operation=name,returncode=result.returncode)
    if result.returncode:raise RuntimeError(f"{name} failed; see {path}")


def ready():
    physics=ROOT/"production"/"strict_v1"/"freeze_audit_v1"/"final_report.json"
    if not physics.is_file():return False
    real_coverage=json.loads((ROOT/"evaluation"/"v009"/"candidate_development_coverage.json").read_bytes())["verified"]
    for stage,models in CANDIDATES.items():
        for model,seeds in models.items():
            for seed in seeds:
                name=f"{stage}_{model}_s{seed}"
                if not (HERE/"interface"/(name+".json")).is_file() or name not in real_coverage or not (ROOT/"experiments"/"audited_selection_v1"/"results"/name/"finished.json").exists():return False
        for method in ("parts","total"):
            if not (ROOT/"runs"/f"{stage}_set_{method}_s17"/"finished.json").is_file():return False
    return True


def main():
    if Path(PY).parent.parent.name!="genshin":raise EnvironmentError("Launch with the project genshin interpreter")
    lock=(HERE/"release_operator.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stored=HERE/"operator_protocol.json"
    protocol={"programs":sources(),"operator_sha256":digest(Path(__file__)),"sharing":"all candidates finalized before selecting one for all four robots"}
    if stored.exists() and json.loads(stored.read_bytes())!=protocol:raise ValueError("Release operator was changed after launch")
    if not stored.exists():
        with stored.open("x") as f:json.dump(protocol,f,indent=2)
    log("waiting_for_physical_freeze_and_complete_candidate_comparisons")
    while not ready():time.sleep(45)
    if protocol["programs"]!=sources():raise ValueError("Protocol changed while waiting")
    selected=HERE/"selected.json"
    if not selected.exists():execute("select",HERE/"select_model.py",["--register"])
    selection=json.loads(selected.read_bytes())
    if selection["code"]!=sources():raise ValueError("Stored selection uses different source")
    name=selection["run"];out=HERE/"locked_native_interventions";cert=HERE/"locked_native_interventions.json"
    e2_args=["--checkpoint",selection["checkpoint"],"--registry",ROOT/"production"/"e2_v1"/"test_locked_paired.jsonl","--output",out]
    if not cert.exists():execute("register_native_interventions",E2,[*e2_args,"--register",cert])
    execute("register_real",REAL,["register","--run",name,"--reason",selection["selection"]+"; verified 43-model synthetic training and physical parent separation."])
    log("frozen_all_endpoints",candidate=name,candidate_receipt_sha256=digest(selected),native_receipt_sha256=digest(cert),
        real_receipt_sha256=digest(ROOT/"evaluation"/"locked_final"/"receipt.json"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        operations=[("real",REAL,["run"]),("simulation",HERE/"score_scenes.py",["--workers","8"]),
                    ("native_interventions",E2,[*e2_args,"--freeze",cert])]
        pending={op:pool.submit(execute,op,p,args) for op,p,args in operations}
        for op,future in pending.items():future.result()
    execute("publish",HERE/"report.py",[])
    log("all_endpoints_complete",candidate=name)


if __name__=="__main__":main()
