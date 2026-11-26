"""Await the sealed full-scale candidates, lock selection and run the released-weight endpoints."""
import fcntl
import subprocess
import time
from common import ROOT,STAGE,read,write
def execute(script,*args):
    subprocess.run([str(ROOT/"scripts/network_python"),str(script),*args],cwd=ROOT,check=True)
def main():
    folder=STAGE/"selection"
    with (folder/"finish_operator.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (STAGE/"selected_real_retest.json").exists():
            execute(STAGE/"select_frozen.py")
            panel=read(folder/"development_progress.json")
            if panel["ready"]:
                if not panel["ranking"]:raise RuntimeError("No eligible candidate in this registered study")
                execute(STAGE/"select_frozen.py","--lock");break
            time.sleep(25)
        decision=read(STAGE/"selected_real_retest.json");tag=decision["candidate"]
        execute(STAGE/"inspect_learned.py",tag)
        execute(STAGE/"evaluation/portable_release_v1/release.py","final",tag)
        execute(STAGE/"evaluation/evaluate.py","retest",tag)
        while not (folder/"completed_virtual_score_runs.json").exists() or not all((STAGE/"data/runtime_audit"/("selected_four_splits_"+p+".json")).exists() for p in ("balanced","site_scene","site_actual_base")):
            time.sleep(15)
        execute(STAGE/"report_stage.py")
        write(folder/"completed_core_workflow.json",{"candidate":tag,"weights_sha256":decision["weights_sha256"],"core_report":"report/全量研究结果.md"})
if __name__=="__main__":main()

