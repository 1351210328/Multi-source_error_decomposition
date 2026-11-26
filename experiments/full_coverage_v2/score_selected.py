"""Evaluate only the stage-frozen model through all registered virtual final presets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import subprocess
import time
from common import ROOT,STAGE,digest,read,write

def score_one(name,run,weight,preset):
    log=STAGE/"logs"/("final_"+preset+".log");start=time.time();bundles={}
    command=[ROOT/"scripts/network_python",STAGE/"score_coverage.py","--name",name,"--checkpoint",weight,
             "--model-dir",run/"code","--preset",preset,"--workers","7"]
    for split in ("development","calibration","test"):
        root=STAGE/"virtual"/name/(split+"_"+preset)
        with log.open("a") as handle:
            subprocess.run(list(map(str,[*command,"--split",split])),cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,check=True)
        finished=root/"finished.json";s=read(finished);proto=read(root/"protocol.json")
        if s["rows"]!={"development":865685,"calibration":853060,"test":855965}[split] or proto["weights_sha256"]!=digest(weight):
            raise ValueError("Wrong final score panel")
        bundles[split]={"rows":s["rows"],"receipt_sha256":digest(finished),"protocol_sha256":digest(root/"protocol.json")}
    return {"artifacts":bundles,"elapsed_seconds":round(time.time()-start,2)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--wait-for-lock",action="store_true");args=p.parse_args()
    lock_file=STAGE/"selected_real_retest.json"
    if args.wait_for_lock:
        while not lock_file.exists():time.sleep(15)
    sel=read(lock_file);tag=sel["candidate"];name,k=tag.rsplit("_e",1)
    out=STAGE/"selection";run=STAGE/"runs"/name;weight=run/f"epoch_{int(k)}.pt"
    if (not sel["confirm_retest"] or sel["weights_sha256"]!=digest(weight) or sel["development_panel_sha256"]!=digest(out/"frozen_development_panel.json")
        or sel["selection_rule_sha256"]!=digest(STAGE/"real_selection_rule.md")):
        raise ValueError("Unverified final selection")
    with (out/"score_selected.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        presets=["balanced","site_scene","site_actual_base"]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(score_one,tag,run,weight,preset) for preset in presets]
            outcomes={p:f.result() for p,f in zip(presets,futures)}
        write(out/"completed_virtual_score_runs.json",{"candidate":tag,"weights_sha256":digest(weight),"presets":outcomes})
if __name__=="__main__":main()

