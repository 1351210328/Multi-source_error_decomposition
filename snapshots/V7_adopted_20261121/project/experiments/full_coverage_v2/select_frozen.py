"""Rank the complete registered development panel and freeze a single immutable endpoint."""
import argparse
from datetime import datetime,timezone
import fcntl
from pathlib import Path
from common import ROOT, STAGE, digest, read, write

BASELINES={"milestone_839","standard_prior_s17"}
RULE_SHA="cf7ede7d74af7f624b45a02014f4b8844f3876881ef1c5c2180a4ab9987cd313"
A=STAGE/"data/runtime_audit"
E=STAGE/"evaluation"
def require(cond,message):
    if not cond:raise ValueError(message)

def inspect(run,k):
    tag=f"{run}_e{k}"
    r=STAGE/"runs"/run; v=STAGE/"virtual"/tag/"development_balanced"
    f={"epoch":r/f"epoch_{k}.json","weights":r/f"epoch_{k}.pt","train_audit":A/run/f"epoch_{k}.json",
       "virtual":v/"finished.json","virtual_audit":A/"virtual"/tag/"development_balanced.json",
       "real_development":E/"development"/tag/"finished.json","real_snapshot":E/"candidates"/tag/"snapshot.json"}
    waiting=[n for n,p in f.items() if not p.exists()]
    info={"candidate":tag,"run":run,"epoch":k,"control":run.startswith("coverage_v012_"),"waiting":waiting}
    if waiting:return info
    h=digest(f["weights"]);cfg=read(r/"config.json")
    eh=read(f["epoch"]);tr=read(f["train_audit"]);au=read(f["virtual_audit"]);v0=read(f["virtual"])
    dev=read(f["real_development"]);snapshot=read(f["real_snapshot"])
    require(h==eh["weights_sha256"]==tr["checkpoint_sha256"]==au["checkpoint_sha256"]==dev["context"]["weights_sha256"]==snapshot["weights_sha256"],tag+" has inconsistent weights")
    require(tr["model_files_sha256"]==au["model_files_sha256"]==snapshot["python_sources"],tag+" changed source across endpoints")
    require(eh["groups_in_epoch"]==eh["total_groups_in_epoch"] and not cfg["arguments"]["pilot_scenes"],"Incomplete gradient traversal")
    for ap,n,rows in ((tr,3013,6024995),(au,433,865685)):
        require(ap["passed"] and ap["candidate_final_receipt"] and ap["cohort"]=="entire_frozen_split" and ap["observed_installations"]==n and ap["distinct_physical_query_rows"]==rows and ap["missing_physical_rows"]==0 and ap["excess_query_exposures_within_plan"]==0,"Incomplete row receipt")
    require(au["score_marker_sha256"]==digest(f["virtual"]) and v0["max_source_closure"]<0.00005 and v0["models"]==43,"Invalid model/source development scores")
    require(dev["context"]["split"]=="development" and dev["context"]["snapshot_sha256"]==digest(f["real_snapshot"]) and dev["n_cells"]==80,"Invalid real development evaluation")
    four=dev["gtpn_and_paper_by_robot"]
    require(set(four)=={"UR5","R2700","R3100","R3330"},"A robot was omitted")
    passes=all(z["historical_point_pass"] and z["matched_gtpn_development_pass"] for z in four.values())
    require(passes==dev["development_eligible_by_previous_rule"],"Gate mismatch")
    info.update(weights_sha256=h,virtual_joint_loss=v0["model_macro"]["joint_loss"],total_mm=v0["model_macro"]["total_mm"],
                source_mm=v0["model_macro"]["source_mm"],total_deg=v0["model_macro"]["total_deg"],source_deg=v0["model_macro"]["source_deg"],
                real_macro_mae_mm={n:z["candidate_macro_mae_mm"] for n,z in four.items()},four_robot_gate=passes,
                file_sha256={n:digest(p) for n,p in f.items() if n!="weights"})
    if passes and not info["control"]:
        ip=E/"interface"/tag/"finished.json"
        if not ip.exists():
            info["waiting"].append("development interface tests")
        else:
            it=read(ip)
            require(it["weights_sha256"]==h and it["snapshot_sha256"]==digest(f["real_snapshot"]),"Interface checks used a different candidate")
            info.update(interface_pass=it["passed"],interface_receipt_sha256=digest(ip))
    return info

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--lock",action="store_true")
    a=p.parse_args();s=STAGE/"selection";s.mkdir(exist_ok=True)
    decision=STAGE/"selected_real_retest.json"
    with (s/"operator.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        require(digest(STAGE/"real_selection_rule.md")==RULE_SHA,"Stage selection rule changed")
        runs=[name for name in read(STAGE/"development_queue/registry.json") if name not in BASELINES]
        fixed=read(s/"candidate_registry.locked.json")
        require(runs==fixed["registry"] and all(digest(STAGE/"runs"/n/"config.json")==fixed["registered"][n]["train_config_sha256"] for n in runs),"Frozen candidate registry changed")
        candidates=[inspect(n,k) for n in runs for k in (1,2)]
        ready=all(not c["waiting"] for c in candidates)
        ranked=sorted((c for c in candidates if not c["waiting"] and not c["control"] and c.get("four_robot_gate") and c.get("interface_pass")),key=lambda z:(z["virtual_joint_loss"],z["candidate"]))
        panel={"registered_training_runs":runs,"ready":ready,"candidates":candidates,"ranking":[c["candidate"] for c in ranked],"rule_sha256":RULE_SHA}
        if decision.exists():
            held=read(decision);require(ready and ranked and held["candidate"]==ranked[0]["candidate"] and read(s/"frozen_development_panel.json")==panel,"Frozen selection would change")
            print("already frozen",held["candidate"]);return
        write(s/"development_progress.json",panel)
        if not a.lock:
            print("ready",ready,"ranked",panel["ranking"]);return
        require(ready,"Registered development endpoints are pending")
        require(ranked,"No qualifying trained architecture")
        for p in (STAGE/"virtual").glob("*/test_*/finished.json"):raise ValueError("A current-stage test already exists: "+str(p))
        win=ranked[0];tag=win["candidate"]
        write(s/"frozen_development_panel.json",panel)
        write(decision,{"candidate":tag,"weights_sha256":win["weights_sha256"],"snapshot_sha256":win["file_sha256"]["real_snapshot"],
              "development_receipt_sha256":win["file_sha256"]["real_development"],"selection_rule_sha256":RULE_SHA,
              "selection_reason":"All rows in the training and development splits verified, 4 real development thresholds and public interface passed, minimum conditional joint macro loss among eligible newly trained architectures.",
              "confirm_retest":True,"development_panel_sha256":digest(s/"frozen_development_panel.json"),
              "decision_utc":datetime.now(timezone.utc).isoformat(),"selection_program_sha256":digest(Path(__file__))})
        print("frozen",tag,win["virtual_joint_loss"])
if __name__=="__main__":main()

