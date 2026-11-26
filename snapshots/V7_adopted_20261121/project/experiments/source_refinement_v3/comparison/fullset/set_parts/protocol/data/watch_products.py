"""Audit produced epoch and score artifacts without invoking training, prediction or endpoint selection."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

from audit_passes import atomic
from coverage import audit, _open_db
from full_coverage import MANIFEST_SHA256, PROJECT, SPLITS, _manifest, require, scene_ids
from watch_closed_epochs import OUTPUT, STAGE, fingerprint, read, ready


def project_file(path):
    path=Path(path).resolve(strict=True)
    require(path.is_relative_to(PROJECT),"Outside this project")
    return path


def schedule_from(checksum, hints=()):
    candidates=[*hints,STAGE/"common.py",*sorted((STAGE/"runs").glob("*/protocol/common.py"))]
    for path in candidates:
        if path.exists() and fingerprint(path)==checksum:
            spec=importlib.util.spec_from_file_location("audited_protocol_schedule",path)
            m=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m.schedule
    raise ValueError("Cannot locate the fingerprinted evaluation/training schedule")


def check_schedule(ledger,ids,schedule_fn):
    seen={}
    for file in sorted(ledger.glob("worker_*.sqlite3")):
        db=_open_db(file)
        try:
            rows=db.execute("SELECT DISTINCT fid,frame,profile,budget,poses,seed,rate FROM events")
            for fid,frame,profile,budget,poses,seed,rate in rows:
                key=(frame,profile,budget,poses,int(seed))
                require(fid in ids and rate==0.5,"Ledger has unregistered installation or field masking rate")
                require(seen.setdefault(fid,key)==key,"One installation has multiple schedules in an official pass")
        finally:
            db.close()
    require(set(seen)==ids,"Schedule is missing expected installations")
    h=hashlib.sha256()
    for fid,key in sorted(seen.items()):
        require(tuple(schedule_fn(fid))==key,"Committed frame/profile/support budget or seed differs from published schedule for "+fid)
        h.update(json.dumps([fid,*key],separators=(",",":")).encode())
    return h.hexdigest()


def expected_split(split):
    ids=set(scene_ids(split))
    return ids,sum(_manifest()[fid]["rows"] for fid in ids)


def load_training(run,epoch,workers,out):
    cfg=read(run/"config.json")
    a=cfg["arguments"]
    proof=run/f"epoch_{epoch}.json"
    weight=run/f"epoch_{epoch}.pt"
    if not proof.is_file() or not weight.is_file() or not ready(run/f"coverage/epoch_{epoch}",a["workers"]):
        return None
    checksum=fingerprint(weight)
    stamp=read(proof)
    require(stamp["epoch"]==epoch and stamp["weights_sha256"]==checksum and a["pilot_scenes"]==0,"Unverified full-weight epoch")
    ids,rows=expected_split("train")
    ledger=run/f"coverage/epoch_{epoch}"
    common_hash=cfg["snapshot"]["protocol/common.py"]
    sched=schedule_from(common_hash,[run/"protocol/common.py"])
    sh=check_schedule(ledger,ids,lambda fid:sched(fid,epoch-1,a["seed"]))
    result=audit(ledger,"train","either",workers=workers)
    require(result["expected_physical_rows"]==rows and result["cohort"]=="entire_frozen_split","Incorrect training reference universe")
    model_hashes={p.name:fingerprint(p) for p in (run/"code").glob("*.py")}
    require(all(cfg["snapshot"]["code/"+name]==v for name,v in model_hashes.items()),"Training architecture version changed")
    result.update(run=run.name,epoch=epoch,checkpoint_sha256=checksum,checkpoint_relative=str(weight.relative_to(PROJECT)),
                  checkpoint_marker_sha256=fingerprint(proof),training_config_sha256=fingerprint(run/"config.json"),
                  ledger_relative=str(ledger.relative_to(PROJECT)),script_schedule_sha256=common_hash,
                  consumed_schedules_sha256=sh,model_files_sha256=model_hashes,role="optimizer-lineage original rows")
    atomic(out,result)
    return result


def load_score(score,workers,out):
    proto=score/"protocol.json"
    finished=score/"finished.json"
    if not proto.exists() or not finished.exists():
        return None
    reg=read(proto)
    if reg["pilot"]:
        return None
    split=reg["split"]
    preset=reg["preset"]
    require(split in SPLITS[1:] and preset in ("balanced","site_scene","site_actual_base"),"Unknown finished evaluation protocol")
    require(Path(reg["output"]).resolve()==score and reg["name"]==score.parent.name and score.name==split+"_"+preset,
            "Finished score alias differs from endpoint registry")
    if not ready(score/"coverage",reg["world"]):
        return None
    checkpoint=project_file(reg["checkpoint"])
    ph=fingerprint(proto)
    require(reg["weights_sha256"]==fingerprint(checkpoint),"Scored weight differs from registration")
    modeldir=project_file(reg["model_dir"])
    actual_code={p.name:fingerprint(p) for p in modeldir.glob("*.py")}
    require(reg["model_files"]==actual_code,"Score model/source fingerprint mismatch")
    shared=project_file(reg["shared"])
    require(fingerprint(shared/"hashes.json")==reg["data_sha256"],"Score data-adapter manifest changed")
    require(all(fingerprint(shared/name)==hg for name,hg in read(shared/"hashes.json").items()),"Score data-adapter implementation changed")
    ids,n=expected_split(split)
    require(len(reg["ids"])==len(ids) and set(reg["ids"])==ids,"Score registration differs from full frozen split")
    done=read(finished)
    require(done["protocol_sha256"]==ph and done["rows"]==n and done["installations"]==len(ids) and set(done["scene_scores"])==ids,
            "Completed score did not register the full frozen denominator")
    for fid,h in done["scene_scores"].items():
        require(fingerprint(score/"scenes"/(fid+".json"))==h,"Completed per-installation score artifact changed")
    sched=schedule_from(reg["schedule_sha256"])
    def local_schedule(fid):
        frame,profile,budget,poses,seed=sched(fid,0,83917,"evaluation")
        if preset.startswith("site_"):
            return preset[5:],"position_only",64,64,seed
        return frame,profile,budget,poses,seed
    sh=check_schedule(score/"coverage",ids,local_schedule)
    frames=preset[5:] if preset.startswith("site_") else "either"
    result=audit(score/"coverage",split,frames,workers=workers)
    result.update(candidate=reg["name"],preset=preset,checkpoint_sha256=reg["weights_sha256"],
                  checkpoint_relative=str(checkpoint.relative_to(PROJECT)),protocol_sha256=ph,
                  score_marker_sha256=fingerprint(finished),model_files_sha256=actual_code,
                  consumed_schedules_sha256=sh,per_installation_score_hashes_verified=len(ids),
                  ledger_relative=str((score/"coverage").relative_to(PROJECT)),role="frozen weight forward rows")
    atomic(out,result)
    return result


def cached(path, hashes):
    if not path.exists():
        return None
    rec=read(path)
    if rec.get("frozen_manifest_sha256")!=MANIFEST_SHA256 or not rec.get("consumed_schedules_sha256"):
        return None
    return rec if all(rec.get(k)==v for k,v in hashes.items()) else None


def pack(path,item):
    return {"path":str(path.relative_to(PROJECT)),"sha256":fingerprint(path),"rows":item["distinct_physical_query_rows"],
            "installations":item["observed_installations"],"checkpoint_sha256":item["checkpoint_sha256"],
            "passed":item["passed"] and item["candidate_final_receipt"] and item["cohort"]=="entire_frozen_split"}


def final_manifest(train_results,score_results,selected,preset):
    decision=read(selected)
    if not decision.get("confirm_retest"):
        return None
    cand,h=decision["candidate"],decision["weights_sha256"]
    if not all((cand,split,preset) in score_results for split in SPLITS[1:]):
        return None
    selected_scores=[score_results[(cand,s,preset)] for s in SPLITS[1:]]
    matching=[(path,record) for path,record in train_results.values() if record["checkpoint_sha256"]==h]
    if not matching:
        return None
    named=[p for p in matching if p[1]["checkpoint_relative"]==selected_scores[0][1]["checkpoint_relative"]]
    matching=named or matching
    require(len(matching)==1,"Ambiguous training origin for selected weight; provide an explicit versioned lineage")
    parts={"train":matching[0]}
    parts.update(dict(zip(SPLITS[1:],selected_scores)))
    records={s:pack(path,rec) for s,(path,rec) in parts.items()}
    origin=matching[0][1]["model_files_sha256"]
    eval_code=selected_scores[0][1]["model_files_sha256"]
    require(all(r["checkpoint_sha256"]==h and r["model_files_sha256"]==eval_code for _,r in selected_scores),
            "The three held-out splits did not all use the same checkpoint and model code")
    ids_by={split:set(scene_ids(split)) for split in SPLITS}
    require(len(set.union(*ids_by.values()))==sum(map(len,ids_by.values()))==4300,"Frozen parent groups overlap")
    total=sum(v["rows"] for v in records.values())
    complete=all(v["passed"] for v in records.values()) and total==8599705
    result=dict(passed=complete,standard_manifest_sha256=MANIFEST_SHA256,candidate=cand,checkpoint_sha256=h,preset=preset,
                selection_relative=str(selected.relative_to(PROJECT)),selection_sha256=fingerprint(selected),per_split=records,
                distinct_original_physical_rows=total,distinct_parent_installations=sum(v["installations"] for v in records.values()),
                training_architecture_source_identical_to_evaluation=(origin==eval_code),
                relationship="train covers optimizer lineage producing this checkpoint; development/calibration/test forward exactly these frozen weights",
                independence="fixed installations are disjoint across the four splits; views, presets and repeated optimization passes do not add source rows")
    return result


def cycle(args):
    train={}
    scores={}
    status={}
    for run in sorted((STAGE/"runs").glob(args.run_pattern)):
        cfg=run/"config.json"
        if not cfg.is_file():continue
        reg=read(cfg)["arguments"]
        if reg["pilot_scenes"]:continue
        for e in range(1,reg["epochs"]+1):
            out=OUTPUT/run.name/f"epoch_{e}.json"
            stamp=run/f"epoch_{e}.json"
            if not stamp.is_file():continue
            item=cached(out,{"checkpoint_marker_sha256":fingerprint(stamp),"training_config_sha256":fingerprint(cfg)})
            if item is None:
                item=load_training(run,e,args.workers,out)
                if item:
                    print("training receipt",run.name,e,item["passed"],flush=True)
            if item:train[run.name,e]=(out,item)
    for marker in sorted((STAGE/"virtual").glob("*/*/finished.json")):
        score=marker.parent
        if not re.fullmatch(r"(development|calibration|test)_(balanced|site_scene|site_actual_base)",score.name):
            continue
        proto=score/"protocol.json"
        if not proto.is_file():continue
        split,preset=score.name.split("_",1)
        out=OUTPUT/"virtual"/score.parent.name/(score.name+".json")
        item=cached(out,{"score_marker_sha256":fingerprint(marker),"protocol_sha256":fingerprint(proto)})
        if item is None:
            item=load_score(score,args.workers,out)
            if item:print("evaluation receipt",score.parent.name,score.name,item["passed"],flush=True)
        if item:scores[score.parent.name,split,preset]=(out,item)
    selection=STAGE/"selected_real_retest.json"
    finals={}
    if selection.exists():
        for preset in ("balanced","site_scene","site_actual_base"):
            proof=final_manifest(train,scores,selection,preset)
            if proof:
                path=OUTPUT/("selected_four_splits_"+preset+".json")
                atomic(path,proof)
                finals[preset]={"passed":proof["passed"],"sha256":fingerprint(path),"candidate":proof["candidate"],
                                "checkpoint_sha256":proof["checkpoint_sha256"],"rows":proof["distinct_original_physical_rows"]}
    status=dict(time_utc=datetime.now(timezone.utc).isoformat(),scope="completed products only; never starts the predictor",
                train={"%s/epoch_%s"%k:pack(*v) for k,v in train.items()},virtual={"/".join(k):pack(*v) for k,v in scores.items()},finals=finals)
    atomic(OUTPUT/"products_status.json",status)
    return finals


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--run-pattern",default="coverage_*")
    p.add_argument("--interval",type=int,default=45)
    p.add_argument("--watch",action="store_true")
    p.add_argument("--stop-after",choices=("balanced","site_scene","site_actual_base","all"),default="all")
    args=p.parse_args()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if not args.watch:
        cycle(args)
    else:
        with (OUTPUT/"products.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                results=cycle(args)
                expected=("balanced","site_scene","site_actual_base") if args.stop_after=="all" else (args.stop_after,)
                if all(k in results and results[k]["passed"] for k in expected):
                    break
                time.sleep(args.interval)
