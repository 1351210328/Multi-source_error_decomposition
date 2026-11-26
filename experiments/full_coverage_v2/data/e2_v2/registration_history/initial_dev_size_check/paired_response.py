"""Frozen paired E2 mechanism retest for the selected full-coverage candidate."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import hashlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

HERE=Path(__file__).resolve().parent
STAGE=HERE.parents[1]
PROJECT=STAGE.parents[1]
PROD=PROJECT/"production"
HISTORY=PROJECT/"experiments/final_protocol_v1"
OLD=HISTORY/"locked_native_interventions"
sys.path[:0]=[str(STAGE),str(PROJECT/"experiments/v001"),str(PROJECT),str(PROD)]
import e2_effects as historical
from inference.predict import FrozenScenePredictor
from inference.observability import ordered_inputs
from data.full_coverage import MANIFEST_SHA256, _manifest, require
from data.audit_passes import atomic
from data.watch_closed_epochs import fingerprint,read
from e2_paired import load_paired_tasks

FIELDS=("parent","mechanism","model","frame","profile","budget","seed")
SOURCES=tuple(historical.SOURCES)
MECHANISMS=("com_shift","nonlinear_compliance","joint_intervention")
TEST_DATA=PROD/"e2_v1/test_locked_paired.jsonl"
DEV_DATA=PROD/"e2_v1/development_paired.jsonl"


def key(item):
    return tuple(item[x] for x in FIELDS)


def seal(path,record):
    """A completed registration cannot be replaced by a rerun."""
    if not path.exists():
        with path.open("x",encoding="utf8") as f:
            json.dump(record,f,ensure_ascii=False,indent=2)
            f.write("\n")
    require(read(path)==record,"Existing E2 registration differs: "+str(path))


def design():
    archive=read(HISTORY/"locked_native_interventions.json")
    cfg=archive["protocol"]
    paths=(PROJECT/"experiments/v001/e2_effects.py",PROJECT/"experiments/v001/virtual_metrics.py",
           PROJECT/"inference/observability.py",PROD/"e2_paired.py",PROD/"fast_scene.py",PROD/"task_frame_adapter.py")
    known={p.name:fingerprint(p) for p in paths}
    require(known==cfg["source"] and cfg["registry_sha256"]==fingerprint(TEST_DATA) and
            read(OLD/"finished.json")["results_sha256"]==fingerprint(OLD/"results.jsonl"),"Historical paired evaluation changed")
    require(read(OLD/"config.json")==cfg and read(OLD/"finished.json")["matched_cases"]==960,
            "Historical score/registration mismatch")
    return {"protocol":"paired_native_E2_v2","base_protocol_sha256":fingerprint(HISTORY/"locked_native_interventions.json"),
            "prior_checkpoint_sha256":cfg["checkpoint_sha256"],"prior_results_sha256":fingerprint(OLD/"results.jsonl"),
            "frozen_standard_sha256":MANIFEST_SHA256,"original_registry_sha256":cfg["registry_sha256"],
            "development_registry_sha256":fingerprint(DEV_DATA),"prior_programs":known,
            "implementation_sha256":fingerprint(Path(__file__)),"prediction_implementation_sha256":fingerprint(PROJECT/"inference/predict.py"),
            "frames":cfg["frames"],"profiles":cfg["profiles"],"budgets":cfg["budgets"],"seeds":cfg["seeds"],"queries":cfg["queries"],
            "mechanisms":list(MECHANISMS),"sources":list(SOURCES),"episode":0,"missing_rate":0.5,
            "exposure":"one unchanged reference plus three native interventions; all four receive identical support/query rows and public masks",
            "aggregation":"root mean squared vector within 16 queries, then arithmetic mean over seeds and independently over equal-weight parent installations",
            "scope":"supplemental paired response; add zero observations to the standard 8599705 denominator"}


def families(partition):
    rows=[json.loads(s) for s in (TEST_DATA if partition=="test" else DEV_DATA).read_text().splitlines()]
    table=_manifest()
    base_ids=set()
    fixed=set()
    variant_ids=set()
    for parent in rows:
        fid=parent["paired_parent_id"]
        f=parent["parent_fixed_scene_id"]
        require(fid in table and fid not in base_ids and f not in fixed and table[fid]["parent_fixed_scene_id"]==f and
                table[fid]["splits"]["seen_model_scene_holdout"]==partition and table[fid]["digests"]["raw"]==parent["baseline_sha256"],
                "Incorrect E2 parent origin or partition")
        base_ids.add(fid);fixed.add(f)
        children=parent["interventions"]
        require(len(children)==3 and {r["mechanism"] for r in children}==set(MECHANISMS),"Incomplete E2 intervention group")
        for r in children:
            require(r["id"] not in variant_ids and r["id"] not in table and r["parent_fixed_scene_id"]==f and
                    r["parent"]==fid and r["split"]==partition and r["native_replay"]==1000 and r["model"]==table[fid]["robot_model"],
                    "Intervention overlaps standard observations or loses physical lineage")
            variant_ids.add(r["id"])
            cache=read(PROD/"e2_v1/fast_cache"/(r["id"]+".json"))
            require(cache["source_sha256"]==r["source_sha256"] and cache["rows"]==r["rows"],
                    "Native E2 source or row count differs from frozen registry")
    require(len(rows)==(8 if partition=="test" else 4),"Unexpected E2 cohort size")
    return rows


def weight_for_test():
    decision=STAGE/"selected_real_retest.json"
    require(decision.is_file(),"Final selection is pending")
    sel=read(decision)
    require(sel["confirm_retest"] and sel["development_panel_sha256"]==fingerprint(STAGE/"selection/frozen_development_panel.json") and
            sel["selection_rule_sha256"]==fingerprint(STAGE/"real_selection_rule.md"),"Selected model/rule registration changed")
    name,e=sel["candidate"].rsplit("_e",1)
    require(Path(name).name==name and e.isdecimal(),"Unsafe candidate/epoch identifier")
    run=STAGE/"runs"/name
    model=run/"code"
    weight=run/f"epoch_{int(e)}.pt"
    training=STAGE/"data/runtime_audit"/name/f"epoch_{int(e)}.json"
    require(training.is_file(),"Awaiting closed training-lineage witness")
    proof=read(training)
    require(proof["passed"] and proof["cohort"]=="entire_frozen_split" and proof["distinct_physical_query_rows"]==6024995 and
            proof["checkpoint_sha256"]==sel["weights_sha256"]==fingerprint(weight),"Selected weight or full training lineage changed")
    actual={p.name:fingerprint(p) for p in model.glob("*.py")}
    require(actual==proof["model_files_sha256"],"Selected architecture differs from frozen training snapshot")
    return weight,model,{"candidate":sel["candidate"],"selection_sha256":fingerprint(decision),"weights_sha256":fingerprint(weight),
                         "architecture":actual,"train_lineage_receipt_sha256":fingerprint(training)}


def normrms(values):
    return float(np.sqrt(np.square(values).sum(axis=-1).mean()))


def rotation_signal(a,b):
    change=Rotation.from_rotvec(b[:,3:],degrees=True)*Rotation.from_rotvec(a[:,3:],degrees=True).inv()
    return float(np.sqrt(np.square(np.rad2deg(change.magnitude())).mean()))


def model_output(net,task):
    out=net(ordered_inputs(task["inputs"]))
    total=out["total"].detach().cpu().numpy()
    parts=out["parts"].detach().cpu().numpy()
    require(total.shape[1:]==(6,) and parts.shape==(len(total),4,6) and np.isfinite(total).all() and
            np.isfinite(parts).all() and np.max(np.abs(total-parts.sum(1)))<5e-5,"Invalid total/component predictions")
    return total,parts


def ids_hash(task):
    identity={side:[r["source_row_0based"] for r in task["metadata"]["records"][side]] for side in ("support","query")}
    identity["groups"]={s:[r["load_group"] for r in task["inputs"][s]] for s in ("support","query")}
    identity["masks"]=historical.masks(task["inputs"])
    return hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def compare_parent(args):
    row,partition,weight,model,protocol,small=args
    torch.set_num_threads(1)
    net=FrozenScenePredictor(weight,model).model
    fid=row["paired_parent_id"]
    cases=[]
    frames=protocol["frames"]
    budgets=[16] if small else protocol["budgets"]
    seeds=[17] if small else protocol["seeds"]
    with torch.inference_mode():
        for frame,n,seed,profile in itertools.product(frames,budgets,seeds,protocol["profiles"]):
            group=load_paired_tasks(fid,partition,frame=frame,n_support=n,n_query=protocol["queries"],seed=seed,
                                    profile=profile,episode=0,missing_rate=.5,production_root=PROD)
            left=group.pop("baseline")
            binding=ids_hash(left)
            y0,c0=historical.observables(left)
            yh0,ch0=model_output(net,left)
            for mech,task in group.items():
                require(ids_hash(task)==binding,"Relative effect does not use identical rows, group tokens and masks")
                y1,c1=historical.observables(task)
                yh1,ch1=model_output(net,task)
                dy=y1-y0
                ds=c1-c0
                pd=yh1-yh0
                ps=ch1-ch0
                line=dict(parent=fid,mechanism=mech,model=row["model"],frame=frame,profile=profile,budget=n,seed=seed,
                          paired_original_rows_and_masks_sha256=binding,matched_response_rms_mm=normrms(dy[:,:3]),
                          matched_response_rotation_geodesic_rms_deg=rotation_signal(y0,y1),
                          matched_prediction_delta_rmse_mm=normrms((pd-dy)[:,:3]),
                          matched_rotation_effect_geodesic_rmse_deg=historical.relative_rotation_error(y0,y1,yh0,yh1))
                for label,v in (("truth_effect",ds),("predicted_effect",ps),("source_effect",ps-ds)):
                    for suffix,vals in (("vector_rmse_mm",v[:,:,:3]),("rotvec_rmse_deg",v[:,:,3:])):
                        line[label+"_"+suffix]={k:normrms(vals[:,j,:]) for j,k in enumerate(SOURCES)}
                cases.append(line)
    return cases


def table(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(path,recs,partition):
    history={}
    if partition=="test":
        for line in (OLD/"results.jsonl").read_text().splitlines():
            row=json.loads(line)
            require(key(row) not in history,"Historical duplicate paired condition")
            history[key(row)]=row
        require({key(row) for row in recs}==set(history),"Historical and current intervention schedules differ")
    source_rows=[]
    total_rows=[]
    for r in recs:
        ctx={k:r[k] for k in FIELDS}
        old=history.get(key(r))
        if old:
            require(abs(old["matched_response_rms_mm"]-r["matched_response_rms_mm"])<1e-12,"Historical truth magnitude does not match")
        for s in SOURCES:
            for axis,unit in (("vector_rmse_mm","mm"),("rotvec_rmse_deg","deg")):
                new=r["source_effect_"+axis][s]
                previous=old["source_effect_"+axis][s] if old else None
                source_rows.append(dict(**ctx,source=s,unit=unit,true_effect=r["truth_effect_"+axis][s],
                                        zero_response_error=r["truth_effect_"+axis][s],predicted_effect=r["predicted_effect_"+axis][s],
                                        new_response_error=new,milestone_response_error=previous,new_minus_milestone=None if old is None else new-previous))
        for unit,sig,err in (("mm","matched_response_rms_mm","matched_prediction_delta_rmse_mm"),
                             ("deg","matched_response_rotation_geodesic_rms_deg","matched_rotation_effect_geodesic_rmse_deg")):
            val=r[err];prev=old[err] if old else None
            total_rows.append(dict(**ctx,source="total",unit=unit,true_effect=r[sig],zero_response_error=r[sig],new_response_error=val,
                                   milestone_response_error=prev,new_minus_milestone=val-prev if old else None))
    table(path/"source_matched_cases.csv",source_rows)
    table(path/"total_matched_cases.csv",total_rows)
    def reduce_rows(rows,keys):
        groups=defaultdict(list)
        for row in rows:groups[tuple(row[k] for k in keys)].append(row)
        records=[]
        for keyvals,part in sorted(groups.items()):
            unit={k:v for k,v in zip(keys,keyvals)}
            # Each parent has the same registered cases per stratum; keep explicit equal-parent means.
            parents=defaultdict(list)
            for row in part:parents[row["parent"]].append(row)
            unit.update(parents=len(parents),cases=len(part))
            for field in ("true_effect","zero_response_error","predicted_effect","new_response_error","milestone_response_error","new_minus_milestone"):
                if not all(field in row and row[field] is not None for row in part):continue
                unit[field]=float(np.mean([np.mean([row[field] for row in byparent]) for byparent in parents.values()]))
            records.append(unit)
        return records
    for name,rows in (("source",source_rows),("total",total_rows)):
        table(path/(name+"_by_condition.csv"),reduce_rows(rows,("mechanism","frame","profile","budget","source","unit")))
        table(path/(name+"_across_conditions.csv"),reduce_rows(rows,("mechanism","source","unit")))


def run(args):
    require(Path(sys.executable).parent.parent.name=="genshin","Use genshin for E2 scoring")
    cfg=design()
    seal(HERE/"design.json",cfg)
    if args.mode=="register":
        return
    if args.mode=="rehearsal":
        partition="development"
        weight=PROJECT/"milestones/01_v012_839_s41/deployment/best.pt"
        model=weight.parent/"code"
        ref={"candidate":"milestone_839_technical_rehearsal","weights_sha256":fingerprint(weight)}
        require(ref["weights_sha256"]==cfg["prior_checkpoint_sha256"],"Rehearsal fixture checkpoint differs")
        rows=families(partition)[:1]
        dest=HERE/"development_rehearsal"
    else:
        partition="test"
        if args.watch:
            while not (STAGE/"selected_real_retest.json").exists():
                time.sleep(30)
        weight,model,ref=weight_for_test()
        rows=families(partition)
        dest=HERE/"selected_locked"
    receipt=dict(design_sha256=fingerprint(HERE/"design.json"),model=ref,partition=partition,
                 parents=[r["paired_parent_id"] for r in rows],original_fixed_parents=[r["parent_fixed_scene_id"] for r in rows],
                 technical_subset=args.mode=="rehearsal",weights=str(weight.relative_to(PROJECT)),architecture=str(model.relative_to(PROJECT)))
    seal(HERE/(dest.name+"_registration.json"),receipt)
    dest.mkdir(exist_ok=True)
    lock=(HERE/(dest.name+".lock")).open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (dest/"finished.json").exists():
        done=read(dest/"finished.json")
        require(done["registration_sha256"]==fingerprint(HERE/(dest.name+"_registration.json")) and
                all(fingerprint(dest/name)==v for name,v in done["artifacts"].items()),"Existing E2 products changed")
        return
    with ProcessPoolExecutor(max_workers=min(len(rows),args.workers),mp_context=mp.get_context("spawn")) as pool:
        batches=list(pool.map(compare_parent,[(row,partition,weight,model,cfg,args.mode=="rehearsal") for row in rows]))
    results=sorted(itertools.chain.from_iterable(batches),key=key)
    require(len(results)==len(set(key(r) for r in results))==(12 if partition=="development" else 960),"Incorrect E2 endpoint count")
    with (dest/"results.jsonl").open("w") as f:
        for r in results:f.write(json.dumps(r,allow_nan=False)+"\n")
    summarize(dest,results,partition)
    artifacts={p.name:fingerprint(p) for p in dest.iterdir() if p.is_file() and p.name!="finished.json"}
    atomic(dest/"finished.json",dict(registration_sha256=fingerprint(HERE/(dest.name+"_registration.json")),partition=partition,
              parents=len(rows),matched_cases=len(results),queries_per_case=cfg["queries"],weights_sha256=ref["weights_sha256"],
              historical_weight_sha256=cfg["prior_checkpoint_sha256"],historical_results_sha256=cfg["prior_results_sha256"],
              supplemental_distinct_standard_rows_added=0,artifacts=artifacts))
    print(partition,len(rows),len(results),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","rehearsal","selected"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--watch",action="store_true")
    run(p.parse_args())
