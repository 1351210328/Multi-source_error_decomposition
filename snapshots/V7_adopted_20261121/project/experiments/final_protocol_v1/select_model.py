"""Select one fixed shared predictor from development-only scores and register its prospective tests."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics as stats
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"experiments"/"v001"))
from audit.training_partitions import verify_completed
from audit.test_population import test_population
from cohort import stratified

GROWTH=ROOT/"experiments"/"scale_plan_v1"
PANELS=ROOT/"experiments"/"audited_selection_v1"
ROBOTS=("UR5","R2700","R3100","R3330")
SEEDS=(17,29,41,53,67)
CANDIDATES={"strict_growth_1200":{"v009":SEEDS,"v011":(17,),"v012":(17,29,41)},
            "strict_growth_2500":{"v009":(17,41),"v012":(17,41)},
            "strict_standard":{"v009":SEEDS,"v012":SEEDS}}


def digest(path):return sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_bytes())


def sources():
    fixed=[ROOT/"inference"/"observability.py",ROOT/"inference"/"predict.py",HERE/"select_model.py",HERE/"score_scenes.py",HERE/"report.py",HERE/"check_interface.py",
           ROOT/"experiments"/"v001"/"virtual_metrics.py",ROOT/"experiments"/"v001"/"baselines.py",
           ROOT/"experiments"/"v001"/"e2_effects.py",ROOT/"production"/"e2_paired.py",ROOT/"production"/"fast_scene.py",ROOT/"production"/"task_frame_adapter.py",
           ROOT/"experiments"/"v002_support_study"/"support_design.py",ROOT/"audit"/"release_guard.py"]
    return {str(p.relative_to(ROOT)):digest(p) for p in fixed}


def references():
    table=ROOT/"evaluation"/"reports"/"development_004"/"summary.csv"
    with table.open() as f:
        rows=[r for r in csv.DictReader(f) if r["method"]=="gtpn_five_initializations" and r["support_records"]=="64"]
    ref={r["robot"]:{"historical_limit":float(r["historical_110pct_marker_mm"]),
                     "matched_ensemble":float(r["mae_macro_mm"])} for r in rows}
    matched=load(ROOT/"evaluation"/"v009"/"selection_references.json")
    for robot,value in ref.items():
        history=matched["historical_reference"][robot]
        if abs(history["working_110pct_marker_mm"]-value["historical_limit"])>1e-10:
            raise ValueError("Historical reference differs from traced first-paper table")
        single=[r for r in matched["baseline_records"] if r["robot"]==robot and r["budget"]==64]
        if {r["support_seed"] for r in single}!=set(SEEDS):raise ValueError("Incomplete matched GTPN")
        value["matched_single"]=stats.mean(r["macro_mae_mm"] for r in single)
        value["historical_macro"]=history["macro_mean_mm"]
    if set(ref)!=set(ROBOTS):raise ValueError("Incomplete first-paper reference")
    return table,ref


def candidate(name,ref):
    run=ROOT/"runs"/name
    real=ROOT/"evaluation"/"v003"/"runs"/(name+"_dev")/"metrics.jsonl"
    panel=PANELS/"results"/name
    if not (run/"finished.json").exists() or not (panel/"finished.json").exists() or not real.exists():
        return {"run":name,"status":"awaiting development or training"}
    coverage=load(ROOT/"evaluation"/"v009"/"candidate_development_coverage.json")["verified"].get(name)
    if coverage is None:return {"run":name,"status":"incomplete real development"}
    if coverage["metrics_sha256"]!=digest(real) or coverage["n_unique_cells"]!=80:
        raise ValueError("Unverified real development metrics")
    data=[json.loads(l) for l in real.read_text().splitlines()]
    if len(data)!=80:return {"run":name,"status":"incomplete real development"}
    values=defaultdict(dict)
    for row in data:
        if row["budget"]==64:values[row["robot"]][row["seed"]]=row["metrics"]["macro_mae"]
    if set(values)!=set(ROBOTS) or any(set(v)!=set(SEEDS) for v in values.values()):raise ValueError("Wrong support seeds")
    interface=HERE/"interface"/(name+".json")
    if not interface.exists():return {"run":name,"status":"awaiting development or training"}
    checked=load(interface)
    if checked["checkpoint_sha256"]!=digest(run/"best.pt") or checked["inference_sha256"]!=digest(ROOT/"inference"/"predict.py") or checked["certificate_sha256"]!=digest(ROOT/"inference"/"observability.py"):
        raise ValueError("Changed interface or checkpoint")
    if not checked["passed"]:return {"run":name,"status":"deployment invariance failed","interface_sha256":digest(interface)}
    means={r:stats.mean(v.values()) for r,v in values.items()}
    qual=all(x<=ref[r]["historical_limit"] and x<=1.1*min(ref[r]["matched_ensemble"],ref[r]["matched_single"]) for r,x in means.items())
    v=load(panel/"finished.json")
    if (v["models"],v["cases"])!=(24,2400):raise ValueError("Incomplete matched virtual panel")
    audit=verify_completed(run)
    if load(panel/"receipt.json")["audit"]!=audit:raise ValueError("Virtual scores were produced by a different run")
    return {"run":name,"status":"eligible" if qual else "above real development marker","real_axis_mae_mm":means,
            "model_macro_joint_objective":v["model_macro_joint_objective"],"real_sha256":digest(real),
            "panel_receipt_sha256":digest(panel/"receipt.json"),"score_sha256":digest(panel/"finished.json"),"interface_sha256":digest(interface),
            "checkpoint_sha256":audit["weights_sha256"]["best.pt"]}


def formal_population(name):
    frozen=ROOT/"production"/"strict_v1"/"freeze_audit_v1"
    census=frozen/"standard4300.jsonl"
    seal=load(frozen/"final_report.json")["plans"]["standard4300"]
    if digest(census)!=seal["manifest_sha256"]:raise ValueError("Physical freeze manifest mismatch")
    verified={r["physical_id"]:r for line in census.read_text().splitlines() if (r:=json.loads(line))}
    manifest=GROWTH/"strict_standard"/"physical_cohort.json"
    data=load(manifest)
    if len(verified)!=4300 or set(verified)!=set(data["entries"]):raise ValueError("Nonstandard physical population")
    for sid,rec in data["entries"].items():
        p=verified[sid]
        if p["parent_fixed_scene_id"]!=rec["parent_fixed_scene_id"] or p["splits"]["seen_model_scene_holdout"]!=rec["split"]:
            raise ValueError("Incompatible final physical splits")
    earlier=GROWTH/"strict_growth_2500"/"physical_cohort.json"
    pop=test_population(data,earlier,None,stratified)
    pop["all_planned_test_ids"]=stratified(data["entries"],"test",None,4219)
    testparents={verified[sid]["parent_fixed_scene_id"] for sid in pop["all_planned_test_ids"]}
    run=ROOT/"runs"/name
    training=load(run/"physical_splits.json")["entries"]
    if any(r["parent_fixed_scene_id"] in testparents and r["split"]!="test" for r in training.values()):
        raise ValueError("Previously optimized or selected installation in fresh test panel")
    return {"manifest":str(manifest),"manifest_sha256":digest(manifest),"physical_freeze_sha256":digest(census),**pop}


def main(prepare):
    table,ref=references()
    evaluations=[candidate(f"{stage}_{model}_s{seed}",ref) for stage,ms in CANDIDATES.items() for model,seeds in ms.items() for seed in seeds]
    usable=sorted((r for r in evaluations if r["status"]=="eligible"),key=lambda r:(r["model_macro_joint_objective"],r["run"]))
    missing=[r["run"] for r in evaluations if r["status"] in ("awaiting development or training","incomplete real development")]
    if not prepare:
        print(json.dumps({"evaluated":len(evaluations)-len(missing),"remaining":len(missing),
              "ranked_development":usable},indent=2))
        return
    if missing or not usable:raise RuntimeError("Selection requires all planned candidates and at least one meeting both reference criteria")
    chosen=usable[0]["run"];run=ROOT/"runs"/chosen
    stage=chosen.rsplit("_v",1)[0]
    baselines={f"set_{method}":f"{stage}_set_{method}_s17" for method in ("total","parts")}
    main_cfg=load(run/"config.json")
    proofs={label:verify_completed(ROOT/"runs"/n) for label,n in baselines.items()}
    for label,n in baselines.items():
        cfg=load(ROOT/"runs"/n/"config.json")
        if cfg["cohort_sha256"]!=main_cfg["cohort_sha256"] or cfg["arguments"]["steps"]!=main_cfg["arguments"]["steps"] or cfg["arguments"]["queries"]!=main_cfg["arguments"]["queries"]:
            raise ValueError("Control training budget or physical dataset differs")
    protocol={"matched_baselines":baselines,"baseline_audits":proofs,"run":chosen,"checkpoint":str(run/"best.pt"),"audit":verify_completed(run),
              "selection":"lowest 24-model joint virtual development objective among 43-model candidates meeting both real development markers on all four robots; deterministic lexical tie break",
              "comparison_sha256":digest(table),"paper_reference_sha256":digest(ROOT/"evaluation"/"v009"/"selection_references.json"),"selection_panel_design_sha256":digest(PANELS/"design.json"),
              "reference":ref,"candidates":evaluations,"virtual_test":formal_population(chosen),"code":sources(),
              "seeds":list(SEEDS),"queries":16,"budgets":[8,16,32,64],
              "profiles":["full","scene_hidden","load_hidden","position_only","mixed","orientation_hidden"],
              "frames":["scene","actual_base"],"extra_matched_support":["hidden","known_mass","known_joints","both"],
              "paired_support_scenes":80}
    with (HERE/"selected.json").open("x") as f:json.dump(protocol,f,indent=2)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--register",action="store_true")
    main(p.parse_args().register)
