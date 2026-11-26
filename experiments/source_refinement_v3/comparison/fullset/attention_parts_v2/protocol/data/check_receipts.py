"""Positive model forwards on development and negative ledger/role/provenance tests."""
import copy
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time
import numpy as np
import torch

from coverage import CoverageRecorder, audit, pack
from full_coverage import PROJECT, _manifest, open_scene, require, scene_ids

SELF=Path(__file__).resolve().parent/"selfcheck"
sys.path.insert(0,str(PROJECT))
from inference.predict import FrozenScenePredictor
from inference.observability import ordered_inputs


def fails(fn):
    try:
        fn()
    except (ValueError,IndexError):
        return True
    raise AssertionError("Expected an explicit rejection")


def main():
    torch.set_num_threads(1)
    table=_manifest()
    ids=tuple(next(v for v in scene_ids("development") if table[v]["robot_model"]==model) for model in ("ur5","kawasaki_rs080n"))
    checkpoint=PROJECT/"milestones/01_v012_839_s41/training/best.pt"
    net=FrozenScenePredictor(checkpoint).model
    ledger=SELF/"observed_dev_forward"
    start=time.monotonic()
    operations=0
    for i,fid in enumerate(ids):
        for frame in ("scene","actual_base"):
            sc=open_scene(fid,frame,expected_split="development")
            with CoverageRecorder(ledger,worker=f"dev{i}_{frame}") as receipt, torch.inference_mode():
                for ep in sc.episodes(16,41,"position_only",support_poses=8):
                    for block_index,task in enumerate(ep.iter_tasks(240)):
                        input_rows=ordered_inputs(task["inputs"])
                        prediction=net(input_rows)
                        selected=[row["source_row_0based"] for row in task["metadata"]["records"]["query"]]
                        require(prediction["total"].shape==(len(selected),6) and
                                prediction["parts"].shape==(len(selected),4,6) and
                                torch.isfinite(prediction["total"]).all() and torch.isfinite(prediction["parts"]).all(),
                                "Frozen model produced invalid output")
                        key=f"dev-forward/{frame}/{fid}/{ep.fold}/{block_index}"
                        receipt.record_task(task,key)
                        operations+=1
    t1=time.monotonic()
    first=audit(ledger,"development","both",ids)
    parallel=audit(ledger,"development","both",ids,workers=2)
    require(first["passed"] and parallel["passed"] and first["row_coverage_receipt_sha256"]==parallel["row_coverage_receipt_sha256"],
            "A closed real-forward ledger did not reconcile equally in serial and parallel")
    note={"scope":"technical real-forward receipt verification on development; no training, calibration or formal test evaluation",
          "checkpoint":str(checkpoint.relative_to(PROJECT)),"physical_ids":ids,
          "observed_forward_chunks":operations,"model_forward_and_verify_seconds":t1-start,"parallel_receipt":parallel}
    ep=open_scene(ids[0],"scene",expected_split="development").episodes(16,41,"position_only",support_poses=8)[0]
    rows=ep.query_rows[:13]
    tests={}
    tests["wrong_split_rejected"]=fails(lambda:open_scene(ids[0],"scene","train"))
    tests["support_used_as_same_fold_query_rejected"]=fails(lambda:ep.task(ep.support_rows[:1]))
    tests["oversized_integer_row_id_rejected"]=fails(lambda:ep.task(np.array([2**32+int(rows[0])],dtype=np.int64)))
    tests["same_query_element_twice_rejected"]=fails(lambda:ep.task([int(rows[0])]*2))
    with tempfile.TemporaryDirectory(prefix="negative-ledger-",dir=SELF) as temp:
        temp=Path(temp)
        partial=temp/"partial"
        task=ep.task(rows)
        with CoverageRecorder(partial,"one") as log:
            log.record_task(task,"first")
            tests["identical_retry_idempotent"]=log.record(ep,rows,"first") is False
            tests["conflicting_retry_rejected"]=fails(lambda:log.record(ep,rows[:-1],"first"))
            changed=copy.deepcopy(task)
            changed["inputs"]["query"].reverse()
            tests["mismapped_input_rejected"]=fails(lambda:log.record_task(changed,"bad"))
            changed=copy.deepcopy(task)
            changed["targets"]["query"][0]["total_position_mean_mm"][0]+=1
            tests["mismapped_target_rejected"]=fails(lambda:log.record_task(changed,"badlabel"))
            tests["open_writer_rejected"]=fails(lambda:audit(partial,"development","scene",ids[:1]))
        r=audit(partial,"development","scene",ids[:1])
        tests["missing_fold_and_rows_fail"]=not r["passed"] and r["missing_physical_rows"]==ep.scene.n_rows-len(rows)
        tests["ledger_split_mismatch_rejected"]=fails(lambda:audit(partial,"train",expected_ids=scene_ids("train")[:1]))
        with CoverageRecorder(partial,"other") as log:
            log.record(ep,rows,"first")
            log.record(ep,rows,"distinct")
        r=audit(partial,"development","scene",ids[:1])
        tests["cross_worker_idempotent_replay_deduplicated"]=r["identical_ack_retries_across_shards"]==1
        tests["true_duplicate_consumption_fails"]=not r["passed"] and r["excess_query_exposures_within_plan"]==len(rows)
        with CoverageRecorder(partial,"third") as log:
            log.record(ep,rows[:-1],"first")
        tests["cross_worker_conflicting_commit_rejected"]=fails(lambda:audit(partial,"development","scene",ids[:1]))
        copied=temp/"copy"
        copied.mkdir()
        for file in ledger.glob("worker_*.sqlite3"):
            with sqlite3.connect(file) as src,sqlite3.connect(copied/file.name) as dst:
                src.backup(dst)
        extra=open_scene(ids[0],"actual_base","development").episodes(8,11,"full")[0]
        with CoverageRecorder(copied,"extra") as log:
            log.record(extra,extra.query_rows[:1],"extra")
        r=audit(copied,"development","both",ids)
        tests["multiple_same_frame_schedules_rejected"]=not r["passed"] and r["excess_schedules_in_one_scene_frame"]==1
        tests["different_role_plans_across_paired_frames_detected"]=r["frame_role_plan_mismatch"]==1
        bad=temp/"altered"
        bad.mkdir()
        with sqlite3.connect(next(partial.glob("worker_one.sqlite3"))) as src,sqlite3.connect(bad/"worker_counterfeit.sqlite3") as db:
            src.backup(db)
            db.execute("UPDATE events SET source='changed'")
            db.commit()
        tests["wrong_raw_source_hash_rejected"]=fails(lambda:audit(bad,"development","scene",ids[:1]))
    require(all(tests.values()),str(tests))
    note.update(tests=tests,passed=True)
    (SELF/"receipt_tests.json").write_text(json.dumps(note,indent=2)+"\n")
    print(json.dumps({"passed":True,"tests":len(tests),"model_chunks":operations,"physical_rows":parallel["distinct_physical_query_rows"]}))

if __name__=="__main__":
    main()
