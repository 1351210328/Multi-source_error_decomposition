"""Create a human-auditable index of all statistical trials and their immutable source snapshots."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT))
from audit.training_partitions import audit


def read(p):
    return json.loads(p.read_bytes()) if p.exists() else {}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def export(path):
    rep=audit();records=[]
    for d in sorted((ROOT/"runs").iterdir()):
        if not d.is_dir():continue
        cfg=read(d/"config.json");provenance=read(d/"provenance.json");report=rep.get(d.name,{})
        data=read(d/"physical_splits.json");args=cfg.get("arguments",{});history=read(d/"training_coverage.json")
        sources=d/"code";log=d/"events.jsonl"
        records.append(dict(run=d.name,status=report.get("release_partition_status","other training protocol"),
            completed=(d/"finished.json").is_file(),strict_physical_data=data.get("collision_audited",False),
            training_source=args.get("source",cfg.get("source",provenance.get("source",""))),interpreter=cfg.get("interpreter",provenance.get("interpreter","")),
            seed=args.get("seed",cfg.get("seed","")),planned_steps=args.get("steps",""),logged_optimizer_steps=report.get("logged_steps",""),
            selected_step=read(d/"selected.json").get("step",""),strict_data_pool_installations=len(data.get("entries",{})),
            visited_training_installations=report.get("visited_installations",""),visited_support_or_query_records=history.get("distinct_support_or_query_records",""),
            checkpoint_sha256=sha(d/"best.pt"),cohort_sha256=cfg.get("cohort_sha256",""),parent_sha256=report.get("parent_checkpoint_sha256",""),
            source_dir=str(sources.relative_to(ROOT)) if sources.is_dir() else "",event_log=str(log.relative_to(ROOT)) if log.exists() else "",
            config_sha256=sha(d/"config.json"),direct_partition_violations=len(report.get("direct_violations",[])),
            invalid_lineage=" ".join(report.get("invalid_lineage",[]))))
    temp=path.with_suffix(".partial")
    with temp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    os.replace(temp,path)
    print(len(records),path)


if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--after-release",action="store_true");a=cli.parse_args()
    if a.after_release:
        while not (ROOT/"reports"/"final_release"/"receipt.json").is_file():time.sleep(45)
    label="training_registry_final.csv" if a.after_release else "training_registry_progress.csv"
    export(ROOT/"audit"/label)
