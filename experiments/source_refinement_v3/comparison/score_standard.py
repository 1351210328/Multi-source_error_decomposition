"""Full parent-corpus replay of the later source-only model, including every held-out physical row."""
import argparse
import fcntl
import multiprocessing as mp
from pathlib import Path
import sys
STUDY=Path(__file__).resolve().parents[1]
FULL=STUDY.parent/"full_coverage_v2"
sys.path.insert(0,str(FULL))
import score_coverage as full
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument("--decision",type=Path);p.add_argument("--pilot",action="store_true")
    p.add_argument("--split",choices=("development","test"),default="development")
    p.add_argument("--preset",choices=("balanced","site_scene","site_actual_base"),default="balanced")
    p.add_argument("--workers",type=int,default=12);a=p.parse_args()
    if a.pilot:
        if a.split!="development":raise ValueError("Technical trial allowed on development only")
        ck=FULL/"runs/coverage_rebase_std17/epoch_2.pt";code=ck.parent/"code";name="technical_parent";locksha=None
    else:
        d=full.read(a.decision);ck=full.ROOT/d["checkpoint"];code=full.ROOT/d["code_dir"];name=d["candidate"];locksha=full.digest(a.decision)
        if d["checkpoint_sha256"]!=full.digest(ck) or not d["allow_blind"]:raise ValueError("Final internal lock required")
    shared=full.build_shared();fc,_=full.data_api(shared);ids=sorted(fc.scene_ids(a.split))
    if a.pilot:ids=ids[:2]
    out=STUDY/"standard_replay"/name/(a.split+"_"+a.preset);out.mkdir(parents=True,exist_ok=True)
    prior=FULL/"virtual/coverage_rebase_std17_e2"/(a.split+"_"+a.preset)
    settings=dict(checkpoint=str(ck),model_dir=str(code),output=str(out),shared=str(shared),split=a.split,preset=a.preset,ids=ids,
        workers=a.workers,chunk=384,radii={},pilot=a.pilot,lock_sha256=locksha,weights_sha256=full.digest(ck),historical_scores_sha256=full.digest(prior/"finished.json"),reference_schedule=full.digest(FULL/"common.py"),score_source=full.digest(FULL/"score_coverage.py"),wrapper=full.digest(Path(__file__)))
    with (out/"operator.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);receipt=out/"protocol.json"
        if receipt.exists() and full.read(receipt)!=settings:raise ValueError("Scoring inputs changed")
        if not receipt.exists():full.write(receipt,settings)
        if (out/"finished.json").exists():return
        ctx=mp.get_context("fork");ps=[ctx.Process(target=full.evaluate_worker,args=(i,a.workers,settings)) for i in range(a.workers)]
        for child in ps:child.start()
        for child in ps:child.join()
        if any(p.exitcode for p in ps):raise RuntimeError("A full-coverage replay worker failed")
        summary=full.summarize(out,settings);max_total=0.;max_completion=0.;sources=[];prior_doc=full.read(prior/"finished.json")
        for key in ids:
            name_json=key+".json";path=prior/"scenes"/name_json
            if full.digest(path)!=prior_doc["scene_scores"][key]:raise ValueError("Archived parent scene changed")
            old=full.read(path);new=full.read(out/"scenes"/name_json)
            for field in ("model","frame","profile","budget","poses","source_sha256","rows"):
                if old[field]!=new[field]:raise ValueError("Different public test condition")
            max_total=max(max_total,*[abs(old[f]-new[f]) for f in ("total_mm","observed_mm","axis_mae_mm","total_deg")])
            ca=old["public_completion_counts_estimates_sse"];cb=new["public_completion_counts_estimates_sse"]
            if ca.keys()!=cb.keys():raise ValueError("Missing completion output")
            for field in ca:max_completion=max(max_completion,float(np.max(np.abs(np.asarray(ca[field])-np.asarray(cb[field])))))
            sources.append([old["model"],key,old["source_mm"],new["source_mm"],old["source_deg"],new["source_deg"]])
        if max_total>1.e-5 or max_completion>1.e-5:raise ValueError(f"Public outputs changed {max_total} {max_completion}")
        full.write(out/"source_pairs.json",sources)
        sys.path.insert(0,str(FULL/"data"))
        import coverage as row_audit
        proof=row_audit.audit(out/"coverage",a.split,"either",ids if a.pilot else None,False,1)
        if not proof["passed"] or proof["distinct_physical_query_rows"]!=summary["rows"]:raise ValueError("Missing or repeated physical query records")
        full.write(out/"coverage_audit.json",proof)
        summary.update(max_parent_total_metric_difference=max_total,max_parent_completion_difference=max_completion,
            row_audit_sha256=full.digest(out/"coverage_audit.json"),paired_sources_sha256=full.digest(out/"source_pairs.json"),protocol_sha256=full.digest(receipt))
        full.write(out/"finished.json",summary)
        print(a.split,a.preset,summary["rows"],summary["model_macro"]["source_mm"],flush=True)
if __name__=="__main__":main()

