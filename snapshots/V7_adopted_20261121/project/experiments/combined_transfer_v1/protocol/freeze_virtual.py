"""Register one simulation test run before predicting any held-out queries."""
import argparse
from pathlib import Path
import json
import sys
from cohort import ROOT, digest, put, stratified
sys.path.insert(0,str(ROOT))
from audit.training_partitions import verify_completed
from audit.test_population import test_population


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reason",required=True);p.add_argument("--max-scenes",type=int)
    p.add_argument("--profiles",nargs="+",required=True);p.add_argument("--budgets",nargs="+",required=True,type=int)
    p.add_argument("--seeds",nargs="+",required=True,type=int);p.add_argument("--frames",nargs="+",required=True)
    p.add_argument("--queries",type=int,default=16);p.add_argument("--region",action="store_true")
    p.add_argument("--periodic-std",type=float,default=0);p.add_argument("--remainder-std",type=float,default=0)
    p.add_argument("--exclude-test-parents-cohort",type=Path,default=None)
    a=p.parse_args()
    if a.receipt.exists() or a.output.exists():raise FileExistsError(a.receipt)
    state=json.loads(a.cohort.read_bytes())
    if not state["collision_audited"]:raise ValueError("Confirm independent collision acceptance for final tests")
    cfg=json.loads((a.checkpoint.parent/"config.json").read_bytes())
    if cfg["cohort_sha256"]!=digest(a.cohort):raise ValueError("Checkpoint trained under a different outer partition")
    if not (a.checkpoint.parent/"finished.json").is_file():raise ValueError("Training has not finished")
    evidence=verify_completed(a.checkpoint.parent)
    if evidence["weights_sha256"].get(a.checkpoint.name)!=digest(a.checkpoint):
        raise ValueError("Unregistered checkpoint")
    population=test_population(state,a.exclude_test_parents_cohort,a.max_scenes,stratified)
    code=a.checkpoint.parent/"code"
    settings={k:getattr(a,k) for k in ("profiles","budgets","seeds","frames","queries","max_scenes","region","periodic_std","remainder_std")}
    a.receipt.parent.mkdir(parents=True,exist_ok=True)
    put(a.receipt,{"checkpoint_sha256":digest(a.checkpoint),"cohort_sha256":digest(a.cohort),"reason":a.reason,
                   "output":str(a.output.resolve()),"settings":settings,"audit":evidence,"population":population,
                   "bundle":{p.name:digest(p) for p in sorted(code.glob("*.py"))},
                   "score_sha256":digest(Path(__file__).with_name("virtual_eval.py")),
                   "public_certificate_sha256":digest(Path(__file__).with_name("public_certificate.py")),
                   "metrics_sha256":digest(Path(__file__).with_name("virtual_metrics.py"))})
