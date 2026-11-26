"""Preselection certification of the conditionally active joint-feedback path."""
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent
def sha(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
if Path(sys.executable).parent.parent.name!="genshin":raise RuntimeError("Use genshin")
if (R/"experiments/final_protocol_v1/selected.json").exists() or (R/"evaluation/locked_final/receipt.json").exists():
    raise RuntimeError("Must register before final model selection")
formal=read(R/"experiments/final_protocol_v1/operator_protocol.json")
if any(sha(R/p)!=h for p,h in formal["programs"].items()):raise RuntimeError("Formal scoring code differs")
kernel=R/"inference/feedback_evidence.py"
measurement=R/"experiments/feedback_evidence_v1/development.json"
if read(measurement)["source_sha256"]!=sha(kernel):raise RuntimeError("Unit evidence source mismatch")
covered=[]
for p in sorted(H.glob("strict_growth_*.json")):
    q=read(p)
    if q["feedback"]["files_after"]["feedback_evidence.py"]!=sha(kernel) or q["feedback"]["builder_sha256"]!=sha(R/"inference/runtime_feedback.py") or q["development_identity_tasks"]!=96 or not q["known_zero_equal_to_reference"]:
        raise ValueError("Integrated evidence does not match release")
    covered.append({"run":q["run"],"identity_tasks":q["development_identity_tasks"],"simulated_feedback_tasks":q["stress_count"],
                    "artifact":p.name,"sha256":sha(p)})
if len(covered)!=3 or sum(q["simulated_feedback_tasks"] for q in covered)!=96:raise ValueError("Incomplete virtual evidence")
real=list((H/"real_dev").glob("result_*.json"))
if len(real)!=1 or read(real[0]).get("failures")!=[]:raise ValueError("Incomplete real development evidence")
files=["inference/feedback_evidence.py","inference/support_dispersion.py","inference/runtime_feedback.py","inference/export_selected.py","inference/runtime_validation.py",
       "experiments/public_feedback_v1/plan_sha256.txt","experiments/public_feedback_v1/PROTOCOL.md","experiments/public_feedback_v1/verify.py","experiments/public_feedback_v1/register.py","experiments/feedback_evidence_v1/verify.py","experiments/feedback_evidence_v1/DESIGN.md","experiments/feedback_evidence_v1/development.json",
       "experiments/public_metadata_v1/registration.json","experiments/public_metadata_v1/boundary_amendment.json","experiments/public_metadata_v1/joint_feedback_dev/development.json","experiments/public_metadata_v1/real_release/registration.json",
       "experiments/public_metadata_v1/physical_metadata_domain/evidence.json",str(real[0].relative_to(R))]
record={"time_utc":datetime.now(timezone.utc).isoformat(),"known_limit":"Prior frozen simulations and old real measurements have no measured joint feedback; positive field values supplied by this controlled experiment are independently synthesized solely for a development check.",
        "change":"Frozen trained feedback-embedding columns saw only absent feedback. Preserve this neutral embedding and route independent repeat evidence through the physical posterior covariance. No weight optimization. All 23 primary candidates, their selection scores, and the formal primary protocol stay pinned.",
        "virtual":covered,"real_dev":str(real[0].relative_to(R)),"operator_sha256":sha(R/"experiments/final_protocol_v1/operator_protocol.json"),"hashes":{f:sha(R/f) for f in files}}
with (H/"registration.json").open("x") as fp:json.dump(record,fp,ensure_ascii=False,indent=2);fp.write("\n")

