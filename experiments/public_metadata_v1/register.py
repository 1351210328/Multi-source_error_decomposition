"""Freeze the public acquisition extension before opening independent evaluation predictions."""
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
def sha(p):return sha256(p.read_bytes()).hexdigest()
if Path(sys.executable).parent.parent.name!="genshin":raise RuntimeError("genshin required")
if (ROOT/"experiments/final_protocol_v1/selected.json").exists() or (ROOT/"evaluation/locked_final/receipt.json").exists():
    raise RuntimeError("Preselection registration cannot occur after model selection")
paths=["inference/export_selected.py","inference/runtime_schema.py","inference/runtime_validation.py","inference/acquisition_evidence.py","experiments/acquisition_evidence_v1/verify.py","experiments/acquisition_evidence_v1/development.json","experiments/acquisition_evidence_v1/DESIGN.md","experiments/public_metadata_v1/verify.py","experiments/public_metadata_v1/register.py","sources/03_数据与实验/任务数据适配/build_tasks.py","evaluation/v001/real_data.py","experiments/final_protocol_v1/operator_protocol.json"]
reports=sorted(HERE.glob("strict_growth_*.json"))
if len(reports)!=3:raise ValueError("Require all three candidate-family simulation comparisons")
results=[]
for p in reports:
    v=json.loads(p.read_bytes())
    if v["identity_cases"]!=96 or not v["identity_exact_for_all_outputs"]:raise ValueError("Failed equality")
    results.append({"file":p.name,"sha256":sha(p),"run":v["run"],"exact_tasks":v["identity_cases"],"stress_tasks":v["stress_cases"],"stress_summary":v["observational_summary"]})
record={"date_utc":datetime.now(timezone.utc).isoformat(),"state":"preselection, real and official main and native simulations unopened",
        "candidate_policy":"All 23 candidates unchanged. No added trainable weights or post-selection fit. The selected training checkpoint is reused byte for byte.",
        "scope":"Input fields in all primary evaluation are either one synthetic instrument marker or absent; quality/batch absent. The exporter is identical in these cases by construction. Measurements with richer metadata constitute a distinct deployment capability evaluated only on controlled development conditions.",
        "planned_real_check":"Raw source and total tensors on recorded real development measurements for all four sites and all three candidate families.",
        "deployment_requirement":"Compare actual selected standalone outputs to its training model, validate schema and masks, and record transitive file hashes, environment, examples and checkpoint.",
        "development":results,"files":{p:sha(ROOT/p) for p in paths}}
with (HERE/"registration.json").open("x") as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write("\n")

