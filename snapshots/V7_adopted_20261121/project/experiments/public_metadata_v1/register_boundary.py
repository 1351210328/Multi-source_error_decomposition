from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
r=Path.cwd();p=r/"experiments/public_metadata_v1"
if (r/"experiments/final_protocol_v1/selected.json").exists() or (r/"evaluation/locked_final/receipt.json").exists():raise RuntimeError("Independent selection already complete")
def sha(f):return sha256(f.read_bytes()).hexdigest()
cases=json.loads((p/"entrypoint_cases.json").read_bytes())
if cases["entry_builder_sha256"]!=sha(r/"inference/runtime_validation.py"):raise ValueError("Different tested public builder")
paths=["inference/export_selected.py","inference/runtime_validation.py","experiments/public_metadata_v1/registration.json","experiments/public_metadata_v1/entrypoint_cases.py","experiments/public_metadata_v1/entrypoint_cases_before.json","experiments/public_metadata_v1/entrypoint_cases.json","experiments/public_metadata_v1/real_dev/identity.json","experiments/public_metadata_v1/real_dev/byte_identity.json","experiments/public_metadata_v1/real_release/registration.json","experiments/public_metadata_v1/registered_export_selected.py","experiments/public_metadata_v1/registered_runtime_validation.py"]
rec=dict(registration_utc=datetime.now(timezone.utc).isoformat(),purpose="Independent malformed-input fixtures found nonfinite SVD from a negative repeat index, and silently coerced strings/booleans in numeric vectors; a single-element scalar mask for categorical fields was previously rejected. Require finite numeric physical components and nonnegative integer repeat numbers. Normalize scalar field masks consistently. All valid observation and query values in formal data are retained.",primary_scores_affected=False,training_weights_affected=False,development_evidence="59 pre/post public input boundary fixtures; additionally 60 real development tasks and 288 original-domain simulation tasks. Formal 80-cell released-versus-frozen comparison registered independently.",files={f:sha(r/f) for f in paths})
with (p/"boundary_amendment.json").open("x") as f:json.dump(rec,f,ensure_ascii=False,indent=2);f.write("\n")

