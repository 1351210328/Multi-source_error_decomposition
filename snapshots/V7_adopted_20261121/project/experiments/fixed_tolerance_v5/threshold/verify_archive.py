"""Compare each era-v4 registered development assignment to its original sum of squared total residuals."""
from pathlib import Path
import json
import hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/"world_sources_v4/model/stats/development"
protocol=json.loads((HERE/"protocol.json").read_bytes())
summary=json.loads((HERE/"locked_thresholds.json").read_bytes())
budgets=protocol["support_budgets"]
ref_sse=np.zeros(2);replay_sse=np.zeros(2);worst=np.zeros(2);worst_rmse=np.zeros(2)
n=0;ids=[]
for s in protocol["assignments"]:
    sid=s["physical_id"]
    with np.load(OLD/(sid+".npz"),allow_pickle=False) as old, np.load(HERE/"scenes"/(sid+".npz"),allow_pickle=False) as new:
        assert str(old["scene"])==sid and str(old["profile"])==s["profile"] and str(old["layout"])==s["layout"]
        b=int(old["budget"]);nrows=int(old["rows"]);res=new["residual"][budgets.index(b)]
        assert len(res)==nrows
        a=np.square(res.reshape(nrows,2,3)).sum(axis=(0,2))
        c=old["total"]
        worst=np.maximum(worst,abs(a-c)/np.maximum(c,1e-15))
        worst_rmse=np.maximum(worst_rmse,abs(np.sqrt(a/nrows)-np.sqrt(c/nrows)))
        ref_sse+=c;replay_sse+=a;n+=nrows;ids.append(sid)
if (worst_rmse>1e-6).any():raise ArithmeticError(f"Registered development RMSE mismatch {worst_rmse}")
assert n==summary["distinct_rows"]
report={"installations":len(ids),"rows_at_previously_registered_one_budget_each":n,
        "axes":["position_mm","orientation_deg"],"historical_prior_pooled_vector_RMSE":np.sqrt(ref_sse/n).tolist(),
        "current_matched_budget_pooled_vector_RMSE":np.sqrt(replay_sse/n).tolist(),
        "maximum_per_installation_absolute_RMSE_difference":worst_rmse.tolist(),
        "maximum_per_installation_relative_SSE_difference":worst.tolist(),"matched_preexisting_scene_score_count":len(ids),
        "lock_sha256":hashlib.sha256((HERE/"locked_thresholds.json").read_bytes()).hexdigest()}
(HERE/"archived_development_crosscheck.json").write_text(json.dumps(report,indent=2,allow_nan=False))
print(report,flush=True)

