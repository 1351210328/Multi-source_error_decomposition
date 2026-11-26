"""Development performance at observed-field and support-budget levels."""
from collections import defaultdict
import json
import numpy as np
from tools_model import HERE,atomic
R=HERE/"runs"
def read(path):return json.loads(path.read_bytes())
def stats(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r["parent"],r["model"])].append([r['response'][2][0],r['response'][3][0],r['truth_response'][3][0]])
    ag=defaultdict(list)
    for (_,m),x in groups.items():ag[m].append(np.mean(x,0))
    return np.mean([np.mean(x,0) for x in ag.values()],0).tolist()
out={}
for method,file in (("parent",R/"c_delta4/parent_development.json"),("delta4",R/"c_delta4/epoch_2_dev.json"),
                    ("inverse",R/"inv_v2_delta4_no_gate/epoch_2_dev.json")):
    rows=[e for e in read(file)["cells"] if e["mechanism"]=="flex"];out[method]={}
    for p in ("full","mixed","position_only"):
        for b in (16,64):
            sel=[r for r in rows if r["profile"]==p and r["budget"]==b]
            out[method][f"{p}/{b}"]={"episodes":len(sel),"model_count":len({r["model"] for r in sel}),"payload_unknown_true_unknown_mm":stats(sel)}
atomic(R/"selected_development_strata.json",out)
print(json.dumps(out["inverse"],indent=1))

