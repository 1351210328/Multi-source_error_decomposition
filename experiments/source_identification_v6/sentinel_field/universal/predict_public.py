"""Public-input offline research branch. The installed production checkpoint is never modified."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
H=Path(__file__).resolve().parent
ROOT=H.parents[3];sys.path.insert(0,str(ROOT))
from experiments.fixed_tolerance_v5.predict_world import load_predictor,world
from experiments.source_identification_v6.sentinel_field.universal.generic_gate import proposal,support_context


def run(predictor,public):
    normalized=world.world_inputs(public)
    data=world.interface.prepare(normalized)
    result=predictor.predict(normalized)
    mask,updated=proposal(data,support_context(data))
    for i,new in zip(np.flatnonzero(mask),updated):
        row=result["query"][int(i)]
        u=row["contributions"]["unknown"]
        old=np.asarray(u["position_mean_mm"])
        row["total"]["position_mean_mm"]=(np.asarray(row["total"]["position_mean_mm"])+(new-old)).tolist()
        u["position_mean_mm"]=new.tolist()
    result["output_frame"]="world"
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path)
    a=p.parse_args();doc=json.loads(a.input.read_bytes());result=run(load_predictor(),doc.get("inputs",doc))
    blob=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
    if a.output:
        with a.output.open("x",encoding="utf8") as f:f.write(blob)
    else:sys.stdout.write(blob)
