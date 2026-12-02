"""Runtime resolution of all 79 conditional E parameter ranges. No simulation."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from candidate_cases import ROOT, setup_candidate
from field_cases import models
from elastic_candidate import E_DESIGN


def candidate_ranges():
    stages={s["path"]:s for s in map(json.loads,(ROOT.parent/"geu_v5_1"/"stage_mass.jsonl").read_text(encoding="utf8").splitlines())}
    low_factor,high_factor=E_DESIGN["marginal_factor_bounds"]
    levels=E_DESIGN["reference_angle_rad_by_stiffness"]
    for group,model in models():
        path=group["path"]
        row=dict(model=model["label"],asset=path,asset_sha256=model["asset_sha256"],fk=group["signature"],
                 status="BLOCKED",scope="numeric conditional scale only; synthetic tool and unqualified load envelope",
                 full_physical_gate="BLOCKED",rating_origin="",scalar_payload_kg="",T_bound_Nm="",reason="")
        for level in levels:
            for name in ("lower","center","upper"):
                row[f"{level}_K_{name}_Nm_per_rad"]=""
        try:
            case = setup_candidate(model,group,stages[path],0)
        except ValueError as e:
            row["reason"]=str(e)
        else:
            row.update(status="PASS",rating_origin=("snapshot" if model.get("historical_reference_payload_kg") is not None
                                                   else "exact-model supplemental manufacturer scalar"),
                       scalar_payload_kg=case.rating,T_bound_Nm=json.dumps(case.bound.tolist()))
            for level,delta in levels.items():
                center=case.bound/delta
                for name, factor in (("lower",low_factor),("center",1.),("upper",high_factor)):
                    row[f"{level}_K_{name}_Nm_per_rad"]=json.dumps((factor*center).tolist())
        yield row


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    args=p.parse_args()
    rows=list(candidate_ranges())
    with args.output.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)

