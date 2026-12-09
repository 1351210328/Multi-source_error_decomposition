"""Cartesian endpoint displacement and gravity-scale diagnostics on the paired design."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from candidate_cases import ROOT, ge_case, realization, setup_candidate
from field_cases import FIXTURES, digest, models
from geu_v5.installation import MODES
from observations import compose
from parameter_sensitivity import IDX, MID, SCENARIOS, norms, write


def run(cache, output):
    reference = json.loads(gzip.decompress((ROOT.parent/"geu_v5_2/bounded_metrics.json.gz").read_bytes()))
    hashes = {(r["model"],r["index"]):r["q_sha256"] for r in reference["installations"]}
    stages = {r["path"]:r for r in map(json.loads,(ROOT.parent/"geu_v5_1/stage_mass.jsonl").read_text().splitlines())}
    entries = models()
    rows = []
    for index,name in enumerate(FIXTURES):
        (group,model), = [x for x in entries if x[1]["label"]==name]
        for slot in range(4):
            case = setup_candidate(model,group,stages[group["path"]],slot)
            with np.load(cache/f"grid_{index}_{slot}.npz") as data:
                q = data["q"]
            if digest(q)!=hashes[(name,slot)]:
                raise ValueError("Grid does not match frozen configuration hash")
            fields,solved = {},{}
            for scope,scene in [("sample",s) for s in SCENARIOS]+[("full",MID)]:
                gl,el,rl,length,corr = scene
                ids = slice(None) if scope=="full" else IDX
                if (scope,gl,el) not in solved:
                    solved[scope,gl,el] = ge_case(case,q[ids],gl,el,endpoint_audit=True)
                if (rl,length,corr) not in fields:
                    fields[rl,length,corr] = realization(case,q,MODES,rl,length,corr)
                t00,g,e,details = solved[scope,gl,el]
                _,pose = compose(t00,g,e,fields[rl,length,corr][ids])
                p00,p10,p01,p11 = np.moveaxis(details["position_states_m"],-2,0)*1000
                obs = 1000*pose[...,:3,3]
                direct_g = .5*((p10-p00)+(p11-p01))
                direct_e = .5*((p01-p00)+(p11-p10))
                direct_r = obs-p11[:,:,None,:]
                total = obs-p00[:,:,None,:]
                closure = np.max(np.abs(total-((direct_g+direct_e)[:,:,None,:]+direct_r)))
                ratio = details["perturbed_bound_nm"]/case.bound
                status = "PASS" if (details["status"]=="PASS" and closure < 1e-8 and
                                     details["nominal_peak_utilization"]<=1+1e-8 and
                                     details["perturbed_peak_utilization"]<=1+1e-8) else "FAIL"
                row = dict(model=name,slot=slot,scope=scope,g=gl,e=el,r=rl,length=length,
                           correlation=corr,configurations=len(q[ids]),status=status,
                           perturbed_to_nominal_bound_min=ratio.min(),perturbed_to_nominal_bound_max=ratio.max(),
                           nominal_peak_Kd_over_bound=details["nominal_peak_utilization"],
                           perturbed_peak_Kd_over_perturbed_bound=details["perturbed_peak_utilization"],
                           endpoint_closure_mm=closure)
                for key,x in (("geometric_shapley",direct_g),("elastic_shapley",direct_e),
                              ("incremental_repeat",direct_r),("observed_total",total)):
                    for stat,value in norms(x).items():
                        row[key+"_"+stat+"_mm"] = value
                rows.append(row)
    write(output/"endpoint_bound_audit.csv",rows)
    if any(r["status"]!="PASS" for r in rows):
        raise ValueError("Supplemental endpoint or gravity-bound test failed")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    run(args.cache,args.output)


