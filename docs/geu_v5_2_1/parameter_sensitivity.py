"""Reproduce the preregistered bounded factorial audit. No production writer."""
import argparse
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from candidate_cases import (ROOT, LEVELS, bounded_observations, ge_case, realization,
                             setup_candidate)
from field_cases import FIXTURES, digest, models
from geu_v5.installation import MODES, LOAD_COM, TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M
from geu_v5.mass import aggregate_mass, inspect_mass, require_complete_mass, flange_point
from asset_catalog import compile_chain
from elastic_candidate import torque_components
from geu_v5.tasks import configuration_groups, split_groups, nested_order
from random_field import coordinates, kernel_matrix
from r_candidate import candidate_field

STRATA = ("global","local","boundary","high_torque","inverse")
START = (0,200,300,325,350,400)
PER = (20,10,3,2,5)
STRATUM = np.repeat(STRATA, np.diff(START))
IDX = np.concatenate([np.linspace(a,b-1,n,dtype=int) for a,b,n in zip(START,START[1:],PER)])
MID = ("mid","mid","mid","mid","independent")
SCENARIOS = [(*abc,"mid","independent") for abc in itertools.product(LEVELS,repeat=3)]
SCENARIOS += [("mid","mid","mid",length,"independent") for length in ("low","high")]
SCENARIOS.append(("mid","mid","mid","mid","common"))
PARTS = ("G","E","R","GE","GR","ER","GER")


def write(path, rows):
    with path.open("w",newline="",encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def norms(x):
    a = np.linalg.norm(x,axis=-1)
    return dict(rms=float(np.sqrt(np.mean(a*a))), **dict(zip(("p50","p90","p95","p99"),
                 np.percentile(a,[50,90,95,99]))), maximum=float(a.max()))


def moments(g,e,r):
    shape = (len(g),6,3,6)
    return np.broadcast_to(g[:,:,None,:],shape),np.broadcast_to(e[:,:,None,:],shape),np.broadcast_to(r[:,None,:,:],shape)


def summarize(output, balance, key, source):
    for cut,unit in ((slice(0,3),"mm"),(slice(3,6),"rad")):
        cols = {k:v[...,cut].reshape(-1,3) for k,v in zip("GER",source)}
        energy = {k:np.mean(np.sum(v*v,axis=1)) for k,v in cols.items()}
        denom = sum(energy.values())
        total = sum(cols.values())
        row = {**key,"unit":unit, **{"share_"+k:v/denom for k,v in energy.items()}}
        for a,b in itertools.combinations("GER",2):
            va,vb = cols[a],cols[b]
            aa,bb = va-va.mean(axis=0),vb-vb.mean(axis=0)
            row["corr_"+a+b] = np.sum(aa*bb)/np.sqrt(np.sum(aa*aa)*np.sum(bb*bb))
            row["cross2_"+a+b] = 2*np.sum(va*vb)/len(va)/denom
        row["total_energy_ratio"] = np.mean(np.sum(total*total,axis=1))/denom
        balance.append(row)
        for name in PARTS:
            x = sum(cols[k] for k in name)
            output.append({**key,"source":name,"unit":unit,"chart_values":len(x),**norms(x)})


def interpolation(q, limits, pairs, slot):
    groups,_,_ = configuration_groups(q, MODES, np.diff(limits, axis=1).ravel(),
                                     {frozenset(p) for p in pairs})
    rows = {i:[(i,l,0) for l in range(6)] for i in range(len(q))}
    fold, other = split_groups(groups,rows,731+slot)
    subset = {k:groups[k] for k in fold}
    order = nested_order(subset,[r for ids in subset.values() for i in ids for r in rows[i]],731+slot)
    query = sorted(i for k in other for i in groups[k])
    for length in LEVELS:
        spec = candidate_field("mid",length,"independent")
        kernel = kernel_matrix(coordinates(q,limits,MODES),MODES,spec)
        for budget in (8,32,128,512):
            ids = sorted(set(x[0] for x in order[:budget]))
            cross = kernel[np.ix_(ids,query)]
            sol = cho_solve(cho_factor(kernel[np.ix_(ids,ids)]),cross)
            v = 1. - np.sum(cross*sol,axis=0)
            if v.min() < -1e-10 or v.max() > 1+1e-10:
                raise ArithmeticError("Conditional variance outside [0,1]")
            yield dict(length=length,budget=budget,unique_support=len(ids),queries=len(query),
                       conditional_variance_mean=v.mean(),conditional_variance_p90=np.percentile(v,90))


def main(cache,output,candidate_cache):
    ref = json.loads(gzip.decompress((ROOT.parent/"geu_v5_2/bounded_metrics.json.gz").read_bytes()))
    hashes = {(r["model"],r["index"]):r["q_sha256"] for r in ref["installations"]}
    stages = {s["path"]:s for s in map(json.loads,(ROOT.parent/"geu_v5_1/stage_mass.jsonl").read_text().splitlines())}
    all_models = models()
    precheck = []
    for group,model in all_models:
        limits = np.asarray(model["audit"]["limits"],float)
        window_ok = np.isfinite(limits).all() and np.all(limits[:,1]>limits[:,0])
        row = dict(signature=group["signature"],model=model["label"],stage_sha=stages[group["path"]]["source_sha256"],
                   candidate_moment_scale="BLOCKED",nominal_joint_window="PASS" if window_ok else "BLOCKED",
                   self_plus_test_tool_ceiling_nm="",additional_ceiling_nm_per_kg="",bound_nm="",
                   mid_K_min_Nm_per_rad="",mid_K_max_Nm_per_rad="",reason="")
        try:
            chain = compile_chain(model)
            mass_rows,terms = inspect_mass(model,stages[group["path"]])
            require_complete_mass(mass_rows,terms)
            tool = flange_point("bounded-fixed-tool",TOOL_FIXTURE_KG,TOOL_FIXTURE_COM_M,chain["flange"])
            mass,com = aggregate_mass([*terms,tool])
            base,increment = torque_components(chain,mass,com,np.linalg.norm(LOAD_COM,axis=1).max())
            row.update(self_plus_test_tool_ceiling_nm=json.dumps(base.tolist()),
                       additional_ceiling_nm_per_kg=json.dumps(increment.tolist()))
            case = setup_candidate(model,group,stages[group["path"]],0,historical_payload_only=True)
            row.update(candidate_moment_scale="PASS",bound_nm=json.dumps(case.bound.tolist()),
                       mid_K_min_Nm_per_rad=json.dumps((case.bound/.001/1.4).tolist()),
                       mid_K_max_Nm_per_rad=json.dumps((case.bound/.001*1.4).tolist()))
        except (TypeError,ValueError) as exc:
            row["reason"] = str(exc)
        precheck.append(row)
    write(output/"elastic_precheck_79.csv",precheck)
    summaries,balance,stratified,solvers,axes,interp,receipts = [],[],[],[],[],[],[]
    for index,name in enumerate(FIXTURES):
        (group,model), = [x for x in all_models if x[1]["label"]==name]
        by_scenario = {s:[] for s in SCENARIOS}
        for slot in range(4):
            case = setup_candidate(model,group,stages[group["path"]],slot)
            grid = np.load(cache/f"grid_{index}_{slot}.npz")
            q = grid["q"]
            if digest(q)!=hashes[(name,slot)]:
                raise ValueError("Unverified configuration grid")
            for stats in interpolation(q,case.limits,grid["pairs"],slot):
                interp.append(dict(model=name,slot=slot,**stats))
            truth, full = bounded_observations(case,q,MODES)
            receipts.append(dict(model=name,signature=group["signature"],slot=slot,configuration_sha256=digest(q),
                g_e_seed_root=10521,r_seed_root=10522,configurations=len(q),conditions=len(q)*6,
                observations=len(q)*6*3,**{source+"_f64le_sha256":digest(values) for source,values in truth.items()}))
            if candidate_cache:
                candidate_cache.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(candidate_cache/f"candidate_{index}_{slot}.npz",
                                    g=truth["G"],e=truth["E"],r=truth["R"],q_sha256=digest(q))
            def record(tag, glev,elev,stats):
                solvers.append(dict(model=name,slot=slot,scope=tag,g=glev,e=elev,
                    configurations=400 if tag=="full" else 40,q400_sha256=digest(q),
                    **{k:json.dumps(v.tolist()) if isinstance(v,np.ndarray) else v for k,v in stats.items()
                       if k!="reconstruction_max_mm_or_rad"},
                    reconstruction_max_mm_or_rad=stats.get("reconstruction_max_mm_or_rad","")))
            record("full","mid","mid",full)
            fields,states = {},{}
            for gl,el,rl,length,corr in SCENARIOS:
                if (gl,el) not in states:
                    _,g,e,stats = ge_case(case,q[IDX],gl,el)
                    record("sample",gl,el,stats)
                    states[gl,el] = (g,e)
                if (rl,length,corr) not in fields:
                    fields[rl,length,corr] = realization(case,q,MODES,rl,length,corr)[IDX]
                g,e = states[gl,el]
                r = fields[rl,length,corr]
                by_scenario[(gl,el,rl,length,corr)].append(moments(g,e,r))
            ref_e = states["mid","mid"][1]
            for j in range(6):
                _,_,perturbed,stats = ge_case(case,q[IDX],compliance_axis=j)
                axes.append(dict(model=name,slot=slot,axis=j+1,status=stats["status"],
                   intervention="C_j x 1.10",delta_E_pos_rms_mm=norms((perturbed-ref_e)[...,:3])["rms"],
                   delta_E_rot_rms_rad=norms((perturbed-ref_e)[...,3:])["rms"],
                   baseline_max_abs_d_rad=full["dmax_per_joint_rad"][j],baseline_k_nm_rad=full["k_nm_rad"][j]))
            field = moments(truth["G"],truth["E"],truth["R"])
            cuts = [("all","all",slice(None),slice(None))]
            cuts += [("load",str(i),slice(None),i) for i in range(6)]
            cuts += [("stratum",s,STRATUM==s,slice(None)) for s in STRATA]
            for typ,lab,ix,il in cuts:
                for source in PARTS:
                    x = sum(field["GER".index(k)][ix,il] for k in source)
                    for offset,u in ((0,"mm"),(3,"rad")):
                        stratified.append(dict(model=name,slot=slot,group=typ,value=lab,source=source,unit=u,
                                              **norms(x[...,offset:offset+3])))
            print(name,slot,full["status"],flush=True)
        for scene,blocks in by_scenario.items():
            pool = [np.concatenate([x[s] for x in blocks]) for s in range(3)]
            key = dict(model=name,**dict(zip(("G_scale","E_stiffness","R_amplitude","R_length","R_corr"),scene)))
            summarize(summaries,balance,key,pool)
    for filename,rows in (("parameter_sensitivity_results",summaries),("balance_energy",balance),
                          ("sensitivity_mid_groups",stratified),("elastic_solver_metrics",solvers),
                          ("joint_compliance_interventions",axes),("r_interpolation_sensitivity",interp),
                          ("candidate_observation_hashes",receipts)):
        write(output/(filename+".csv"),rows)
    if any(r["status"]!="PASS" for r in solvers+axes):
        raise RuntimeError("One or more bounded design cases failed; see retained evidence")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--candidate-cache",type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    main(args.cache,args.output,args.candidate_cache)

