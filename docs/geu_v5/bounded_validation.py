"""Bounded v5 numerical acceptance. No production dispatcher or engine launch."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from asset_catalog import read_snapshot
from geu_v5.fields import basis, normalize_coefficients, overlap, subspace, weighted_load_average
from geu_v5.physics import chart_exp, chart_log
from geu_v5.installation import (FIXTURES, GRAVITY, LOADS, LOAD_COM, SCALES, MODES,
    TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M, deform, perturb, rigid, scaled_targets, setup, sobol,
    physical_cases, support_audit)

def comparatives(model,stage,draws=48):
    c,limits,mass,com,rating,stiffness=setup(model,stage)
    u_ref=sobol(7,.14,50)
    u_test=sobol(6,.18,697)
    perturbation=np.random.default_rng(916).normal(size=u_test.shape)
    perturbation *= .008/np.linalg.norm(perturbation,axis=1,keepdims=True)
    u=np.vstack([u_ref,u_test,u_test+perturbation])
    q=scaled_targets(u,limits)
    nominal_inv=np.linalg.inv(rigid(q,c,c["before"]))
    def values(parameters):
        before,tool=perturb(c,parameters[:30])
        flange,*_=deform(q,c,before,mass,com,rating,stiffness*np.exp(.2*parameters[30:]))
        total=chart_log(flange@tool@nominal_inv[:,None])/SCALES
        return total,chart_log(rigid(q,c,before)@tool@nominal_inv)/SCALES
    increments=np.eye(36)*1e-3
    dge=[]; dg=[]
    for h in increments:
        t1,g1=values(h)
        t0,g0=values(-h)
        dge.append((t1-t0)/2e-3)
        dg.append((g1-g0)/2e-3)
    ge=np.stack(dge,axis=-1)
    g=np.stack(dg,axis=-1)[...,:30]
    avg=weighted_load_average(ge,np.ones(6)/6)
    n=len(u_ref); k=len(u_test)
    # Map positional chart derivatives through the nominal TCP to Cartesian XYZ.
    xyz=rigid(q,c,c["before"])[...,:3,3]
    from geu_v5.physics import skew
    pos_map=np.concatenate((np.broadcast_to(np.eye(3),(len(q),3,3)),-1000*skew(xyz)),axis=-1)
    pos_map=pos_map*SCALES[None,None,:]/SCALES[None,:3,None]
    g_xyz=pos_map@g
    _,g_s,g_r,g_cond=subspace(g[:n].reshape(-1,30))
    _,gx_s,_,gx_cond=subspace(g_xyz[:n].reshape(-1,30))
    _,total_s,_,total_cond=subspace(ge[:n].reshape(-1,36))
    differenced=ge[:n,1:,:,30:]-ge[:n,:1,:,30:]
    _,load_s,_,_=subspace(differenced.reshape(-1,6))
    d=g[:n].reshape(-1,30)
    norm=np.linalg.norm(d,axis=0)
    col=d/np.maximum(norm,1e-30)
    maxcor=np.max(np.abs(col.T@col-np.diag(np.sum(col*col,axis=0))))
    rng=np.random.default_rng(11317)
    centers=rng.uniform(-.9,.9,(8,6))
    widths=np.linspace(.3,.6,8)[:,None]
    b=basis(u,MODES,centers,widths,constant=True)
    spectra={}
    for name in ("remove_constant_center","point_projection","coeff_projection"):
        spectra[name]=dict(ref_rms_ratio=[], holdout_rms_ratio=[], holdout_smoothness_ratio=[],
                           holdout_shape_change=[], ref_projected_energy_fraction=[])
    contaminated=[]
    centered=[]
    uncentered=[]
    ge_full,_,_,_=subspace(avg[:n].reshape(-1,36))
    centered_ge=(avg[:n]-avg[:n].mean(axis=0)).reshape(-1,36)
    ge_centered,_,_,_=subspace(centered_ge)
    u_left,_,_,_=subspace(b[:n]-b[:n].mean(axis=0))
    principal_cosines=np.linalg.svd(ge_centered.T@np.kron(u_left,np.eye(6)),compute_uv=False).clip(0,1)
    for _ in range(draws):
        coef=rng.normal(size=(b.shape[1],6))
        coef[25:-8]*=.35
        coef[-8:]*=.6
        raw=b@coef
        result=overlap(avg[:n],b[:n],coef,avg[n:],b[n:])
        contaminated.append(result["centered_energy_in_ge_fraction"])
        centered_ref=result["centered_reference"].ravel()
        centered.append(float(np.linalg.norm(ge_full.T@centered_ref)**2/np.linalg.norm(centered_ref)**2))
        uncentered.append(float(np.linalg.norm(ge_full.T@raw[:n].ravel())**2/np.linalg.norm(raw[:n])**2))
        fields=[
            (result["centered_reference"],result["centered_query"]),
            (result["point_reference"],result["point_query"]),
            (result["coefficient_reference"],result["coefficient_query"]),
        ]
        for (r,z),kv in zip(fields,spectra.values(),strict=True):
            baseline=raw if kv is spectra["remove_constant_center"] else np.vstack((fields[0][0],fields[0][1]))
            field=np.vstack([r,z])
            kv["ref_rms_ratio"].append(float(np.linalg.norm(r)/np.linalg.norm(baseline[:n])))
            kv["holdout_rms_ratio"].append(float(np.linalg.norm(z[:k])/np.linalg.norm(baseline[n:n+k])))
            kv["holdout_smoothness_ratio"].append(float(np.linalg.norm(z[k:]-z[:k])/np.linalg.norm(baseline[n+k:]-baseline[n:n+k])))
            kv["holdout_shape_change"].append(float(np.linalg.norm(z[:k]-baseline[n:n+k])/np.linalg.norm(baseline[n:n+k])))
            kv["ref_projected_energy_fraction"].append(float(np.linalg.norm(ge_centered.T@r.ravel())**2/np.linalg.norm(r)**2))
    stat=lambda x: {k:float(v) for k,v in zip(("p10","median","p90"),np.quantile(x,[.1,.5,.9]),strict=True)}
    return dict(model=model["label"],reference_configurations=n,independent_configurations=k,draws=draws,
                g_full_rank=len(g_s),g_cartesian_rank=len(gx_s),g_retained_condition=g_cond,
                g_cartesian_retained_condition=gx_cond,g_max_abs_parameter_cosine=float(maxcor),
                g_singular_values=g_s.tolist(),ge_rank=len(total_s),ge_retained_condition=total_cond,
                load_differenced_e_rank=len(load_s),centered_overlap=stat(contaminated),
                raw_vs_original_ge_overlap=stat(uncentered),largest_subspace_cosine=float(principal_cosines[0]),
                smallest_angle_deg=float(np.degrees(np.arccos(principal_cosines[0]))),
                centered_vs_original_ge_overlap=stat(centered),field_alternatives={x:{y:stat(z) for y,z in v.items()} for x,v in spectra.items()})


def pilot(m, index, stage):
    """Historic v5.1 observation model. v5.2 uses only the shared physical cases."""
    from hashlib import sha256
    outputs=[]
    for result in physical_cases(m,index,stage):
        if result["status"]!="PASS":
            outputs.append(result)
            continue
        installation=result["index"]
        sample,limits,t00,g,e=(result.pop(k) for k in ("sample","limits","nominal","g","e"))
        streams=np.random.SeedSequence([50451,index,installation]).spawn(5)
        u_rng,robot_rng,sensor_rng=[np.random.default_rng(s) for s in streams[2:]]
        q=sample.q
        u=2*(q-limits[:,0])/(limits[:,1]-limits[:,0])-1
        centers=u_rng.uniform(-.9,.9,(8,6))
        widths=u_rng.uniform(.3,.6,(8,6))
        reference=basis(sobol(10,0,1191),MODES,centers,widths)
        mean=reference.mean(axis=0)
        coefficients=u_rng.standard_normal((reference.shape[1],6))
        coefficients[24:-8]*=.35
        coefficients[-8:]*=.6
        coefficients=normalize_coefficients(reference-mean,coefficients,np.array([.25]*3+[.0002]*3))
        unknown=(basis(u,MODES,centers,widths)-mean)@coefficients
        field=np.broadcast_to(unknown[:,None,:],g.shape)
        assert np.array_equal(field,np.repeat(field[:,:1],6,axis=1))
        scale=(1+.10*np.cos(q[:,0,None])+.1*LOADS[None,:])[...,None,None]
        eps_r=robot_rng.standard_normal((400,6,3,6))*np.array([.018]*3+[1e-5]*3)*scale
        eps_s=sensor_rng.standard_normal(eps_r.shape)*np.array([.012]*3+[8e-6]*3)
        y=(g+e+field)[:,:,None]+eps_r+eps_s
        absolute=chart_exp(y)@t00[:,:,None]
        reconstructed=chart_log(absolute@np.linalg.inv(t00[:,:,None]))
        delta=np.abs(reconstructed-y)
        assert np.max(delta)<1e-8
        actual_xyz=absolute[...,:3,3]
        assert np.isfinite(actual_xyz).all()
        fold_metrics,repeat_metrics=support_audit(sample,installation)
        outputs.append(dict(result,q_sha256=sha256(q.astype("<f8").tobytes()).hexdigest(),
                            observation_sha256=sha256(y.astype("<f8").tobytes()).hexdigest(),
                            observations=int(np.prod(y.shape[:-1])),pose_reconstruct_mm=float(delta[..., :3].max()),
                            pose_reconstruct_rad=float(delta[...,3:].max()),u_load_invariant=True,
                            numeric_observation_bytes=y.nbytes,support_checks=fold_metrics,repeat_checks=repeat_metrics))
    return outputs


def main():
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path,nargs="?",default=Path("evidence/usd_snapshot.json.gz"))
    p.add_argument("output",type=Path)
    p.add_argument("--stage",required=True,type=Path)
    args=p.parse_args()
    if args.output.resolve()==(Path(__file__).parent/"evidence/bounded_validation.json").resolve():
        p.error("Use a new v5.1 output path; the v5 evidence is immutable")
    authored={x["path"]:x for x in map(json.loads,args.stage.read_text(encoding="utf8").splitlines())}
    library=read_snapshot(args.snapshot)["models"]
    picked=[]
    for tag in FIXTURES:
        brand,name=(tag.split(":",1) if ":" in tag else (None,tag))
        m,=[r for r in library if r["label"]==name and (brand is None or r["brand"]==brand)]
        picked.append(m)
    records=[]
    for i,m in enumerate(picked):
        stage=authored.get(m["path"],{})
        if "bodies" not in stage:
            records.append(dict(model=m["label"],status="BLOCKED",reason=stage.get("error","missing stage evidence"),
                                conditions=0,observations=0,support_checks=[],repeat_checks=[]))
            continue
        records.extend(pilot(m,i,stage))
    support_rows=[dict(model=r["model"], index=r["index"],**s)
                  for r in records for s in r.pop("support_checks")]
    repeat_rows=[dict(model=r["model"], index=r["index"],**s)
                 for r in records for s in r.pop("repeat_checks")]
    for file,rows in (("bounded_support_metrics.csv",support_rows),("repeat_support_fixture.csv",repeat_rows)):
        if rows:
            with (args.output.parent/file).open("w",encoding="utf8",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    projection=[comparatives(m,authored[m["path"]]) for m in picked if "bodies" in authored.get(m["path"],{})]
    docket=dict(scope="Bounded analytic simulation using USD mass/CoM and synthetic stiffness/noise fixtures.",
                physical_qualification=False,collision_verified=False,installations=records,projection=projection,
                support_budget_rows=len(support_rows),
                conditions=sum(r["conditions"] for r in records),observations=sum(r["observations"] for r in records))
    args.output.write_text(json.dumps(docket,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    for x in projection:
        print(x["model"],x["g_full_rank"],x["g_cartesian_rank"],x["ge_rank"],x["centered_overlap"]["median"],
              [(k,round(y["holdout_shape_change"]["median"],4),round(y["holdout_smoothness_ratio"]["median"],4)) for k,y in x["field_alternatives"].items()])
    print(f"Verified {docket['observations']} bounded fixture observations.")


if __name__=="__main__":
    main()

