"""Bounded v5 numerical acceptance. No production dispatcher or engine launch."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from asset_catalog import compile_chain, read_snapshot
from geu_v5.fields import basis, normalize_coefficients, overlap, subspace, weighted_load_average
from geu_v5.physics import chain_frames, chart_exp, chart_log, gravity_torques, labels_from_states, solve_static
from geu_v5.mass import aggregate_mass, flange_point, inspect_mass, require_complete_mass
from geu_v5.repeats import repetition_order
from geu_v5.sampling import generate, QUOTAS
from geu_v5.tasks import BUDGETS, configuration_groups, coverage, nested_order, select_special, split_groups

FIXTURES = ("UR5e", "M-710iC/50", "R-2000iC/165F")
SCALES = np.array([.02, .02, .02, 1e-5, 1e-5, 1e-5])
LOADS = np.array([0, .1, .25, .5, .25, .25])
LOAD_COM = np.array([[0, 0, .05]]*4 + [[.025, 0, .05], [0, .025, .07]])
GRAVITY = np.array([0,0,-9.81])
MODES = ("finite",) * 6
TOOL_FIXTURE_KG = .25
TOOL_FIXTURE_COM_M = np.array([.01, -.01, .035])
# Published scalar screening limits, not a production tool/envelope qualification.
LOAD_SCREEN = {
    "UR5e": (5.,.35,None),
    "M-710iC/50": (50.,None,[206.,206.,127.]),
    "R-2000iC/165F": (165.,None,[940.,940.,490.]),
}


def setup(model, stage):
    chain = compile_chain(model)
    rows, terms = inspect_mass(model,stage)
    masses,centers = require_complete_mass(rows,terms)
    limits = np.deg2rad(np.array(model["audit"]["limits"],float))
    assert np.isfinite(limits).all()
    rating = float(model["historical_reference_payload_kg"])
    reach = max(.2,np.linalg.norm(chain["zero_flange"][:3,3]),np.linalg.norm(chain["origins"],axis=1).max())
    stiffness = 500 * masses.sum() * 9.81 * reach * np.array([1,.95,1,.8,.75,.65])
    return chain, limits, masses, centers, rating, stiffness


def perturb(chain, parameters):
    before = chain["before"].copy()
    for i in range(6):
        local_axis = chain["axes"][i]
        plane = np.eye(3)[:,local_axis==0]
        delta = np.r_[.1*plane@parameters[4*i:4*i+2], .0001*plane@parameters[4*i+2:4*i+4]]
        before[i] = before[i] @ chart_exp(delta)
    tool = chart_exp(parameters[24:]*[.1,.1,.1,.0001,.0001,.0001])
    return before,tool


def rigid(q,c,before,base=None):
    return chain_frames(q,before,c["axes"],c["after"],base)[0][...,-1,:,:] @ c["flange"]


def deform(q,c,before,mass,com,rating,stiffness,base=None,check_stability=False,
           load_fractions=LOADS, load_centers=LOAD_COM, gravity=GRAVITY):
    target=np.broadcast_to(q[:,None,:],(len(q),len(load_fractions),6))

    def read(angle):
        body,axes,origins=chain_frames(angle,before,c["axes"],c["after"],base)
        flange=body[...,-1,:,:]@c["flange"]
        return flange, gravity_torques(body,axes,origins,mass,com,flange,load_fractions*rating,load_centers,gravity)
    d, solver=solve_static(lambda d:read(target+d)[1],np.diag(stiffness),target.shape,
                           check_stability=check_stability)
    return read(target+d)[0], d, solver


def load_screen(model, chain, angles, before, rating, base=None):
    rated, radius, limits = LOAD_SCREEN[model]
    b,a,o=chain_frames(angles,before,chain["axes"],chain["after"],base)
    flange=b[...,-1,:,:]@chain["flange"]
    payload=LOADS*rating
    total=payload+TOOL_FIXTURE_KG
    center=(payload[:,None]*LOAD_COM+TOOL_FIXTURE_KG*TOOL_FIXTURE_COM_M)/total[:,None]
    zeros=np.zeros(6)
    wrist=gravity_torques(b,a,o,zeros,np.zeros((6,3)),flange,total,center,GRAVITY)[...,3:]
    valid=np.broadcast_to((total<=rated) & (True if radius is None else np.linalg.norm(center,axis=-1)<=radius), wrist.shape[:-1])
    if limits is not None:
        valid=valid&(np.abs(wrist)<=np.asarray(limits)).all(axis=-1)
    return valid,dict(total_max_kg=float(np.max(total)),largest_combined_CoM_offset_m=float(np.max(np.linalg.norm(center,axis=-1))),
        wrist_abs_max_Nm=np.max(np.abs(wrist),axis=(0,1)).tolist(),published_wrist_limit_Nm=limits,
        published_capacity_kg=rated,tested_UR_cog_bound_m=radius)


def scaled_targets(u,limits):
    return limits[:,0]+(u+1)/2*(limits[:,1]-limits[:,0])


def sobol(n,pad,seed):
    return (2*qmc.Sobol(6,scramble=True,seed=seed).random_base2(n)-1)*(1-pad)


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
    c, limits, _, _, rating, stiffness = setup(m,stage)
    _,terms=inspect_mass(m,stage)
    tool=flange_point("numerical-fixture-tool",TOOL_FIXTURE_KG,TOOL_FIXTURE_COM_M,c["flange"])
    mass,com=aggregate_mass([*terms,tool])
    outputs = []
    for installation in range(4):
        streams = np.random.SeedSequence([50451,index,installation]).spawn(5)
        geometry_rng, elastic_rng, u_rng, robot_rng, sensor_rng = [np.random.default_rng(s) for s in streams]
        k=stiffness*np.exp(elastic_rng.normal(0,.1,6))
        before,tool=perturb(c,geometry_rng.normal(size=30))
        ground=chart_exp(np.r_[geometry_rng.normal(0,.15,3),geometry_rng.normal(0,5e-5,3)])
        bias=geometry_rng.normal(0,8e-5,6)
        def valid(q):
            if not len(q):
                return np.empty(0,dtype=bool)
            _,d0,_=deform(q,c,c["before"],mass,com,rating,k,check_stability=True)
            _,d1,_=deform(q+bias,c,before,mass,com,rating,k,ground,check_stability=True)
            def legal(angle):
                return ((angle>=limits[:,0])&(angle<=limits[:,1])).all(axis=(1,2))
            states=[(np.broadcast_to(q[:,None,:],d0.shape),c["before"],None),
                    (np.broadcast_to((q+bias)[:,None,:],d1.shape),before,ground),
                    (q[:,None,:]+d0,c["before"],None),(q[:,None,:]+bias+d1,before,ground)]
            passed=np.ones(len(q),dtype=bool)
            for angles,arm,base in states:
                qualified,_=load_screen(m["label"],c,angles,arm,rating,base)
                passed&=legal(angles)&qualified.all(axis=1)
            return passed

        def torque_score(q):
            b,a,o=chain_frames(q,c["before"],c["axes"],c["after"])
            flange=b[:,-1]@c["flange"]
            tau=gravity_torques(b[:,None],a[:,None],o[:,None],mass,com,flange[:,None],
                                LOADS*rating,LOAD_COM,GRAVITY)
            return np.max(np.abs(tau),axis=(1,2))

        seed=30611+31*index+installation
        sample=generate(c,limits,MODES,seed,valid,torque_score)
        if not sample.metrics["complete"]:
            outputs.append(dict(model=m["label"],index=installation,status="FAIL",configurations=len(sample.q),
                                observations=0,conditions=0,seed=seed,sampling=sample.metrics,support_checks=[],repeat_checks=[]))
            continue
        q=sample.q
        u=2*(q-limits[:,0])/(limits[:,1]-limits[:,0])-1
        t00=np.repeat(rigid(q,c,c["before"])[:,None],6,axis=1)
        t10=np.repeat((rigid(q+bias,c,before,ground)@tool)[:,None],6,axis=1)
        t01,d0,s0=deform(q,c,c["before"],mass,com,rating,k,check_stability=True)
        f11,d1,s1=deform(q+bias,c,before,mass,com,rating,k,ground,check_stability=True)
        t11=f11@tool
        physical_screen={}
        for label,angle,arm,base in (
            ("00",np.broadcast_to(q[:,None,:],d0.shape),c["before"],None),
            ("10",np.broadcast_to((q+bias)[:,None,:],d1.shape),before,ground),
            ("01",q[:,None,:]+d0,c["before"],None),("11",q[:,None,:]+bias+d1,before,ground)):
            screen,physical_screen[label]=load_screen(m["label"],c,angle,arm,rating,base)
            assert screen.all()
        for angle in (q[:,None,:]+d0,q[:,None,:]+bias+d1):
            if not np.all((angle>=limits[:,0])&(angle<=limits[:,1])):
                raise ValueError("Fixture solved beyond hard joint limits")
        v,g,e=labels_from_states(np.stack((t00,t10,t01,t11),axis=-3))
        structure_error=np.max(np.abs(g+e-v[...,3,:]+v[...,0,:]),axis=(0,1))
        assert structure_error[:3].max()<1e-8 and structure_error[3:].max()<1e-10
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
        groups,equiv,near=sample.groups,sample.equivalent,sample.near
        eligible={i:[(i,l,r) for l in range(6) for r in range(3)] for i in range(len(q))}
        folds=split_groups(groups,eligible,731+installation)
        fold_metrics=[]; repeat_metrics=[]
        for support_fold,query_fold in (folds,folds[::-1]):
            support_groups={k:groups[k] for k in support_fold}
            support_ids={i for k in support_fold for i in groups[k]}
            query_ids={i for k in query_fold for i in groups[k]}
            select_special("regular",support_ids,query_ids,equivalence=equiv,near=near,inverse_pairs=sample.pairs)
            rows=[row for i in support_ids for row in eligible[i]]
            fold=int(support_fold==folds[1])
            order=nested_order(support_groups,rows,731+installation)
            for budget in BUDGETS:
                prefix=order[:budget]
                assert len(prefix)==budget
                fold_metrics.append(dict(fold=fold,**coverage(prefix),
                                         count_by_load="|".join(str(sum(l==r[1] for r in prefix)) for l in range(6))))
            for r in (1,2,3):
                repeated=repetition_order(support_groups,rows,731+installation,r)
                for b in BUDGETS:
                    selected=repeated[:b]
                    assert len(selected)==b and len({x[:2] for x in selected})==(b+r-1)//r
                    assert not {x[0] for x in selected}&query_ids
                    repeat_metrics.append(dict(fold=fold,strategy=f"R{r}",**coverage(selected)))
        from hashlib import sha256
        q_hash=sha256(q.astype("<f8").tobytes()).hexdigest()
        observation_hash=sha256(y.astype("<f8").tobytes()).hexdigest()
        outputs.append(dict(model=m["label"],index=installation,status="PASS",seed=seed,configurations=len(q),
                            q_sha256=q_hash,observation_sha256=observation_hash,sampling=sample.metrics,
                            static_payload_screen=physical_screen,
                            conditions=int(g.shape[0]*g.shape[1]),
                            observations=int(np.prod(y.shape[:-1])),max_closure_mm=float(structure_error[:3].max()),
                            max_closure_rad=float(structure_error[3:].max()),pose_reconstruct_mm=float(delta[...,:3].max()),
                            pose_reconstruct_rad=float(delta[...,3:].max()),u_load_invariant=True,
                            elasticity_zero_load_nonzero=bool(np.max(np.abs(e[:,0]))>0),
                            stability_min=min(s0["scaled_tangent_min_eigenvalue"],s1["scaled_tangent_min_eigenvalue"]),
                            equilibrium_residual_max=max(s0["normalized_residual"],s1["normalized_residual"]),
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

