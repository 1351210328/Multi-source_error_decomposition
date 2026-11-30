"""Rebuild G/E tangents, inspect null directions, construct U overlap witnesses."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys

V5=Path(__file__).resolve().parents[1]/"geu_v5"
sys.path.insert(0,str(V5))
import numpy as np
from scipy.spatial.transform import Rotation
from asset_catalog import read_snapshot
from bounded_validation import (FIXTURES, GRAVITY, LOADS, LOAD_COM, SCALES, MODES,
    deform, perturb, rigid, scaled_targets, setup, sobol, TOOL_FIXTURE_KG, TOOL_FIXTURE_COM_M)
from geu_v5.fields import basis, subspace
from geu_v5.mass import aggregate_mass, flange_point, inspect_mass
from geu_v5.physics import chart_exp, chart_log, labels_from_states, pose, skew
from geu_v5.tasks import BUDGETS

LIMITS=(1e-5,1e-7,1e-9)
PARAMETERS=[f"J{i+1}_{p}" for i in range(6) for p in ("origin_1","origin_2","tilt_1","tilt_2")]+[
    f"home_{p}" for p in ("x","y","z","rx","ry","rz")]+[f"logK_{i+1}" for i in range(6)]
GEO_STEP=.001


def matrix_stats(j, cols, retain_vectors=True):
    _,s,v=np.linalg.svd(j,full_matrices=False)
    r=[int(sum(s>t*s[0])) if s[0] else 0 for t in LIMITS]
    null_dim=j.shape[1]-r[1]
    return dict(shape=list(j.shape),ranks=dict(zip(map(str,LIMITS),r)),condition=float(s[0]/s[r[1]-1]) if r[1] else None,
                singular_values=s.tolist(),columns=cols,nullity=null_dim,
                near_right_vectors=[dict(value=float(a),direction=b.tolist()) for a,b in zip(s[-max(null_dim,2):],v[-max(null_dim,2):])]
                if retain_vectors else [])


def system(m,stage,u,mode="reference",derivatives=True):
    c,limits,_,_,rating,k=setup(m,stage)
    _,terms=inspect_mass(m,stage)
    mass,com=aggregate_mass([*terms,flange_point("fixture",TOOL_FIXTURE_KG,TOOL_FIXTURE_COM_M,c["flange"])])
    q=scaled_targets(u,limits)
    ls=LOAD_COM.copy()
    base=None
    if mode in ("eccentric","tilted"):
        ls=LOAD_COM+np.array([[.035,-.025,0],[.025,.047,0],[.031,.04,0],[.055,.02,0],
                              [-.04,.045,.018],[.07,-.04,.02]])
    if mode=="tilted":
        base=pose(np.zeros(3),Rotation.from_euler("xy",[25,-17],degrees=True).as_matrix())
    t0=rigid(q,c,c["before"],base)
    inv=np.linalg.inv(t0)
    deform_args=dict(load_fractions=LOADS,load_centers=ls,gravity=GRAVITY)

    def response(theta, components=False):
        before,tool=perturb(c,theta[:30])
        elastic=deform(q,c,before,mass,com,rating,k*np.exp(.2*theta[30:]),base,**deform_args)[0]@tool
        rigid_g=rigid(q,c,before,base)@tool
        total=chart_log(elastic@inv[:,None])/SCALES
        rigid_shift=chart_log(rigid_g@inv)/SCALES
        if not components:
            return total,rigid_shift
        n00=np.broadcast_to(t0[:,None],elastic.shape)
        n10=np.broadcast_to(rigid_g[:,None],elastic.shape)
        # State 01 includes the sampled E parameters, but the nominal G.
        n01=deform(q,c,c["before"],mass,com,rating,k*np.exp(.2*theta[30:]),base,**deform_args)[0]
        v,g,e=labels_from_states(np.stack([n00,n10,n01,elastic],axis=-3))
        return g,e,t0

    if not derivatives:
        return response
    total=[]; geo=[]
    for h in np.eye(36)*GEO_STEP:
        y1,g1=response(h)
        y0,g0=response(-h)
        total.append((y1-y0)/(2*GEO_STEP))
        geo.append((g1-g0)/(2*GEO_STEP))
    ge=np.stack(total,axis=-1)
    rigid_g=np.stack(geo,axis=-1)[...,:30]
    return ge,rigid_g,response,t0


def field_design(u):
    rng=np.random.default_rng(641)
    centers=rng.uniform(-.9,.9,(8,6)); widths=rng.uniform(.3,.6,(8,6))
    full=basis(sobol(10,0,1191),MODES,centers,widths)
    mean=full.mean(axis=0)
    return basis(u,MODES,centers,widths)-mean, full-mean, rng


def overlap_stats(ge,rigid_g,b, rng):
    n,l,f,_=ge.shape
    lift=np.broadcast_to(b[:,None,:],(n,l,b.shape[1])).reshape(n*l,-1)
    qu,*_=subspace(lift,1e-7)
    u_left=np.kron(qu,np.eye(f))
    draws=rng.normal(size=(b.shape[1],f,48))
    draws[24:-8]*=.35; draws[-8:]*=.60
    fields=np.einsum("ik,kjr->ijr",lift,draws).reshape(n*l*f,48)
    report={}
    for name,j in (("G",np.broadcast_to(rigid_g[:,None],(n,l,f,30))),
                   ("E",ge[...,30:]),("GE",ge)):
        q,*_=subspace(j.reshape(n*l*f,-1),1e-7)
        cos=np.linalg.svd(q.T@u_left,compute_uv=False).clip(0,1)
        values=np.sum((q.T@fields)**2,axis=0)/np.sum(fields**2,axis=0)
        report[name]=dict(max_cosine=float(cos[0]),principal_angles_deg=np.degrees(np.arccos(cos)).tolist(),
                           projected_energy_p10_p50_p90=np.quantile(values,[.1,.5,.9]).tolist())
    return report


def counterexample(ge,b,br,response,holdout_response,holdout_basis):
    n,l,_,_=ge.shape
    full=ge.reshape(-1,36)
    left,s,right,_=subspace(full,1e-7)
    lift=np.broadcast_to(b[:,None,:],(n,l,b.shape[1])).reshape(n*l,-1)
    u_left=np.kron(subspace(lift)[0],np.eye(6))
    a,_,_=np.linalg.svd(left.T@u_left,full_matrices=False)
    direction=(right.T/s)@a[:,0]
    direction/=np.linalg.norm(direction)
    effect=(full@direction).reshape(n,l,6)
    coef=np.linalg.lstsq(b,effect.mean(axis=1),rcond=1e-7)[0]
    goal=np.array([.25]*3+[.0002]*3)/SCALES
    half_rms=np.sqrt(np.mean((br@coef/2)**2,axis=0))
    alpha=float(min(.5,np.min(goal*.4/np.maximum(half_rms,1e-30))))
    d=alpha*coef/2
    rng=np.random.default_rng(739)
    common=rng.normal(size=d.shape)
    for j in range(6):
        dr=br@d[:,j]
        r=br@common[:,j]
        den=dr@dr
        if den>1e-16:
            common[:,j]-=d[:,j]*(r@dr)/den
        room=goal[j]**2-np.mean(dr**2)
        common[:,j]*=np.sqrt(room/np.mean((br@common[:,j])**2))
    c0,c1=common+d,common-d
    rms=lambda z: np.sqrt(np.mean(z*z,axis=tuple(range(z.ndim-1)))).tolist()
    def compare(run,design):
        g0,e0,t0=run(-alpha*direction/2,True)
        g1,e1,_=run(alpha*direction/2,True)
        u0=(design@c0*SCALES)[:,None];u1=(design@c1*SCALES)[:,None]
        y0=g0+e0+u0; y1=g1+e1+u1
        actual=chart_log((chart_exp(y1)@t0[:,None])@np.linalg.inv(chart_exp(y0)@t0[:,None]))
        return dict(rms_g=rms(g1-g0),rms_e=rms(e1-e0),rms_u=rms(u1-u0),rms_total_chart=rms(y1-y0),
            rms_actual_se3=rms(actual),weighted_source_norms=[float(np.linalg.norm(z/SCALES))
            for z in (g1-g0,e1-e0,u1-u0)],weighted_total_norm=float(np.linalg.norm(actual/SCALES)))
    return dict(delta_parameters=(alpha*direction).tolist(), labels=PARAMETERS, reference_rms_each=[
         (np.sqrt(np.mean((br@c)**2,axis=0))*SCALES).tolist() for c in (c0,c1)],
         u_delta_coefficients=((c1-c0)*SCALES).tolist(), **compare(response,b),
         holdout=compare(holdout_response,holdout_basis),
         production_constraints="BLOCKED: calibrated limits are unavailable")


def analyze(m,stage):
    u=sobol(7,.12,9103)
    b,br,rng=field_design(u)
    u_hold=sobol(5,.22,13071)
    b_hold,_,_=field_design(u_hold)
    result={}
    for scenario in ("reference","eccentric","tilted"):
        ge,g,response,t0=system(m,stage,u,scenario)
        h=ge.reshape(-1,36)
        ed=(ge[:,1:,:,30:]-ge[:,:1,:,30:]).reshape(-1,6)
        rec=dict(G=matrix_stats(g.reshape(-1,30),PARAMETERS[:30]),E=matrix_stats(h[:,30:],PARAMETERS[30:]),
                 GE=matrix_stats(h,PARAMETERS),E_load_difference=matrix_stats(ed,PARAMETERS[30:]))
        rec["max_E_column_norms"]=np.linalg.norm(h[:,30:],axis=0).tolist()
        rec["overlap"]=overlap_stats(ge,g,b,rng)
        # Six/wider support first covers distinct q; additional rows cover loads.
        if scenario=="reference":
            q,load=np.array([(i,(i+j)%6) for j in range(6) for i in range(len(u))]).T
            all_ge=ge[q,load]
            xyz=t0[q,:3,3]
            pos=np.concatenate([np.broadcast_to(np.eye(3),(len(xyz),3,3)),-1000*skew(xyz)],axis=-1)
            pos=pos*SCALES[None,None,:]/SCALES[None,:3,None]
            rec["budgets"]=[]
            for budget in BUDGETS:
                unique, inverse=np.unique(q[:budget],return_inverse=True)
                left_u,us,_,_=subspace(b[unique],1e-7)
                u_design=left_u[inverse]
                ident=np.broadcast_to(np.eye(6),(budget,6,6))
                spaces={
                    "pose":subspace(np.einsum("ik,ijd->ijkd",u_design,ident).reshape(budget*6,-1))[0],
                    "xyz":subspace(np.einsum("ik,ijd->ijkd",u_design,pos[:budget]).reshape(budget*3,-1))[0]}
                for labels, mtx in (("pose",all_ge),("xyz",pos@all_ge),
                                    ("pose_known_G",all_ge[...,30:]),("pose_known_E",all_ge[...,:30])):
                    rows=mtx[:budget].reshape(-1,mtx.shape[-1])
                    ms=matrix_stats(rows,
                         PARAMETERS if mtx.shape[-1]==36 else PARAMETERS[30:] if mtx.shape[-1]==6 else PARAMETERS[:30],False)
                    left,_,_,_=subspace(rows)
                    uq=spaces["xyz" if labels=="xyz" else "pose"]
                    cs=np.linalg.svd(left.T@uq,compute_uv=False).clip(0,1)
                    rec["budgets"].append(dict(budget=budget,available=labels,**ms,U_rank=uq.shape[1],
                      U_response_principal_cosines=cs.tolist(),U_response_mean_squared_cosine=float(np.mean(cs**2))))
            rec["counterexample"]=counterexample(ge,b,br,response,system(m,stage,u_hold,derivatives=False),b_hold)
        result[scenario]=rec
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path);p.add_argument("stage",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args()
    stages={s["path"]:s for s in map(json.loads,args.stage.read_text(encoding="utf8").splitlines())}
    data={}
    for m in read_snapshot(args.snapshot)["models"]:
        if m["label"] in FIXTURES:
            s=stages[m["path"]]
            if "error" in s:
                data[m["label"]]=dict(status="BLOCKED",reason=s["error"])
                continue
            data[m["label"]]=analyze(m,s)
            for mode,v in data[m["label"]].items():
                print(m["label"],mode,v["GE"]["ranks"],v["E_load_difference"]["ranks"],flush=True)
    out=dict(parameters=PARAMETERS,relative_thresholds=LIMITS,scales_mm_rad=SCALES.tolist(),reference_q=128,
             centered_U_reference=1024,weighting="uniform q and load; whiten by numeric fixture channel scale",
             tool_mass_fixture_kg=TOOL_FIXTURE_KG,linearization="zero G and log(K) increments; separate configured base and load cases",
             parameter_scales="axis translation .1 mm, axis tilt .0001 rad, home .1 mm/.0001 rad, log stiffness .2",
             models=data)
    (args.out/"identifiability_detail.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    rows=[]
    for model,modes in data.items():
        if "status" in modes:
            continue
        for mode,r in modes.items():
            for name in ("G","E","GE","E_load_difference"):
                v=r[name]; o=r["overlap"].get(name,{})
                rows.append(dict(model=model,scenario=mode,matrix=name,rows=v["shape"][0],columns=v["shape"][1],
                                 rank=v["ranks"]["1e-07"],condition=v["condition"],singular=json.dumps(v["singular_values"]),
                                 max_cos=o.get("max_cosine"),angles_deg=json.dumps(o.get("principal_angles_deg")),
                                 overlap_p10_p50_p90=json.dumps(o.get("projected_energy_p10_p50_p90"))))
    if rows:
        with (args.out/"identifiability_metrics.csv").open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()

