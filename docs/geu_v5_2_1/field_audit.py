"""Bounded statistical and Experiment A audit using the frozen v5.2 sampler."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve_triangular

from field_cases import ROOT, V52, FIXTURES, digest, models
from same_field import Installation
from observations import CATEGORIES, recover
from random_field import coordinates, factor, kernel_matrix, sample as historical_sample
from field_sampling import canonical_rows, sample
from r_candidate import candidate_field
from candidate_cases import ge_case, setup_candidate

LIMITS = json.loads((ROOT/"field_acceptance.json").read_text())
SEED = LIMITS["seed"]


def write_csv(where, rows):
    with where.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def modes_for(bounds):
    modes = []
    for lo,hi in bounds:
        if not np.isfinite([lo,hi]).all() or lo >= hi:
            modes.append("unresolved")
        elif hi-lo > 2*np.pi + np.deg2rad(1e-3):
            modes.append("multi_turn")
        else:
            modes.append("finite")
    return tuple(modes)


def direction_checks(name, sig, bounds, modes, corr):
    spec = candidate_field(correlation=corr)
    # Fixed displacements in physical work-window fractions, independent of ARD lengths.
    base = np.full(6, .21)
    deltas, names = [np.zeros(6)], ["origin"]
    for j in range(6):
        for h in (.04,.18,.45):
            move = np.eye(6)[j]*h
            deltas.append(move)
            names.append(f"J{j+1}/{h}")
    for axes in ([0,4],[1,3,5],list(range(6))):
        delta = np.zeros(6)
        delta[axes] = np.linspace(.10,.27,len(axes))
        deltas.append(delta)
        names.append("+".join(f"J{i+1}" for i in axes))
    deltas = np.array(deltas)
    u = base + deltas
    q = bounds[:,0]+u*np.ptp(bounds,axis=1)
    real_u = coordinates(q,bounds,modes)
    # Independent analytic distances directly from prescribed displacements.
    norms = np.linalg.norm((deltas[:,None]-deltas[None])/spec.length,axis=-1)
    arg = np.sqrt(3)*norms
    analytic = (1+arg)*np.exp(-arg)
    actual = kernel_matrix(real_u,modes,spec)
    covariance = np.asarray(spec.covariance)
    sd = np.sqrt(np.diag(covariance))
    d = LIMITS["independent_sweeps_per_probe_per_model"]
    r = sample(q,bounds,modes,spec,global_seed=SEED,representative=sig,slot=51,sweeps=d)
    x = (r/sd).transpose(1,0,2).reshape(d,-1)
    target = np.kron(analytic,covariance/np.outer(sd,sd))
    empcov = np.cov(x,rowvar=False)
    empcorr = np.corrcoef(x,rowvar=False)
    a,b = x[::2], x[1::2]
    cross = (a-a.mean(0)).T@(b-b.mean(0))/(len(a)-1)
    rows = []

    def record(kind,item,target_value,real_value,tolerance,unit):
        rows.append(dict(model=name,correlation_scenario=corr,kind=kind,item=item,
                         draws=d,target=target_value,observed=real_value,error=abs(real_value-target_value),
                         threshold=tolerance,unit=unit,status="PASS" if abs(real_value-target_value)<=tolerance else "FAIL"))

    record("analytic_kernel","all pairs max error",0.,abs(actual-analytic).max(),LIMITS["analytic_kernel_max_abs_error"],"1")
    for i in range(1,len(names)):
        for o in range(6):
            record("empirical_correlation",f"{names[i]}/{o}",analytic[0,i],empcorr[o,6*i+o],
                   LIMITS["correlation_max_abs_error"],"1")
    for i in range(6):
        for j in range(i,6):
            scale = sd[i]*sd[j]
            unit = "mm^2" if j < 3 else "rad^2" if i >= 3 else "mm*rad"
            record("output_covariance",f"{i}-{j}",covariance[i,j],empcov[i,j]*scale,
                   LIMITS["normalized_covariance_max_abs_error"]*scale,unit)
    record("all_pairs_all_outputs","normalized covariance max deviation",0.,abs(empcov-target).max(),
           LIMITS["normalized_covariance_max_abs_error"],"1")
    record("independent_sweeps","max standardized cross covariance",0.,abs(cross).max(),
           LIMITS["independent_sweep_cross_covariance_max_abs_error"],"1")
    record("mean","max standardized mean",0.,abs(x.mean(0)).max(),LIMITS["normalized_mean_max_abs"],"1")
    return rows


def periodic_checks():
    spec = candidate_field()
    rows = []
    eps = 1e-5
    for i in range(6):
        modes = tuple("periodic" if j==i else "finite" for j in range(6))
        q = np.zeros((4,6))
        q[:,i] = [-np.pi+eps,np.pi-eps,np.pi+eps, -np.pi+eps]
        bounds = np.tile([-np.pi,np.pi],(6,1))
        u = coordinates(q,bounds,modes)
        k = kernel_matrix(u,modes,spec)
        arg = np.sqrt(3)*abs(np.sin(eps))/(np.pi*spec.length[i])
        observed = sample(q,bounds,modes,spec,global_seed=SEED,representative="periodic-test",slot=i)
        rows.append(dict(axis=i+1,periodic_equivalent=np.array_equal(observed[0],observed[2]),
                         duplicate_bit_equal=np.array_equal(observed[0],observed[3]),
                         unique_of_4=len(np.unique(u,axis=0)),
                         seam_correlation=k[0,1],theory=(1+arg)*np.exp(-arg)))
    return rows


def periodic_stress():
    """Deliberately sample the half-decimal-tick edge in the historical key."""
    angles=np.random.default_rng(2).uniform(-np.pi,np.pi,100000)
    modes=("periodic",)+("finite",)*5
    bounds=np.tile([-np.pi,np.pi],(6,1))
    q=np.zeros((len(angles),6))
    q[:,0]=angles
    u=coordinates(q,bounds,modes)
    q[:,0]+=2*np.pi
    bad=np.flatnonzero(np.any(u!=coordinates(q,bounds,modes),axis=1))
    rows=[]
    spec=candidate_field()
    for n in bad:
        probe=np.zeros((3,6))
        probe[:,0]=[angles[n],angles[n]+2*np.pi,1.]
        identity=dict(global_seed=7,representative="test",slot=0)
        old=historical_sample(probe,bounds,modes,spec,**identity)
        new=sample(probe,bounds,modes,spec,**identity)
        rows.append(dict(angle_rad=angles[n],legacy_distinct_sites=len(np.unique(coordinates(probe,bounds,modes),axis=0)),
                         corrected_distinct_sites=len(np.unique(coordinates(canonical_rows(probe,bounds,modes),bounds,modes),axis=0)),
                         legacy_max_abs_mm=np.max(abs(old[0,:,:3]-old[1,:,:3])),
                         legacy_max_abs_rad=np.max(abs(old[0,:,3:]-old[1,:,3:])),
                         new_bit_equal=np.array_equal(new[0],new[1])))
    return rows


def grid_audit(ref, cache, index, slot, g, model, stage):
    path = cache/f"grid_{index}_{slot}.npz"
    with np.load(path,allow_pickle=False) as src:
        q,bounds,pairs,nominal,geo,elastic=(src[k] for k in ("q","bounds","pairs","nominal","g","e"))
    if digest(q) != ref["q_sha256"] or digest(geo)!=ref["g_sha256"] or digest(elastic)!=ref["e_sha256"]:
        raise ValueError("Invalid historical case binding")
    case = setup_candidate(model,g,stage,slot)
    nominal,geo,elastic,deterministic_checks = ge_case(case,q)
    if deterministic_checks["status"]!="PASS":
        raise ValueError(f"Candidate deterministic case failed: {model['label']}, {slot}, {deterministic_checks}")
    modes = modes_for(bounds)
    if not np.allclose(bounds, np.deg2rad(np.asarray(model["audit"]["limits"],float)),rtol=0,atol=0):
        raise ValueError("Case work window differs from representative")
    name = model["label"]
    spec = candidate_field()
    pairs = {frozenset(map(int,p)) for p in pairs}
    subject = Installation(q,bounds,modes,pairs,nominal,geo,elastic,spec,
                           identity=dict(global_seed=10522,representative=g["signature"],slot=slot))
    r = subject.truth["R"]
    expected = historical_sample(q,bounds,modes,spec,global_seed=10522,representative=g["signature"],slot=slot)
    if not np.array_equal(r,expected):
        raise ValueError("Replay failed")
    total = subject.truth["total"]
    shared = np.array_equal(total,(geo+elastic)[:,:,None,:]+r[:,None,:,:])
    in_chart = np.max(abs(recover(nominal,subject.pose)-total)) < 1e-8
    distinct = all(not np.array_equal(r[:,a],r[:,b]) for a,b in ((0,1),(0,2),(1,2)))
    assert shared and in_chart and distinct
    u = coordinates(q,bounds,modes)
    grid, inverse = np.unique(u, axis=0, return_inverse=True)
    ks = {}
    condition_rows = []
    for length in LIMITS["conditioning_scenarios"]:
        k = kernel_matrix(grid,modes,candidate_field(length=length))
        vals = eigvalsh(k)
        try:
            cholesky(k,lower=True)
            method = "cholesky"
        except np.linalg.LinAlgError:
            method = "eigh fallback"
        root = factor(k)
        res = np.linalg.norm(root@root.T-k)/np.linalg.norm(k)
        tol = LIMITS["psd_roundoff_multiplier"]*np.finfo(float).eps*len(k)*max(1,vals[-1])
        symmetry = abs(k-k.T).max()
        condition_rows.append(dict(model=name,slot=slot,q_sha256=digest(q),length=length,points=len(q),
                                   unique=len(grid),duplicate_count=len(q)-len(grid),dtype=str(k.dtype),
                                   eigen_min=vals[0],eigen_max=vals[-1],condition_number=vals[-1]/vals[0],
                                   symmetry_max=symmetry,psd_negative_tolerance=tol,factor_method=method,
                                   relative_factor_error=res,status="PASS" if vals[0]>=-tol and symmetry<=LIMITS["symmetric_max_abs_error"] and res<=LIMITS["relative_factor_residual_max"] else "FAIL"))
        ks[length] = k[np.ix_(inverse,inverse)]
    fixture, interpolation = [], []
    prefixes = {}
    cached = {}
    visible = {key:key in {"nominal_geometry","support_orientation"} for key in CATEGORIES}
    previous_queries = {}
    for episode in subject.episodes(731+slot):
        fold,reps,b = episode.fold,episode.repeats,episode.budget
        s,t = episode.support,episode.query
        si,ti = {i for i,l,k in s},{i for i,l,k in t}
        ss,ts = {k for i,l,k in s},{k for i,l,k in t}
        cond = len({(i,l) for i,l,k in s})
        previous = prefixes.get((fold,reps),())
        nested = previous==s[:len(previous)]
        prefixes[fold,reps]=s
        assert set(s).isdisjoint(t) and si.isdisjoint(ti) and ss==ts==set(range(reps))
        assert cond==(b+reps-1)//reps and len(set(s))==b and nested
        # Under the model-facing boundary only local sweep correspondence can survive.
        context=lambda i,l: dict(nominal_chain="public",nominal_tcp="public",nominal_flange="public",
                                  seed=999, R=[999],latent=999, field_id="private",G=999,E=999,total=999)
        def public_keys(row, support):
            doc = json.loads(subject.render([row],visible,support=support,context=context))
            return set(doc["rows"][0])
        allowed={"nominal_chain","nominal_tcp","nominal_flange","q_cmd_rad","nominal_tcp_quat_wxyz","nominal_tcp_xyz_mm","episode_sweep"}
        assert public_keys(s[-1],True)==allowed|{"obs_xyz_mm","obs_quat_wxyz"}
        assert public_keys(t[-1],False)==allowed
        qhash = previous_queries.setdefault((fold,reps),digest(np.asarray(t)))
        assert qhash==digest(np.asarray(t))
        fixture.append(dict(model=name,slot=slot,fold=fold,strategy=f"R{reps}",budget=b,
                            support_conditions=cond,support_configs=len(si),sampled_field_sites=len({(i,k) for i,l,k in s}),
                            repeat_records=b-cond,query_configs=len(ti),query_conditions=len(ti)*6,
                            query_observations=len(t),sweeps="|".join(map(str,sorted(ss))),
                            shared_full_field_sha256=digest(r),support_indices_sha256=digest(np.asarray(s)),
                            query_indices_sha256=qhash,overlap_configs=len(si&ti),same_load_field=shared,
                            nested=nested,hidden_fields_checked=True,status="PASS"))
        # Oracle interpolation diagnostic. Remove duplicate support q observations within a field.
        # Full 400x400 K is known here, but not exposed to a learned model.
        if reps==1 and fold==0 and slot==0:
            ids=np.array(sorted(si))
            query=np.array(sorted(ti))
            for length,k in ks.items():
                key=(length, tuple(ids))
                if key not in cached:
                    L=cholesky(k[np.ix_(ids,ids)],lower=True)
                    coeff=solve_triangular(L,k[np.ix_(ids,query)],lower=True)
                    variance=1-np.einsum("ij,ij->j",coeff,coeff)
                    if np.min(variance)<-1e-12:
                        raise ArithmeticError("Negative conditional variance")
                    cached[key]=np.mean(variance)
                interpolation.append(dict(model=name,slot=slot,fold=fold,strategy="R1",budget=b,
                                          length=length,unique_support_q=len(ids),unique_query_q=len(query),
                                          mean_remaining_variance_fraction=cached[key]))
    return fixture,condition_rows,interpolation


def main(cache,out):
    out.mkdir(parents=True,exist_ok=True)
    entries = models()
    mode_rows = []
    for group,model in entries:
        bounds = np.deg2rad(np.asarray(model["audit"]["limits"],float))
        modes=modes_for(bounds)
        for i,mode in enumerate(modes):
            mode_rows.append(dict(model=model["label"],signature=group["signature"],axis=i+1,
                                  lower_deg=model["audit"]["limits"][i][0],upper_deg=model["audit"]["limits"][i][1],
                                  computational_mode=mode,reference="frozen USD audit.limits; unwrapped for finite bounds",
                                  status="BLOCKED" if mode=="unresolved" else "PASS"))
    write_csv(out/"joint_mode_audit.csv",mode_rows)
    bounded = json.loads(gzip.decompress((V52/"bounded_metrics.json.gz").read_bytes()))
    historic = {(r["model"],r["index"]):r for r in bounded["installations"]}
    stages = {r["path"]:r for r in map(json.loads,(V52.parent/"geu_v5_1/stage_mass.jsonl").read_text().splitlines())}
    axis,fixtures,conditioning,interp=[],[],[],[]
    for index,name in enumerate(FIXTURES):
        (group,model),=[e for e in entries if e[1]["label"]==name]
        bounds=np.deg2rad(np.asarray(model["audit"]["limits"],float))
        for corr in ("independent","common"):
            axis.extend(direction_checks(name,group["signature"],bounds,modes_for(bounds),corr))
        for slot in range(4):
            rows,metrics,conditional=grid_audit(historic[name,slot],cache,index,slot,group,model,stages[group["path"]])
            fixtures.extend(rows)
            conditioning.extend(metrics)
            interp.extend(conditional)
    period=periodic_checks()
    stress=periodic_stress()
    for filename,rows in (("ard_axis_metrics.csv",axis),("kernel_conditioning_metrics.csv",conditioning),
                          ("same_field_support_query_fixture.csv",fixtures),("interpolation_metrics.csv",interp),
                          ("periodic_axis_metrics.csv",period),("periodic_roundoff_stress.csv",stress)):
        write_csv(out/filename,rows)
    if any(r["status"]!="PASS" for r in axis+fixtures+conditioning):
        raise SystemExit("One or more acceptance screens failed; inspect retained CSV")
    if any(not r["periodic_equivalent"] or not r["duplicate_bit_equal"] or r["unique_of_4"]!=2 or
           abs(r["seam_correlation"]-r["theory"])>LIMITS["analytic_kernel_max_abs_error"] for r in period):
        raise SystemExit("Periodic contract failed")
    if not all(s["new_bit_equal"] and s["corrected_distinct_sites"]==2 for s in stress):
        raise SystemExit("Periodic turn copies split at the rounding boundary")
    print(f"PASS: {len(axis)} statistical screens, {len(fixtures)} episodes, {len(conditioning)} kernel matrices, {len(period)} periodic-axis checks")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    main(args.cache,args.output)

