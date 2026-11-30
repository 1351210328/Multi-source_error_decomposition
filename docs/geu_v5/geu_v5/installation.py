"""Shared deterministic installation and v5.1-compatible sampling fixtures."""
import numpy as np
from scipy.stats import qmc

from asset_catalog import compile_chain
from .mass import aggregate_mass, flange_point, inspect_mass, require_complete_mass
from .physics import chain_frames, chart_exp, gravity_torques, labels_from_states, solve_static
from .repeats import repetition_order
from .sampling import generate
from .tasks import BUDGETS, coverage, nested_order, select_special, split_groups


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


def physical_cases(m, index, stage):
    c, limits, _, _, rating, stiffness = setup(m,stage)
    _,terms=inspect_mass(m,stage)
    tool=flange_point("numerical-fixture-tool",TOOL_FIXTURE_KG,TOOL_FIXTURE_COM_M,c["flange"])
    mass,com=aggregate_mass([*terms,tool])
    for installation in range(4):
        streams = np.random.SeedSequence([50451,index,installation]).spawn(2)
        geometry_rng, elastic_rng = [np.random.default_rng(s) for s in streams]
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
            yield dict(model=m["label"],index=installation,status="FAIL",configurations=len(sample.q),
                                observations=0,conditions=0,seed=seed,sampling=sample.metrics,support_checks=[],repeat_checks=[])
            continue
        q=sample.q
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
        metrics=dict(model=m["label"],index=installation,status="PASS",seed=seed,configurations=len(q),
                     sampling=sample.metrics,static_payload_screen=physical_screen,
                     conditions=int(g.shape[0]*g.shape[1]),max_closure_mm=float(structure_error[:3].max()),
                     max_closure_rad=float(structure_error[3:].max()),
                     elasticity_zero_load_nonzero=bool(np.max(np.abs(e[:,0])>0)),
                     stability_min=min(s0["scaled_tangent_min_eigenvalue"],s1["scaled_tangent_min_eigenvalue"]),
                     equilibrium_residual_max=max(s0["normalized_residual"],s1["normalized_residual"]))
        yield {**metrics,"sample":sample,"limits":limits,"nominal":t00,"g":g,"e":e}


def support_audit(sample, installation):
    q=sample.q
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
    return fold_metrics,repeat_metrics
