"""Bounded v5 four-stratum sampling shared by validation and future runs."""
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc
from scipy.spatial.transform import Rotation
from .physics import chain_frames, skew
from .tasks import axis_delta, configuration_groups, select_special

QUOTAS = {"global": 200, "local": 100, "boundary": 25, "high_torque": 25, "inverse": 50}
TOLERANCES = {"position_mm": 2., "angle_rad": float(np.deg2rad(.5)),
              "pair_joint_l2": .25, "near_linf": .02, "boundary_distance_fraction": .025,
              "limit_guard_fraction": .012, "high_torque_quantile": .8}


@dataclass
class Sample:
    q: np.ndarray
    labels: list
    groups: dict
    equivalent: dict
    near: set
    pairs: set
    local_parent: dict
    metrics: dict


def fk(chain,q):
    bodies, axes, origins = chain_frames(q,chain["before"],chain["axes"],chain["after"])
    target=bodies[...,-1,:,:]@chain["flange"]
    return target,axes,origins


def nominal_limits(bounds):
    bounds=np.asarray(bounds,float)
    if bounds.shape!=(6,2) or not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]):
        raise ValueError("Six finite approved work windows are required")
    return bounds[:,0], bounds[:,1]-bounds[:,0]


def inverse_solution(chain, lower, upper, target, guess):
    pos=target[:3,3]
    rt=target[:3,:3].T
    cached=()

    def residual(q):
        nonlocal cached
        t,a,o=fk(chain,q)
        rot=Rotation.from_matrix(t[:3,:3]@rt).as_rotvec()
        z=skew(rot)
        norm=np.linalg.norm(rot)
        factor=(1/12+norm**2/720 if norm<1e-4 else
                (1-norm/(2*np.tan(norm/2)))/norm**2)
        inverse_left=np.eye(3)-.5*z+factor*z@z
        cached=(q.copy(),np.vstack([np.cross(a,t[:3,3]-o).T,inverse_left@a.T]))
        return np.r_[t[:3,3]-pos,rot]

    def jac(q):
        if not cached or not np.array_equal(cached[0],q):
            residual(q)
        return cached[1]

    fit=least_squares(residual,guess,jac=jac,bounds=(lower,upper),max_nfev=75,
                     ftol=1e-9,xtol=1e-9,gtol=1e-9)
    return fit.x,residual(fit.x)


def generate(chain,bounds,modes,seed,valid,torque_score):
    """Return exact observed quotas or explicit partial result with rejection counts.

    valid(q) must return one Boolean per candidate. In production it includes
    all six loads and four states; numerical fixtures declare their narrower scope.
    """
    low,span=nominal_limits(bounds)
    guard=TOLERANCES["limit_guard_fraction"]
    lo=low+span*guard
    hi=low+span*(1-guard)
    rng=np.random.default_rng(seed)
    points=qmc.Sobol(6,scramble=True,seed=int(rng.integers(2**31))).random_base2(10)
    pool=lo+(hi-lo)*points
    good=pool[valid(pool)]
    xs,labels,parents,pairs,pair_checks=[],[],{},set(),[]
    rejects=Counter()

    def item(q, label, *, already_valid=False):
        if xs and np.any(np.max(np.abs(axis_delta(np.asarray(xs),q,modes))/span,axis=1)<1e-8):
            rejects[label+"_equivalent"]+=1
            return False
        if not already_valid and not valid(np.asarray(q)[None])[0]:
            rejects[label+"_invalid"]+=1
            return False
        xs.append(q.copy())
        labels.append(label)
        return True

    for q in good[:QUOTAS["global"]]:
        item(q,"global",already_valid=True)
    rejects["global_pool_invalid"]=len(pool)-len(good)
    anchors=np.array(xs)
    for parent in rng.permutation(len(anchors))[:25]:
        accepted=0
        for _ in range(32):
            move=rng.normal(size=6)
            move*=rng.uniform(.003,.017)/np.max(np.abs(move))
            q=anchors[parent]+move*span
            if np.any(q<lo) or np.any(q>hi):
                continue
            if item(q,"local"):
                parents[len(xs)-1]=int(parent)
                accepted+=1
                if accepted==4:
                    break
    n_boundary=0
    for i in range(240):
        q=pool[200+i].copy()
        j=i%6
        offset=rng.uniform(guard,TOLERANCES["boundary_distance_fraction"])
        q[j]=low[j]+span[j]*(offset if (i//6)%2==0 else 1-offset)
        if item(q,"boundary"):
            n_boundary+=1
            if n_boundary==QUOTAS["boundary"]:
                break

    score=torque_score(good) if len(good) else np.empty(0)
    threshold=float(np.quantile(score,TOLERANCES["high_torque_quantile"])) if len(score) else None
    highs=[]
    for i in np.argsort(-score,kind="stable"):
        if score[i]<threshold:
            break
        if item(good[i],"high_torque",already_valid=True):
            highs.append(float(score[i]))
            if len(highs)==QUOTAS["high_torque"]:
                break

    for first in good[440:600]:
        if len(pairs)==25:
            break
        if xs and np.any(np.max(np.abs(axis_delta(np.asarray(xs),first,modes))/span,axis=1)<1e-8):
            continue
        target,*_=fk(chain,first)
        for guess in rng.uniform(lo,hi,(10,6)):
            other,error=inverse_solution(chain,lo,hi,target,guess)
            rejects["ik_attempts"]+=1
            diff=np.linalg.norm(axis_delta(first,other,modes)/span)
            physical=np.linalg.norm(axis_delta(first,other,("periodic",)*6))
            dp=1000*np.linalg.norm(error[:3]); dr=np.linalg.norm(error[3:])
            if diff<TOLERANCES["pair_joint_l2"] or physical<.05 or dp>TOLERANCES["position_mm"] or dr>TOLERANCES["angle_rad"]:
                continue
            if item(other,"inverse"):
                first_id=len(xs)-1
                if not item(first,"inverse",already_valid=True):
                    xs.pop();labels.pop()
                    continue
                pair=frozenset((first_id,len(xs)-1))
                pairs.add(pair)
                pair_checks.append((first_id,len(xs)-1,float(dp),float(dr),float(diff),float(physical)))
                break
    q=np.asarray(xs).reshape(-1,6)
    groups,equiv,near=configuration_groups(q,modes,span,pairs,near_cutoff=TOLERANCES["near_linf"])
    poses=fk(chain,q)[0]
    local_checks=[]
    for child,parent in parents.items():
        select_special("local",[parent],[child],equivalence=equiv,near=near,inverse_pairs=pairs)
        local_checks.append((parent,child,
            float(np.max(np.abs(axis_delta(q[child],q[parent],modes))/span)),
            float(1000*np.linalg.norm(poses[child,:3,3]-poses[parent,:3,3]))))
    for pair in sorted(pairs,key=min):
        a,b=sorted(pair)
        select_special("inverse",[a],[b],equivalence=equiv,near=near,inverse_pairs=pairs)
    fractions=(q-low)/span
    coverage={"range_fraction":np.ptp(fractions,axis=0).tolist(),
              "occupied_quintiles":[len(set(np.clip((col*5).astype(int),0,4))) for col in fractions.T]} if len(q) else {}
    counts=dict(Counter(labels))
    metrics=dict(counts=counts,attempts=dict(rejects),coverage=coverage,high_torque_threshold=threshold,
                 high_torque_scores=highs,minimum_limit_fraction=float(np.minimum(fractions,1-fractions).min()) if len(q) else None,
                 boundary_distances=[float(np.minimum(fractions[i],1-fractions[i]).min())
                                     for i,l in enumerate(labels) if l=="boundary"],
                 inverse_pairs=pair_checks,local_distances=local_checks,complete=counts==QUOTAS)
    return Sample(q,labels,groups,equiv,near,pairs,parents,metrics)

