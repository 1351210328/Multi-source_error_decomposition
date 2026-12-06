"""Train-only GP fitting with replicate whitening and installation-level amplitude targets."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from src.models.ger_probability.geometry import amplitude, effective_span
from src.models.ger_v0.probability import matern32, fit_kernel


def whiten(r):
    factor = np.linalg.cholesky(.7*np.eye(3)+.3)
    return solve_triangular(factor, r.transpose(2, 0, 1, 3).reshape(3, -1),
                            lower=True).reshape(3, *r.shape[:2], 6).transpose(1, 2, 0, 3)


def shape_fit(q, r, penalty, scalar):
    """Pair composite Gaussian likelihood. Profile translation/rotation variance separately.

    Four disjoint matching rounds use all 64 sites per installation and the same pairs in
    every candidate. In the sum/difference basis each pair contributes two scalar variances.
    """
    n, sites = q.shape[:2]
    rng = np.random.default_rng(731)
    pair = np.vstack([rng.permutation(sites).reshape(-1, 2) for _ in range(4)])
    left, right = pair.T
    dx = ((q[:, left]-q[:, right])**2).reshape(-1, 6)
    # Average across whitened repeats and the three axes in each unit group.
    sums = []
    scale = np.sqrt(np.mean(r.reshape(n, sites, 3, 2, 3)**2, axis=(0, 1, 2, 4)))
    for sign in (1, -1):
        z = ((r[:, left]+sign*r[:, right]).reshape(n, -1, 3, 2, 3) / scale[:, None])
        sums.append(.5*np.mean(z*z, axis=(2, 4)).reshape(-1, 2))
    def objective(logs):
        lengths = np.exp(logs)
        square = 3*dx/lengths**2
        t = np.sqrt(square.sum(1))
        decay = np.exp(-t)
        corr = np.minimum((1+t)*decay, 1-1e-9)
        pos, neg = 1+corr, 1-corr
        var = np.mean(sums[0]/pos[:, None]+sums[1]/neg[:, None], axis=0)/2
        loss = np.log(var).sum() + np.mean(np.log(pos*neg))
        slope = (1/pos-1/neg + .5*(-(sums[0]/var).sum(1)/pos**2 +
                                     (sums[1]/var).sum(1)/neg**2))
        grad = np.mean((slope*decay)[:, None]*square, axis=0)
        deviation = logs-logs.mean()
        return loss+penalty*np.dot(deviation,deviation), (np.array([grad.sum()]) if scalar else
                grad+2*penalty*deviation)
    results = []
    for initial in (.24, .72):
        x = np.full(1 if scalar else 6, np.log(initial))
        res = minimize(objective, x, jac=True, method="L-BFGS-B",
                       bounds=[(np.log(.015), np.log(15.))]*len(x),
                       options={"ftol":1e-11, "gtol":1e-7})
        if not res.success:
            raise RuntimeError(res.message)
        results.append(dict(length=np.exp(res.x).tolist(), objective=float(res.fun),
                            iterations=res.nit, gradient=float(np.max(np.abs(res.jac)))))
    best = np.log(min(results,key=lambda row:row["objective"])["length"])
    h = 1e-3
    hes = np.stack([(objective(best+d)[1]-objective(best-d)[1])/(2*h)
                    for d in h*np.eye(len(best))])
    cov = np.linalg.solve((hes+hes.T)/2, np.eye(len(best)))
    sd = np.sqrt(cov.diagonal())
    return np.exp(best), dict(starts=results, curvature_correlation=(cov/np.outer(sd,sd)).tolist(),
                               curvature_eigenvalues=np.linalg.eigvalsh((hes+hes.T)/2).tolist())


def energies(q, r, length):
    values = []
    for sites, field in zip(q,r,strict=True):
        k = matern32(cdist(sites/length,sites/length),1.)
        k.flat[::len(k)+1] += 1e-9
        z = solve_triangular(np.linalg.cholesky(k),field.reshape(len(sites),18),lower=True)
        values.append(np.mean(z.reshape(-1,3,2,3)**2,axis=(0,1,3)))
    return np.array(values)


def regress(features, power, rotation_marginal, code):
    mean = features.mean(0)
    std = np.maximum(features.std(0), .05)
    x = (features-mean)/std
    coef = np.zeros((2,2))
    # Pooled installation estimates; regression in log variance with ridge shrinkage.
    # Renormalize predicted second moments, including dispersion on log scale.
    for axis in range(2):
        if code == "A0" or (axis == 1 and code != "A3"):
            continue
        dim = 2 if code == "A3" else 1
        design = x[:,:dim]
        coef[axis,:dim] = np.linalg.solve(design.T@design + .03*len(x)*np.eye(dim),
                                          design.T@(.5*np.log(power[:,axis])))
    bias = .5*np.log(np.mean(power/np.exp(2*x@coef.T),axis=0))
    if code == "A1":
        bias[1] = .5*np.log(rotation_marginal)
    return dict(mean=mean.tolist(), std=std.tolist(), lo=features.min(0).tolist(),
                hi=features.max(0).tolist(), coef=coef.tolist(), bias=bias.tolist())


def fit(data, ids, branch, kinds, oracle=None):
    raw = data["r"][ids]
    r = whiten(raw)
    q = data["q"][ids]
    limits = data["limits"][ids] if branch == "visible" else None
    # Hidden branch uses public configuration extrema only, even for the prior.
    ext = data["extent"][ids]
    prior = np.exp(np.log(ext).mean(0))
    uncertainty = float(np.sqrt(np.mean(np.var(np.log(ext),axis=0))))
    joint = np.std(q.reshape(-1,6),axis=0)
    result = {}
    for kind in kinds:
        effective = branch=="hidden" and kind!="K0"
        span = (limits if limits is not None else
                effective_span(ext,400,prior) if effective else joint)
        scaled = q / (span[:,None,:] if span.ndim==2 else span)
        if kind=="K0":
            scalar,diag=fit_kernel(zip(scaled,raw),fixed_eta=.3)
            if not diag["converged"]:
                raise RuntimeError(diag)
            length,diagnostic=np.array([scalar.length]),diag
        elif kind=="K3":
            # True-coordinate diagnostic remains external to deployable policies.
            scaled = q/data["limits"][ids,None,:]
            length, diagnostic = np.array(oracle), dict(oracle=True)
        else:
            length, diagnostic = shape_fit(scaled,r,.003 if kind=="K2" else 0.,kind=="K0")
        power = energies(scaled,r,length)
        # Finite-site sampling variance: 64*3 orthogonal repeat directions*3 axes.
        grand = np.mean(power,axis=0)
        power = (576*power+12*grand)/588
        amplitudes = {a:regress(data["features"][ids],power,np.mean(raw[...,3:]**2),a)
                      for a in ("A0","A1","A2","A3")}
        result[kind] = dict(length=length.tolist(),diagnostic=diagnostic,
                            amplitudes=amplitudes,span_prior=prior.tolist(),joint=joint.tolist(),
                            span_uncertainty=uncertainty,effective_span=effective,
                            power_quantiles=np.quantile(power,[.1,.5,.9],axis=0).tolist())
    return result


def refit_amplitude(data, ids, branch, frozen, features):
    """Keep the selected K1 lengths and the original 64-site whitening target."""
    raw = data["r"][ids]
    prior = np.array(frozen["span_prior"])
    span = (data["limits"][ids] if branch == "visible" else
            effective_span(data["extent"][ids],400,prior))
    power = energies(data["q"][ids]/span[:,None,:],whiten(raw),np.asarray(frozen["length"]))
    shrunk = (576*power+12*power.mean(0))/588
    valid = np.isfinite(features[ids]).all(1)
    pop = np.repeat(np.sqrt(shrunk.mean(0)),3)
    if valid.any():
        rule = regress(features[ids][valid],shrunk[valid],None,"A2")
    else:
        rule = regress(np.zeros((len(ids),2)),shrunk,None,"A0")
    return rule, pop, power
