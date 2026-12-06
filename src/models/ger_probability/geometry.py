"""Public request geometry for spatial metrics and the two GP amplitude groups."""
from dataclasses import replace
from functools import lru_cache
from scipy.stats import qmc

from docs.geu_v5.geu_v5.physics import chain_frames, pose
import numpy as np


def describe(q, xyz):
    q, first = np.unique(np.asarray(q), axis=0, return_index=True)
    xyz = np.asarray(xyz)[first]
    centered = xyz - xyz.mean(0)
    radius = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    extent = np.linalg.norm(np.quantile(xyz, .9, axis=0) - np.quantile(xyz, .1, axis=0))
    return np.log(np.maximum([radius, extent], 1e-4)), np.ptp(q, axis=0), len(q)


CANONICAL = "flange_sobol128_centered_v1"
# Cell midpoints keep every canonical command strictly inside the public limits.
_GRID = (qmc.Sobol(6, scramble=False).random_base2(7) + .5/128)
_GRID.setflags(write=False)


@lru_cache(maxsize=256)
def _canonical(chain_bytes, limit_bytes):
    f = np.frombuffer(chain_bytes, dtype="<f8")
    limits = np.frombuffer(limit_bytes, dtype="<f8").reshape(6, 2)
    def matrices(values):
        rows = values.reshape(-1, 3, 4)
        return pose(rows[..., 3], rows[..., :3])
    q = limits[:, 0] + _GRID * np.ptp(limits, axis=1)
    bodies, _, _ = chain_frames(q, matrices(f[:72]), f[144:162].reshape(6,3), matrices(f[72:144]))
    tip = bodies[:, -1] @ matrices(f[162:174])[0]
    return tuple(describe(q, tip[:, :3, 3])[0])


def size_features(robot):
    """Base-frame nominal flange, metres. Cache keys contain only visible FK fields."""
    if robot.limits is None or not robot.features[188]:
        return None
    return _canonical(np.asarray(robot.features[:174],dtype="<f8").tobytes(),
                      np.asarray(robot.limits,dtype="<f8").tobytes())


def canonical_law(base, robot, support_q):
    visible = robot.limits is not None
    cfg = base.geometry["visible" if visible else "hidden"]
    if cfg.get("descriptor") != CANONICAL:
        raise ValueError("Unknown canonical amplitude definition")
    kernel = base.visible_kernel if visible else base.hidden_kernel
    features = size_features(robot)
    sd = (np.asarray(cfg["population_scale"]) if features is None else
          amplitude(cfg["amplitude"], features))
    if visible:
        return replace(kernel,scale=sd), np.ptp(robot.limits,axis=1)
    unique = np.unique(support_q, axis=0)
    span = effective_span(np.ptp(unique,axis=0),len(unique),np.array(cfg["span_prior"]))
    spread = cfg["span_uncertainty"] * np.sqrt(8/(8+len(unique)))
    return replace(kernel,scale=sd,spread=spread), span


def is_canonical(base):
    return any("descriptor" in branch for branch in (getattr(base,"geometry",None) or {}).values())


def effective_span(extent, count, prior):
    """Shrink public excursions to Train prior when command coverage is sparse."""
    weight = count / (count + 8.)
    return np.exp(weight * np.log(np.maximum(extent, .05*prior)) + (1-weight)*np.log(prior))


def amplitude(rule, features):
    x = np.clip(features, rule["lo"], rule["hi"])
    x = (x - rule["mean"]) / rule["std"]
    return np.repeat(np.exp(np.asarray(rule["bias"]) + np.asarray(rule["coef"]) @ x), 3)


def specialize(base, limits, q, xyz):
    if is_canonical(base):
        raise ValueError("Canonical A2 requires a masked public robot and support commands")
    visible = limits is not None
    kernel = base.visible_kernel if visible else base.hidden_kernel
    span = np.ptp(limits, axis=1) if visible else base.joint_scale
    if getattr(base, "geometry", None) is None:
        return kernel, span
    cfg = base.geometry["visible" if visible else "hidden"]
    features, extent, count = describe(q, xyz)
    spread = 0.
    if not visible and cfg["effective_span"]:
        span = effective_span(extent, count, np.array(cfg["span_prior"]))
        spread = cfg["span_uncertainty"] * np.sqrt(8/(8+count))
    return replace(kernel, scale=amplitude(cfg["amplitude"], features), spread=spread), span
