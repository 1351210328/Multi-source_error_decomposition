"""Public request geometry for spatial metrics and the two GP amplitude groups."""
from dataclasses import replace
import numpy as np


def describe(q, xyz):
    q, first = np.unique(np.asarray(q), axis=0, return_index=True)
    xyz = np.asarray(xyz)[first]
    centered = xyz - xyz.mean(0)
    radius = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    extent = np.linalg.norm(np.quantile(xyz, .9, axis=0) - np.quantile(xyz, .1, axis=0))
    return np.log(np.maximum([radius, extent], 1e-4)), np.ptp(q, axis=0), len(q)


def effective_span(extent, count, prior):
    """Shrink public excursions to Train prior when command coverage is sparse."""
    weight = count / (count + 8.)
    return np.exp(weight * np.log(np.maximum(extent, .05*prior)) + (1-weight)*np.log(prior))


def amplitude(rule, features):
    x = np.clip(features, rule["lo"], rule["hi"])
    x = (x - rule["mean"]) / rule["std"]
    return np.repeat(np.exp(np.asarray(rule["bias"]) + np.asarray(rule["coef"]) @ x), 3)


def specialize(base, limits, q, xyz):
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
