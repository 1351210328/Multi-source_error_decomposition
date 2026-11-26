"""Public simulation entry point using V8 input validation and result layout."""

import torch

from V8.training.mechanics import scale_flex
from V8.training.public_api import adapt
from .field import forward


def visibility_profile(packed):
    mechanical = packed["mask"].bool()
    angular = packed["angle_mask"].bool()
    rows = (packed["support"], packed["query"])
    load = torch.cat([torch.cat((r["kg_mask"][:, None], r["com_mask"]), 1) for r in rows]).bool()
    group = torch.cat([r["group"] >= 0 for r in rows])
    if mechanical.all() and angular.all() and load.all() and group.all():
        return "full"
    if not mechanical.any() and not angular.any() and not load.any() and not group.any():
        return "position_only"
    if not mechanical.any() and angular.all() and load.all() and group.all():
        return "scene_hidden"
    if mechanical.all() and not angular.any() and load.all() and group.all():
        return "orientation_hidden"
    if mechanical.all() and angular.all() and not load.any() and group.all():
        return "load_hidden"
    if group.all() and mechanical.any() and not mechanical.all():
        return "mixed"
    return None


def field_status(values, mask):
    return {"completed_value": values.tolist(), "observed_mask": mask.tolist(),
            "status": ["observed" if supplied else "imputed" for supplied in mask.tolist()]}


def completion(packed, prediction, public):
    reach, rating = packed["reach"], packed["rating"]
    theta = prediction["theta"]
    physical = torch.cat((theta[:3], torch.rad2deg(theta[3:9] / reach), theta[9:] / scale_flex(reach, rating)))
    mask = packed["mask"].bool()
    values = torch.where(mask, packed["theta"], physical)
    keys = ("installation_translation_mm", "joint_offset_deg", "joint_compliance_rad_per_nm")
    intervals = (slice(0, 3), slice(3, 9), slice(9, 15))
    scene = {}
    for name, indices in zip(keys, intervals):
        item = field_status(values[indices], mask[indices])
        scene[name] = dict(item, value=item["completed_value"])
    query = packed["query"]
    mass_mask = query["kg_mask"].bool()
    mass = torch.where(mass_mask, query["kg"], prediction["mass_fraction"] * rating)
    com_mask = query["com_mask"].bool()
    com = torch.where(com_mask, query["com"], prediction["com_mm"])
    queries = []
    for i, row in enumerate(public["query"]):
        group = row.get("load_group")
        visible = mass_mask[i].item()
        queries.append({
            "load_group": group if row.get("load_group_observed", True) and group != "unknown_all" else None,
            "mass_kg": {"completed_value": mass[i].item(), "observed_mask": visible,
                        "status": "observed" if visible else "imputed"},
            "com_flange_mm": field_status(com[i], com_mask[i]),
        })
    return {"scene": scene, "queries": queries, "query_mass_kg": mass.tolist(),
            "meaning": "Support-conditioned point estimates with supplied values retained."}


def public_forward(net, public, calibration):
    packed = adapt(public)
    support_count = len(packed["support"]["q"])
    profile = visibility_profile(packed)
    scales = calibration["multipliers"].get(str(support_count), {}).get(profile)
    multiplier = scales["adaptive"] if scales is not None else None
    variant = calibration.get("variants_by_profile", {}).get(profile, calibration["variant"])
    prediction = forward(net, packed, calibration["prior"], variant, multiplier)
    uncertainty = {
        "target": "unknown source conditional mean, world XYZ",
        "scope": "held-out query under a comparable simulation visibility and support protocol",
        "status": "calibrated_protocol" if scales is not None else "scale_only",
        "calibration_profile": profile,
        "support_count": support_count,
        "calibration_level": calibration["level"] if scales is not None else None,
        "calibration_installations": scales["installations"] if scales is not None else None,
        "bounds_mm": prediction["unknown_position_interval_mm"].tolist() if scales is not None else None,
        "predictive_scale_mm": prediction["unknown_position_scale_mm"].tolist(),
        "model_field_variance_mm2": prediction["unknown_position_shape_variance_mm2"].tolist(),
        "model_mechanical_ambiguity_variance_mm2": prediction["unknown_position_mechanical_ambiguity_variance_mm2"].tolist(),
    }
    return {
        "frame": "world", "units": ["mm", "rotvec_degree"],
        "source_order": ["installation_translation", "effective_joint_bias", "payload", "unknown"],
        "total": prediction["total"].tolist(), "parts": prediction["parts"].tolist(),
        "completion": completion(packed, prediction, public), "unknown_position_uncertainty": uncertainty,
        "candidate_variant": variant,
    }
