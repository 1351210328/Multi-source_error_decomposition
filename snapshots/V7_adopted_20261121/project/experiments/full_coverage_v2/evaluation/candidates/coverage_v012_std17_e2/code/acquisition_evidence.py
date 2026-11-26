"""Repeat-based acquisition metadata evidence. Variances are per XYZ axis in mm²."""

from collections import defaultdict
import math
from numbers import Real
import unicodedata

import numpy as np
from scipy.optimize import nnls


def _text(value):
    return unicodedata.normalize("NFKC", value).strip().casefold()


_METHODS = {
    "synthetic": ("synthetic", "synthetic_gaussian_observation", "synthetic gaussian observation",
                  "合成", "仿真", "模拟", "合成高斯观测"),
    "laser": ("laser", "laser tracker", "laser_tracker", "laser-tracker", "激光",
              "激光跟踪", "激光跟踪仪", "激光跟踪测量", "激光测距", "激光测量"),
    "stereo": ("stereo", "stereo vision", "stereo_vision", "stereo camera", "binocular",
               "binocular vision", "binocular_vision", "双目", "双目视觉", "双目相机", "双目视觉测量"),
}
_QUALITY = {
    "high": ("high", "high quality", "高", "高质量"),
    "medium": ("medium", "medium quality", "中", "中等", "中等质量"),
    "low": ("low", "low quality", "低", "低质量"),
}
_METHOD_ALIASES = {v: k for k, aliases in _METHODS.items() for v in aliases}
_QUALITY_ALIASES = {v: k for k, aliases in _QUALITY.items() for v in aliases}
_MISSING_NAMES = {"unknown", "unspecified", "unavailable", "未知", "不详", "未记录"}


def _masked(row, key):
    field = row.get(key)
    if not isinstance(field, dict):
        return 0, None
    mask = field.get("observed_mask")
    if isinstance(mask, (int, float)) and mask == 1:
        return 1, field.get("value")
    return 0, None


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _token(value):
    # Nominal IDs are compared for exact equality; their spelling carries no metric.
    if isinstance(value, str) and value.strip():
        return ("string", value)
    if _finite(value):
        return ("number", value)
    return None


def _encode(row, field, opaque_ids):
    mask, value = _masked(row, field)
    out = {"observed_mask": mask, "kind": "missing" if not mask else "invalid"}
    if not mask:
        return None, out
    if field == "data_quality" and _finite(value):
        out.update(kind="numeric", value=float(value))
        return ("number", float(value)), out
    if field == "batch_token":
        identity = _token(value)
        kind = "nominal"
    elif isinstance(value, str) and value.strip():
        label = _text(value)
        if label in _MISSING_NAMES:
            out["kind"] = "unspecified"
            return None, out
        aliases = _METHOD_ALIASES if field == "measurement_method" else _QUALITY_ALIASES
        if label in aliases:
            out["kind"] = aliases[label]
            return ("category", aliases[label]), out
        identity = ("string", label)
        kind = "other"
    else:
        return None, out
    if identity is None:
        return None, out
    group = opaque_ids.setdefault(identity, len(opaque_ids))
    out.update(kind=kind, equality_group=group)
    return ("opaque", group), out


def _vector(value, size):
    if not isinstance(value, (list, tuple)) or len(value) != size or not all(_finite(x) for x in value):
        return None
    return tuple(map(float, value))


def _condition(row):
    joint = _vector(row.get("command_joint_deg"), 6)
    group = _token(row.get("load_group"))
    pose = row.get("target_pose")
    if joint is None or group is None or not isinstance(pose, dict):
        return None
    position = _vector(pose.get("position_mm"), 3)
    if position is None:
        return None
    quat = pose.get("orientation_wxyz")
    if quat is not None:
        quat = _vector(quat, 4)
        if quat is None or not any(quat):
            return None
        if next(x for x in quat if x) < 0:
            quat = tuple(-x for x in quat)
    return joint, group, position, quat


def _connected(edges):
    seen = set()
    for start in sorted(edges):
        if start in seen:
            continue
        stack, component = [start], []
        seen.add(start)
        while stack:
            group = stack.pop()
            component.append(group)
            for other in edges[group] - seen:
                stack.append(other)
                seen.add(other)
        yield sorted(component)


def _fit_component(groups, moments):
    local = {g: k for k, g in enumerate(groups)}
    strata, condition_ids, design, response = len(groups), [], [], []
    overlapping = 0
    for cid, pairs in enumerate(moments):
        selected = [(g, h, values) for (g, h), values in pairs.items() if g in local and h in local]
        if not selected:
            continue
        overlapping += any(g != h for g, h, _ in selected)
        weight = 1.0 / math.sqrt(len(selected))
        for g, h, values in selected:
            a = np.zeros(strata)
            a[local[g]] += weight
            a[local[h]] += weight
            design.append(a)
            response.append(weight * math.fsum(values) / len(values))
            condition_ids.append(cid)
    d = {"groups": list(groups), "overlapping_conditions": int(overlapping)}
    if overlapping < 3:
        return {}, dict(d, reason="insufficient_repeated_condition_overlap")
    a, b, cond = np.asarray(design), np.asarray(response), np.asarray(condition_ids)
    rank = int(np.linalg.matrix_rank(a))
    d.update(rank=rank, condition_count=len(np.unique(cond)))
    if rank < strata:
        return {}, dict(d, reason="rank_deficient_pair_equations")
    def solve(aa, bb):
        return nnls(aa, bb)[0]
    try:
        estimates = solve(a, b)
        baseline = int(np.argmin(estimates))
        delta = estimates - estimates[baseline]
        leave_out = []
        for omit in np.unique(cond):
            keep = cond != omit
            if np.linalg.matrix_rank(a[keep]) < strata:
                return {}, dict(d, reason="unstable_design_after_dropping_one_condition")
            reduced = solve(a[keep], b[keep])
            leave_out.append(reduced - reduced[baseline])
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return {}, dict(d, reason="numerical_failure")
    leave_out = np.asarray(leave_out)
    n = len(leave_out)
    jackknife_se = np.sqrt((n - 1) / n * ((leave_out - leave_out.mean(0))**2).sum(0))
    # A conservative descriptive gate, not a calibrated confidence interval.
    evidence = np.maximum(0.0, delta - 2 * jackknife_se)
    evidence[np.min(leave_out, axis=0) <= 0] = 0
    d.update(reason="fit", baseline_group=int(groups[baseline]),
             fitted_variance_mm2=estimates.tolist(), contrast_se_mm2=jackknife_se.tolist(),
             conservative_excess_mm2=evidence.tolist())
    return dict(zip(groups, evidence)), d


def support_variance(support, reference_tensor):
    """Return [N] extra isotropic XYZ variances and JSON-safe evidence diagnostics.

    Only the public support records are read. Explicitly supplied instrument
    precision is authoritative and those rows always receive zero extra variance.
    The result can be skipped without arithmetic when diagnostics['active'] is False.
    """
    fields = ("measurement_method", "data_quality", "batch_token")
    opaque_ids = {f: {} for f in fields}
    encodings, codes, precision = [], [], []
    for row in support:
        values, visible = {}, {}
        for f in fields:
            values[f], visible[f] = _encode(row, f, opaque_ids[f])
        mask, value = _masked(row, "measurement_precision_mm")
        valid = _finite(value) and value >= 0
        visible["precision"] = {"observed_mask": mask, "valid": bool(mask and valid)}
        precision.append(float(value) if mask and valid else None)
        codes.append(values)
        encodings.append(visible)
    zero = reference_tensor.new_zeros(len(support))
    active_fields = [f for f in fields if len({r[f] for r in codes if r[f] is not None}) > 1]
    d = {"active": False, "active_fields": active_fields, "rows": encodings, "components": [],
         "matched_condition_count": 0, "eligible_pair_count": 0,
         "excluded_duplicate_repeat_pairs": 0, "excluded_incomplete_rows": 0}
    if not active_fields:
        return zero, dict(d, reason="no_contrast_between_known_acquisition_levels")
    if all(row["precision"]["observed_mask"] for row in encodings):
        return zero, dict(d, reason="every_row_has_declared_precision")
    strata, strata_of, by_condition = {}, {}, defaultdict(list)
    for i, row in enumerate(support):
        key = tuple(codes[i][f] for f in active_fields)
        condition = _condition(row)
        y = _vector(row.get("total_position_error_mm"), 3)
        pm = encodings[i]["precision"]["observed_mask"]
        if None in key or condition is None or y is None or (pm and precision[i] is None):
            d["excluded_incomplete_rows"] += 1
            continue
        group = strata.setdefault(key, len(strata))
        strata_of[i] = group
        encodings[i]["comparison_group"] = group
        repeat_mask, repeat = _masked(row, "repeat_index")
        by_condition[condition].append((group, y, precision[i] or 0.0,
                                        _token(repeat) if repeat_mask else None))
    edges, moments = defaultdict(set), []
    for records in by_condition.values():
        pairs = defaultdict(list)
        for i, (g, y, s, r) in enumerate(records):
            for h, z, t, u in records[i+1:]:
                if r is not None and r == u:
                    d["excluded_duplicate_repeat_pairs"] += 1
                    continue
                value = math.fsum((x-w)**2 for x, w in zip(y, z))/3 - s*s - t*t
                pairs[min(g,h), max(g,h)].append(value)
                d["eligible_pair_count"] += 1
                if g != h:
                    edges[g].add(h)
                    edges[h].add(g)
        if pairs:
            moments.append(pairs)
    d["matched_condition_count"] = len(moments)
    extra = {}
    for component in _connected(edges):
        fit, details = _fit_component(component, moments)
        extra.update(fit)
        d["components"].append(details)
    if not edges:
        return zero, dict(d, reason="no_paired_cross_stratum_contrasts")
    values = [float(extra.get(strata_of.get(i), 0)) if not encodings[i]["precision"]["observed_mask"] else 0.0
              for i in range(len(support))]
    result = reference_tensor.new_tensor(values)
    d["active"] = bool((result > 0).any().item())
    d["reason"] = "supported_relative_variance" if d["active"] else "no_stable_positive_uncovered_contrast"
    return result, d

