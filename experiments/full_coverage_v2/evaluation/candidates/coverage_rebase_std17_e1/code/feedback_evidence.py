"""Within-condition, repeat-supported positional dispersion associated with joint feedback."""
from collections import Counter, defaultdict
import math
from numbers import Real

import numpy as np


MIN_CONDITIONS = 5
PERMUTATIONS = 1023
FAMILY_ALPHA = 0.01
MIN_SPREAD_DEG2 = 1e-12


def _number(v):
    if isinstance(v, bool) or not isinstance(v, Real):
        return False
    try:
        return math.isfinite(float(v))
    except (OverflowError, ValueError):
        return False


def _vector(value, size):
    if not isinstance(value, (list, tuple)) or len(value) != size or not all(_number(v) for v in value):
        return None
    return tuple(map(float, value))


def _masked_scalar(row, field):
    block = row.get(field, {})
    if not isinstance(block, dict):
        return None, None
    mask, value = block.get("observed_mask"), block.get("value")
    if isinstance(mask, list) and len(mask) == 1:
        mask = mask[0]
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if mask == 0 and value is None:
        return 0, None
    if mask == 1 and value is not None:
        return 1, value
    return None, None


def _nominal(value):
    if isinstance(value, str) and value.strip():
        return ("s", value)
    if _number(value):
        return ("n", value)
    return None


def _acquisition(row):
    # Public acquisition labels only stratify matched repeat cells, never rank a device or ID.
    values = []
    for field in ("measurement_method", "data_quality", "batch_token"):
        flag, value = _masked_scalar(row, field)
        if flag is None or (flag and _nominal(value) is None):
            return None
        values.append(("missing",) if not flag else _nominal(value))
    return tuple(values)


def _condition(row):
    q = _vector(row.get("command_joint_deg"), 6)
    pose = row.get("target_pose")
    token = _nominal(row.get("load_group"))
    if q is None or token is None or not isinstance(pose, dict):
        return None
    p = _vector(pose.get("position_mm"), 3)
    w = _vector(pose.get("orientation_wxyz"), 4)
    if p is None or w is None or not any(w):
        return None
    if next(a for a in w if a) < 0:
        w = tuple(-a for a in w)
    return q, p, w, token


def _feedback(row):
    field = row.get("joint_feedback_deg")
    if not isinstance(field, dict):
        return (), None
    mask, value = field.get("observed_mask"), field.get("value")
    if mask == 0 and value is None:
        return (), []
    if mask == 1:
        mask = [1]*6
    if not isinstance(mask, list) or len(mask) != 6 or any(m not in (0, 1) for m in mask):
        return (), None
    if not isinstance(value, list) or len(value) != 6:
        return (), None
    if any((m and not _number(v)) or (not m and v is not None) for m,v in zip(mask,value)):
        return (), None
    axes = tuple(i for i,m in enumerate(mask) if m)
    return axes, [float(value[i]) for i in axes]


def _cell(rows):
    # A repeated arrival ID is ambiguous. Exclude all its copies, independent of input order.
    counts = Counter(r[1] for r in rows)
    clean = sorted((r for r in rows if counts[r[1]] == 1),key=lambda r:(r[3],r[2]))
    duplicates = len(rows)-len(clean)
    if len(clean) < 3:
        return None, duplicates, "fewer_than_three_distinct_arrivals"
    indices, _, angles, xyz = zip(*clean)
    a, p = np.array(angles), np.array(xyz)
    # Wrapping each reading first avoids large integer-turn offsets in the subtraction.
    a = np.remainder(a, 360.)
    d = np.remainder(a[:,None,:]-a[None,:,:]+180.,360.)-180.
    # Sub-nanodegree float residue is below the resolution of this diagnostic.
    d = np.round(d,9)
    n = len(a)
    z = np.sum(d*d,axis=(1,2))/((n-1)*a.shape[1])
    excess = z-z.min()
    if excess.max() <= MIN_SPREAD_DEG2:
        return None, duplicates, "constant_within_condition_feedback_dispersion"
    zz = z-z.mean()
    with np.errstate(over="ignore",invalid="ignore"):
        dp = p[:,None,:]-p[None,:,:]
        moments = np.square(dp).sum(2)/3.
        responses = moments.sum(1)
    if not np.isfinite(responses).all():
        return None, duplicates, "nonfinite_observation_moment"
    pairs = n*(n-1)/2
    r = (responses-responses.mean())/pairs
    denominator = (n-2)*float(zz@zz)/pairs
    return {"rows":indices,"excess":excess,"z":zz,"r":r,"denominator":denominator,
            "numerator":float(zz@r)}, duplicates, None


def _estimate(cells, alpha):
    # Sort using only the two marginal multisets. Renaming a category, batch, load
    # or arrival cannot affect the random permutations, nor can input row order.
    cells = sorted(cells, key=lambda c: (len(c["z"]),tuple(sorted(c["z"])),tuple(sorted(c["r"]))))
    n = len(cells)
    num = np.array([c["numerator"] for c in cells])
    den = np.array([c["denominator"] for c in cells])
    numerator, denominator = math.fsum(num), math.fsum(den)
    diag = {"active":False,"physical_conditions":n,"contrast_rank":1,
            "fixed_effect_design_rank":n+1,"one_sided_threshold":alpha}
    if n < MIN_CONDITIONS:
        return 0.,dict(diag, reason="too_few_independent_conditions")
    keep_den = np.array([math.fsum(den[j] for j in range(n) if j!=i) for i in range(n)])
    if denominator <= 0 or np.min(keep_den) <= 0:
        return 0.,dict(diag, reason="rank_lost_when_dropping_condition")
    slope = numerator/denominator
    if not math.isfinite(slope) or slope <= 0:
        return 0.,dict(diag,reason="no_positive_direction")
    loo = (numerator-num)/keep_den
    se = float(np.sqrt((n-1)/n * np.sum((loo-loo.mean())**2)))
    lower = min(slope-2*se,float(loo.min()))
    diag.update(slope_mm2_per_deg2=slope,cluster_jackknife_se=se,min_delete_one_slope=float(loo.min()))
    if not math.isfinite(lower) or lower<=0:
        return 0.,dict(diag,reason="unstable_across_conditions")
    null_scores = np.zeros(PERMUTATIONS)
    rng = np.random.default_rng(11579)
    for c in cells:
        zsort, rsort = np.sort(c["z"]), np.sort(c["r"])
        order = np.argsort(rng.random((PERMUTATIONS,len(zsort))),axis=1)
        null_scores += np.sum(zsort[order]*rsort[None,:],axis=1)
    # Include ties and tiny floating-point discrepancies at ties conservatively.
    tol = 1.e-13*max(abs(numerator),float(np.max(np.abs(null_scores))),1.e-15)
    p = (1+int(np.count_nonzero(null_scores >= numerator-tol)))/(PERMUTATIONS+1)
    diag["permutation_p"] = p
    if p > alpha:
        return 0.,dict(diag,reason="no_conditional_permutation_evidence")
    return lower, dict(diag,active=True,reason="positive_within_condition_repeat_association",
                       conservative_slope_mm2_per_deg2=lower)


def support_variance(support, reference_tensor):
    """Return N extra per-axis XYZ dispersions (mm²) and JSON-serializable diagnostics.

    This weight is restricted to independently identified repeat arrivals at
    the same command, load, visible feedback axes and public acquisition stratum.
    A supplied precision is authoritative. No learned weights or hidden state.
    """
    zero = reference_tensor.new_zeros(len(support))
    groups, flags, skipped = defaultdict(lambda:defaultdict(list)), [], Counter()
    for i,row in enumerate(support):
        axes, angles = _feedback(row)
        flag = {"observed_axes":[j+1 for j in axes]}
        flags.append(flag)
        if not axes:
            skipped["feedback_missing_or_invalid"] += 1
            continue
        pm, precision = _masked_scalar(row,"measurement_precision_mm")
        if pm != 0:
            skipped["supplied_or_invalid_precision"] += 1
            continue
        mask, arrival = _masked_scalar(row,"repeat_index")
        if mask != 1 or not _number(arrival) or arrival<0 or not float(arrival).is_integer():
            skipped["no_independent_arrival_id"] += 1
            continue
        cond, acq = _condition(row), _acquisition(row)
        y = _vector(row.get("total_position_error_mm"),3)
        if cond is None or acq is None or y is None:
            skipped["invalid_condition_or_observation"] += 1
            continue
        groups[(axes,acq)][cond].append((i,arrival,angles,y))
    candidates, stats = [], []
    for (axes,_),conditions in groups.items():
        valid = []
        for records in conditions.values():
            cell, duplicates, reason = _cell(records)
            skipped["duplicate_arrival_rows"] += duplicates
            if cell is None:
                skipped[reason] += len(records)-duplicates
            else:
                valid.append(cell)
                for i,z in zip(cell["rows"],cell["excess"]):
                    flags[i]["relative_spread_deg2"] = float(z)
        info = {"observed_axes":[j+1 for j in axes],"physical_conditions":len(valid),"active":False}
        if len(valid)>=MIN_CONDITIONS:
            candidates.append((valid,info))
        else:
            stats.append(dict(info,reason="too_few_independent_informative_conditions"))
    extras = np.zeros(len(support))
    alpha = FAMILY_ALPHA/max(1,len(candidates))
    for valid,info in candidates:
        slope,result = _estimate(valid,alpha)
        stats.append(dict(info,**result))
        if slope>0:
            for cell in valid:
                extras[list(cell["rows"])]=slope*cell["excess"]
    out = reference_tensor.new_tensor(extras)
    if not bool(out.isfinite().all().item()):
        out=zero
        skipped["cast_out_of_range"]=1
        for s in stats:s["active"]=False
    active=bool((out>0).any().item())
    diag={"active":active,"reason":"repeat_dispersion_supported" if active else "no_supported_repeat_dispersion",
          "rows":flags,"strata":stats,"tested_strata":len(candidates),"excluded_rows_by_reason":dict(skipped),
          "permutations":PERMUTATIONS,"family_alpha":FAMILY_ALPHA}
    return out if active else zero,diag

