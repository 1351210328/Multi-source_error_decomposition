"""Controlled development fixtures only. Run with genshin; writes evidence to development.json."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "inference"))
from acquisition_evidence import support_variance


def field(value):
    return {"value": value, "observed_mask": int(value is not None)}


def synthetic(seed=401, conditions=16, replicates=4):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(conditions):
        center = rng.normal(2, 1, 3)
        for group, sigma in enumerate((0.04, 0.36)):
            for j in range(replicates):
                rows.append({
                    "command_joint_deg": [k*2.0, 23, -1, 8, 7, 4],
                    "target_pose": {"position_mm": [k, 12, 40], "orientation_wxyz": [1,0,0,0]},
                    "load_group": "fixed-public-tool",
                    "total_position_error_mm": (center+rng.normal(0, sigma, 3)).tolist(),
                    "measurement_method": field(("激光跟踪仪", "双目视觉")[group]),
                    "data_quality": field(None), "batch_token": field(None),
                    "measurement_precision_mm": field(None), "repeat_index": field(group*replicates+j)
                })
    return rows


def check(rows, dtype=torch.float64):
    orig = copy.deepcopy(rows)
    out, info = support_variance(rows, torch.empty(0, dtype=dtype))
    assert rows == orig and out.shape == (len(rows),) and out.dtype == dtype
    assert torch.isfinite(out).all() and (out >= 0).all() and info["active"] == bool((out > 0).any())
    assert info["active"] or torch.equal(out, torch.zeros_like(out))
    json.dumps(info, allow_nan=False)
    return out.numpy(), info


def exact_zero(rows, reason=None):
    values, info = check(rows)
    assert not np.count_nonzero(values) and not info["active"]
    if reason: assert info["reason"] == reason, info
    return info


def changed(rows, name, values):
    result = copy.deepcopy(rows)
    for i,row in enumerate(result):
        row[name] = field(values[i % len(values)])
    return result


def main():
    rows = synthetic()
    y, fit = check(rows)
    slow = np.array([row["measurement_method"]["value"] == "双目视觉" for row in rows])
    assert np.all(y[~slow] == 0) and np.all(y[slow] > 0.03)
    method = lambda r: r["measurement_method"]["value"]
    swapped = copy.deepcopy(rows)
    for row in swapped:
        row["measurement_method"] = field("laser tracker" if method(row) == "双目视觉" else "stereo_vision")
    z, _ = check(swapped)
    np.testing.assert_array_equal(y, z)
    rng = np.random.default_rng(211)
    perm = rng.permutation(len(rows))
    z, _ = check([rows[i] for i in perm])
    np.testing.assert_allclose(y[perm], z, atol=1e-12, rtol=0)

    # Replace public labels by opaque equalities; renaming IDs preserves the full per-row encoding.
    blank = changed(rows,"measurement_method",[None])
    batches = changed(blank,"batch_token",["exp/0007"]*4+["007"]*4)
    batches2 = changed(blank,"batch_token",["86753090"]*4+[0]*4)
    a, ainfo = check(batches)
    b, binfo = check(batches2)
    np.testing.assert_array_equal(y,a)
    np.testing.assert_array_equal(a,b)
    assert ainfo == binfo
    quality = changed(blank,"data_quality",["A?"]*4+["B?"]*4)
    q, qinfo = check(quality)
    np.testing.assert_array_equal(y,q)
    assert qinfo["rows"][0]["data_quality"]["equality_group"] != qinfo["rows"][4]["data_quality"]["equality_group"]
    opaque = changed(blank,"measurement_method",["instrument A"]*4+["instrument B"]*4)
    np.testing.assert_array_equal(check(opaque)[0],y)
    known_quality = changed(blank,"data_quality",["低"]*4+["high"]*4)
    np.testing.assert_array_equal(check(known_quality)[0],y)
    numeric = changed(blank,"data_quality",[100]*4+[0]*4)
    np.testing.assert_array_equal(check(numeric)[0],y)
    assert check(numeric)[1]["rows"][4]["data_quality"] == {"observed_mask":1,"kind":"numeric","value":0.0}
    qmiss = copy.deepcopy(numeric)
    qmiss[4]["data_quality"] = {"value":1000, "observed_mask":0}
    qmiss[5]["data_quality"] = field({"unrecognized":1})
    qm, di = check(qmiss)
    assert qm[4] == qm[5] == 0 and di["excluded_incomplete_rows"] == 2
    assert di["rows"][4]["data_quality"] == {"observed_mask":0,"kind":"missing"}
    assert di["rows"][5]["data_quality"] == {"observed_mask":1,"kind":"invalid"}

    controls = {}
    mixed = changed(rows,"measurement_method",["synthetic_gaussian_observation", None, "unknown", "合成高斯观测"])
    off = exact_zero(mixed,"no_contrast_between_known_acquisition_levels")
    assert [r["measurement_method"] for r in off["rows"][:4]] == [
        {"observed_mask":1,"kind":"synthetic"},{"observed_mask":0,"kind":"missing"},
        {"observed_mask":1,"kind":"unspecified"},{"observed_mask":1,"kind":"synthetic"}]
    controls["synthetic_and_missing"] = off["reason"]
    controls["all_metadata_missing"] = exact_zero(blank)["reason"]
    controls["empty_support"] = exact_zero([])["reason"]
    controls["one_method_even_with_repeats"] = exact_zero(changed(rows,"measurement_method",["laser"]))["reason"]
    pairing = copy.deepcopy(rows)
    for i, row in enumerate(pairing): row["command_joint_deg"][0] += i*0.000001
    controls["different_configurations"] = exact_zero(pairing,"no_paired_cross_stratum_contrasts")["reason"]
    opaque_load = copy.deepcopy(rows)
    for i, row in enumerate(opaque_load): row["load_group"] = f"unknown_load_{i}"
    controls["different_load"] = exact_zero(opaque_load,"no_paired_cross_stratum_contrasts")["reason"]
    only_two = synthetic(403,2)
    controls["two_matched_conditions"] = exact_zero(only_two)["components"][0]["reason"]
    rank_def = synthetic(409,16,1)
    rd = exact_zero(rank_def)
    controls["only_cross_pairs"] = rd["components"][0]["reason"]
    assert rd["components"][0]["rank"] == 1
    dup = changed(rows,"repeat_index",[1])
    dd = exact_zero(dup)
    assert dd["excluded_duplicate_repeat_pairs"] > 0
    controls["identical_arrival_ids"] = dd["reason"]
    given = changed(rows,"measurement_precision_mm",[0.0])
    controls["all_supplied_precision"] = exact_zero(given)["reason"]

    partial = copy.deepcopy(rows)
    for i in range(4,len(rows),8): partial[i]["measurement_precision_mm"] = field(0.1)
    p, pi = check(partial)
    assert pi["active"] and np.all(p[4::8] == 0) and np.all(p[5::8] > 0)
    # A metrology precision that fully accounts for the larger observed variance removes excess.
    accounted = copy.deepcopy(rows)
    for i in np.where(slow)[0]: accounted[i]["measurement_precision_mm"] = field(0.36)
    controls["no_duplicate_instrument_variance"] = exact_zero(accounted)["reason"]
    qneg = copy.deepcopy(rows)
    for i in range(0,len(rows),2): qneg[i]["target_pose"]["orientation_wxyz"]=[-1,0,0,0]
    np.testing.assert_array_equal(check(qneg)[0],y)
    equal_seed_results = []
    for seed in (3,17,41,57,83):
        yy, stat = check(synthetic(seed), torch.float32)
        assert yy[slow].min() > 0 and yy[~slow].max() == 0
        equal_seed_results.append({"seed":seed, "excess_laser_mm2":float(yy[~slow].max()),
                                   "excess_stereo_mm2":float(yy[slow].min())})
    official_example = json.loads((ROOT/"inference/checks/public_position_only.json").read_text())
    controls["public_position_only_support"] = exact_zero(official_example["support"])["reason"]
    report={"scope":"controlled synthetic repeated measurements and public development example only",
            "python":sys.version.split()[0], "torch":str(torch.__version__), "scipy":scipy.__version__,
            "numpy":np.__version__, "interpreter":sys.executable,
            "source_sha256":hashlib.sha256((ROOT/"inference/acquisition_evidence.py").read_bytes()).hexdigest(),
            "seed":401, "known_sigmas_mm":[0.04,0.36],
            "theoretical_variance_contrast_mm2":0.36**2-0.04**2,
            "observations":len(rows), "conditions":16, "independent_repeats_per_stratum_per_condition":4,
            "fit":{"case":fit["reason"], "matched_conditions":fit["matched_condition_count"],
                   "pair_count_descriptive":fit["eligible_pair_count"], "details":fit["components"]},
            "extra_seed_direction_checks":equal_seed_results,"exact_zero_checks":controls,
            "invariances":["category name/Chinese alias","opaque batch renaming","support permutation",
                           "unknown quality/method equality only","numeric quality unordered","target quaternion sign"],
            "precision_preserved":"authoritative non-null rows receive zero excess even when same stratum learns positive excess on other rows",
            "explicit_masks":"numeric zero / masked stale / unsupported opaque container / synthetic / missing / unspecified"}
    (HERE/"development.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps(report,ensure_ascii=False,allow_nan=False))

if __name__ == "__main__":
    main()

