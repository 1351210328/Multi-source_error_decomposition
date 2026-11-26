"""Controlled, independent synthetic repetitions; never reads private labels or old real records."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"inference"))
from feedback_evidence import support_variance


def f(v):
    return {"observed_mask":int(v is not None),"value":v}


def make(seed,mode,conditions=16):
    rng=np.random.default_rng(seed); rows=[]
    offsets=np.array([-.24,-.12,-.06,0.,0.,.06,.12,.24])
    for c in range(conditions):
        order=rng.permutation(len(offsets))
        cmd=[float(176+c*.25),2.,-14.,8.,-35.,0.]
        center=rng.normal(0,3,3)
        for j,x in enumerate(offsets[order]):
            if mode=="association":
                sigma=np.sqrt(.04**2+1.6*x*x)
                location=center
            elif mode=="mean_response":
                sigma=.015; location=center+x*np.array([1.4,-1.1,1.5])
            elif mode=="inverse":
                sigma=np.sqrt(.04**2+1.6*(.24**2-x*x))
                location=center
            else:
                sigma=.04+.035*(c%4); location=center
            reading=cmd[0]+x+100.*(c%3)
            rows.append({"command_joint_deg":list(cmd),
                         "target_pose":{"position_mm":[12.,c,50.],"orientation_wxyz":[1.,0.,0.,0.]},
                         "load_group":"loadA","total_position_error_mm":(location+rng.normal(0,sigma,3)).tolist(),
                         "joint_feedback_deg":{"observed_mask":[1,0,0,0,0,0],"value":[float(reading),None,None,None,None,None]},
                         "measurement_method":f("public-A"),"data_quality":f(None),"measurement_precision_mm":f(None),
                         "batch_token":f("07"),"repeat_index":f(100+j)})
    return rows


def compute(rows,dtype=torch.float64):
    original=deepcopy(rows); reference=torch.ones(3,dtype=dtype)
    a,d=support_variance(rows,reference)
    assert rows==original and a.dtype==dtype and a.device==reference.device and a.shape==(len(rows),)
    assert torch.isfinite(a).all() and (a>=0).all() and d["active"]==bool((a>0).any().item())
    assert d["active"] or torch.equal(a,torch.zeros_like(a))
    json.dumps(d,allow_nan=False)
    return a.numpy(),d


def inactive(rows,label):
    a,d=compute(rows)
    assert not d["active"] and np.count_nonzero(a)==0,(label,d["strata"])
    return {"active":False,"tested_strata":d["tested_strata"],"strata":d["strata"],
            "excluded":d["excluded_rows_by_reason"]}


def main():
    rows=make(19,"association"); a,d=compute(rows)
    assert d["active"] and d["strata"][0]["contrast_rank"]==1
    mainfit=d["strata"][0]
    checks={}
    # Physical zero can be redefined separately at each pose. Store readings modulo
    # a turn and give individual records different arbitrary full-turn lifts.
    shifted=deepcopy(rows)
    for i,r in enumerate(shifted):
        c=i//8
        v=r["joint_feedback_deg"]["value"][0]+89.75*(c%5)-179.8
        r["joint_feedback_deg"]["value"][0]=((v+180)%360)-180.+360.*((i%3)-1)
    b,bd=compute(shifted)
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-12)
    assert mainfit["permutation_p"]==bd["strata"][0]["permutation_p"]
    metadata=deepcopy(rows)
    for r in metadata:
        r["repeat_index"]["value"]=7231-7*r["repeat_index"]["value"]
        r["load_group"]="arbitrary load name";r["batch_token"]=f(0)
        r["measurement_method"]=f("second arbitrary spelling")
    b,md=compute(metadata)
    np.testing.assert_array_equal(a,b); assert md==d
    rng=np.random.default_rng(113); perm=rng.permutation(len(rows))
    b,pd=compute([rows[i] for i in perm])
    np.testing.assert_array_equal(a[perm],b)
    assert mainfit==pd["strata"][0]
    changed_mask=deepcopy(rows)
    for r in changed_mask:
        fdb=r["joint_feedback_deg"]
        fdb["observed_mask"]=[0,0,1,0,0,0]
        fdb["value"]=[None,None,fdb["value"][0],None,None,None]
    b,md=compute(changed_mask); np.testing.assert_array_equal(a,b)
    # Mask identity is separate from the values; a bad/isolated reading does not
    # inherit another axis set's evidence if it cannot form its own repeat cell.
    rare=deepcopy(rows)
    rare[0]["joint_feedback_deg"]=changed_mask[0]["joint_feedback_deg"]
    b,md=compute(rare); assert md["active"] and b[0]==0
    assert md["rows"][0]["observed_axes"]==[3]
    known=deepcopy(rows)
    for i in range(6,len(known),8): known[i]["measurement_precision_mm"]=f(0.)
    b,kd=compute(known)
    assert kd["active"] and np.count_nonzero(b[6::8])==0 and max(b)>0
    known_all=deepcopy(rows)
    for r in known_all:r["measurement_precision_mm"]=f(.12)
    checks["supplied_precision_is_authoritative"]=inactive(known_all,"known precision")
    none=deepcopy(rows)
    for r in none:r["joint_feedback_deg"]=f(None)
    checks["missing_feedback"]=inactive(none,"missing")
    for key,delta in (("all_known_zero",0.),("unknown_constant_offset_per_pose",1.7)):
        same=deepcopy(rows)
        for i,r in enumerate(same):
            q=list(r["command_joint_deg"]); q[0]+=delta*(i//8)
            r["joint_feedback_deg"]={"value":q,"observed_mask":1}
        checks[key]=inactive(same,key)
    partial=deepcopy(rows)
    for r in partial:
        r["joint_feedback_deg"]["value"][0]=r["command_joint_deg"][0]
    checks["partial_known_zero"]=inactive(partial,"partial zero")
    two=[r for i,r in enumerate(rows) if i%8<2]
    checks["two_arrivals_per_condition"]=inactive(two,"two arrivals")
    checks["four_informative_conditions"]=inactive(make(19,"association",4),"few conditions")
    dup=deepcopy(rows)
    for r in dup:r["repeat_index"]=f(1)
    checks["duplicate_arrival_numbers"]=inactive(dup,"duplicate")
    noid=deepcopy(rows)
    for r in noid:r["repeat_index"]=f(None)
    checks["missing_independent_arrival_id"]=inactive(noid,"no ID")
    different=deepcopy(rows)
    for i,r in enumerate(different):r["load_group"]=f"load-{i}"
    checks["distinct_loads"]=inactive(different,"different loads")
    methods=deepcopy(rows)
    for i,r in enumerate(methods):r["batch_token"]=f(i)
    checks["different_acquisition_cells"]=inactive(methods,"different acquisition cells")
    for r in methods:r["batch_token"]=f("shared")
    for i,r in enumerate(methods):r["command_joint_deg"][0]+=i*.000001
    checks["nearly_equal_commands"]=inactive(methods,"nonidentical commands")
    same_radius=deepcopy(rows)
    for i,r in enumerate(same_radius):
        r["joint_feedback_deg"]["value"][0]=r["command_joint_deg"][0]+(-.25 if i%8<4 else .25)
    checks["nonconstant_angle_but_identical_dispersion_rank_zero"]=inactive(same_radius,"rank zero")
    foreign=deepcopy(rows)
    for r in foreign:
        v=r["joint_feedback_deg"]["value"][0]
        r["joint_feedback_deg"]={"observed_mask":[0,1,0,0,0,0],"value":[None,v,None,None,None,None]}
    _,twod=compute(rows+foreign)
    assert twod["tested_strata"]==2 and all(s["one_sided_threshold"]==.005 and s["active"] for s in twod["strata"])
    checks["no_support"]=inactive([],"empty")
    checks["inverse_association"]=inactive(make(3,"inverse"),"opposite direction")
    nullseed={}; positive=[]
    for seed in range(100,200):
        _,d0=compute(make(seed,"independent",8))
        nullseed[str(seed)]={"active":d0["active"],"p":d0["strata"][0].get("permutation_p"),
                             "reason":d0["strata"][0]["reason"]}
    for seed in (3,17,41,57,83):
        rr=make(seed,"association",8)
        yy,stat=compute(rr,torch.float32)
        assert stat["active"],(seed,stat["strata"])
        # More spread in public feedback within each condition gives greater additional dispersion.
        high=[];low=[]
        for i,row in enumerate(stat["rows"]):
            if row["relative_spread_deg2"]==0:low.append(yy[i].item())
            if row["relative_spread_deg2"]>.05:high.append(yy[i].item())
        assert max(low)==0 and min(high)>0
        positive.append({"seed":seed,"stratum":stat["strata"][0],"high_mean_mm2":float(np.mean(high)),"low_max_mm2":max(low)})
    yy,meanonly=compute(make(17,"mean_response"))
    assert meanonly["active"],"A repeat mean response can also produce a dispersion association"
    public=ROOT/"inference/checks/public_position_only.json"
    example=json.loads(public.read_bytes())
    checks["official_public_support"]=inactive(example["support"],"reference domain")
    false_positives=sum(r["active"] for r in nullseed.values())
    out={"scope":"Controlled uncalibrated support feedback only; no test use, no fit to robot labels.",
         "source_sha256":sha256((ROOT/"inference/feedback_evidence.py").read_bytes()).hexdigest(),
         "script_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"python":sys.executable,
         "torch":str(torch.__version__),"numpy":np.__version__,"main_seed":19,
         "synthetic_generator":"8 distinct arrivals per condition, signed angle offsets [-.24,-.12,-.06,0,0,.06,.12,.24] deg randomly permuted; per-axis XYZ variance .04²+1.6*offset² in the positive control",
         "two_axis_patterns_family_thresholds":[s["one_sided_threshold"] for s in twod["strata"]],
         "expected_slope":1.4,"main_fit":mainfit,"positive_64_records":positive,
         "independent_null_64_records":{"active":false_positives,"draws":len(nullseed),"outcomes":nullseed},
         "mean_shift_only":meanonly["strata"][0],"exact_zero_controls":checks,
         "invariances":["arbitrary offset per condition + modulo 360 and independent turn lifts",
                        "arrival number, load group, batch and instrument bijections",
                        "row permutation","relocation to another consistent visible axis subset"],
         "scope_checks":["known zero precision rows exactly protected","ineligible singleton mask never inherits evidence",
                         "one-sided familywise threshold applied only for candidate strata; active false is exact tensor zero",
                         "independent null seeds all retained regardless of outcome"]}
    (HERE/"development.json").write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({"source":out["source_sha256"],"main":mainfit,"positive_seeds":len(positive),
         "controlled_nulls_active":false_positives,"negative_controls":len(checks),"mean_shift_only":meanonly["active"]}))

if __name__=="__main__": main()

