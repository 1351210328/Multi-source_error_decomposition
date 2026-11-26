"""Exercise the public prepare function produced by the real exporter, on development data."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from inference import export_selected as exporter
from unittest.mock import patch


def f(value, mask):
    return {"value":value, "observed_mask":mask}


def import_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases():
    # (case, location, field, submitted, expect acceptance, normalized, requirement)
    rows = []
    def add(name, side, key, value, mask, accepted, normalized=None, requirement="contract"):
        rows.append((name,side,key,f(value,mask),accepted,normalized,requirement))
    add("observed_zero_mass","load","mass_kg",0,1,True,f(0,1))
    add("list_observed_zero_mass","load","mass_kg",[0],[1],True,f(0,1))
    add("missing_mass_scalar_mask_list","load","mass_kg",None,[0],True,f(None,0))
    add("missing_mass_value_and_mask_lists","load","mass_kg",[None],[0],True,f(None,0))
    add("stale_zero_with_missing_mass_mask","load","mass_kg",[0],[0],False)
    add("negative_payload_mass","load","mass_kg",-0.25,1,False)
    add("boolean_payload_mass","load","mass_kg",True,1,False)
    add("text_payload_mass","load","mass_kg","2.5",1,False)
    add("mass_multiple_scalar_masks","load","mass_kg",0,[1,0],False)
    add("zero_instrument_precision","support","measurement_precision_mm",0,1,True,f(0,1))
    add("missing_precision_list","support","measurement_precision_mm",None,[0],True,f(None,0))
    add("negative_instrument_precision","support","measurement_precision_mm",-0.25,1,False)
    add("nonfinite_instrument_precision","support","measurement_precision_mm",float("nan"),1,False)
    add("boolean_instrument_precision","support","measurement_precision_mm",False,1,False)
    add("numeric_string_instrument_precision","support","measurement_precision_mm","2.5",1,False)
    add("legal_partial_COM_with_known_zero","load","com_flange_mm",[0,None,-3.5],[1,0,1],True,f([0,None,-3.5],[1,0,1]))
    add("COM_stale_hidden_axis","load","com_flange_mm",[0,4,-3.5],[1,0,1],False)
    add("COM_text_axis","load","com_flange_mm",["2.5",None,3],[1,0,1],False)
    add("COM_boolean_axis","load","com_flange_mm",[False,None,3],[1,0,1],False)
    add("legal_partial_joint_offsets","scene","joint_offset_deg",[0,None,2,None,0.25,None],[1,0,1,0,1,0],True,
        f([0,None,2,None,0.25,None],[1,0,1,0,1,0]))
    add("installation_quaternion","scene","installation_rotation_wxyz",[1,0,0,0],1,True,f([1,0,0,0],1))
    add("signed_unit_observed_TCP_quaternion","support","actual_orientation_wxyz",[-1,0,0,0],1,True,f([-1,0,0,0],1))
    add("missing_TCP_quaternion","support","actual_orientation_wxyz",None,0,True,f(None,0))
    add("partial_TCP_quaternion","support","actual_orientation_wxyz",[1,None,0,0],[1,0,1,1],False)
    add("nonunit_TCP_quaternion","support","actual_orientation_wxyz",[2,0,0,0],1,False)
    add("text_quaternion_components","support","actual_orientation_wxyz",["1","0","0","0"],1,False)
    add("zero_repeat_label","support","repeat_index",0,1,True,f(0,1))
    add("list_missing_repeat","support","repeat_index",[None],[0],True,f(None,0))
    add("negative_repeat_breaks_inference","support","repeat_index",-3,1,False)
    add("negative_one_repeat","support","repeat_index",-1,1,False)
    add("noninteger_repeat","support","repeat_index",1.5,1,False)
    add("boolean_repeat","support","repeat_index",True,1,False)
    add("string_repeat","support","repeat_index","7",1,False)
    add("synthetic_alias","support","measurement_method","合成高斯观测",1,True,f("合成高斯观测",1))
    add("laser_alias","support","measurement_method","激光跟踪仪",1,True,f("激光跟踪仪",1))
    add("stereo_alias","support","measurement_method","双目视觉",1,True,f("双目视觉",1))
    add("other_instrument","support","measurement_method","phase-meter-A",1,True,f("phase-meter-A",1))
    add("missing_instrument","support","measurement_method",None,0,True,f(None,0))
    add("nontext_instrument","support","measurement_method",0,1,False)
    add("empty_instrument","support","measurement_method","   ",1,False)
    add("missing_labeled_quality","support","data_quality",None,0,True,f(None,0))
    add("numeric_zero_quality","support","data_quality",0,1,True,f(0,1))
    add("declared_quality_category","support","data_quality","高质量",1,True,f("高质量",1))
    add("opaque_quality_category","support","data_quality","QA-37*",1,True,f("QA-37*",1))
    add("invalid_quality_container","support","data_quality",{},1,False)
    add("boolean_quality","support","data_quality",True,1,False)
    add("infinite_quality","support","data_quality",float("inf"),1,False)
    add("empty_quality","support","data_quality","",1,False)
    add("zero_batch_number","support","batch_token",0,1,True,f(0,1))
    add("opaque_batch_token","support","batch_token","批-七/AA",1,True,f("批-七/AA",1))
    add("missing_batch_token","support","batch_token",None,0,True,f(None,0))
    add("invalid_batch_container","support","batch_token",{"group":"A"},1,False)
    for key in ("measurement_method","data_quality","batch_token"):
        add("singleton_missing_mask_"+key,"support",key,None,[0],True,f(None,0),"singleton_scalar_compatibility")
    for label,side,key,raw in (
        ("nominal_base_text_axis","coordinates","nominal_base_position_mm",["0",0,0]),
        ("commanded_joints_boolean","query","command_joint_deg",[0,0,True,0,0,0]),
        ("target_TCP_text_axis","target","position_mm",["1",2,3]),
        ("target_TCP_quaternion_boolean","target","orientation_wxyz",[True,0,0,0])):
        rows.append((label,side,key,raw,False,None,"contract"))
    return rows


def section(data, location):
    if location == "scene":
        return data["scene"]
    if location == "coordinates": return data["scene"]["coordinate_system"]
    if location == "target": return data["query"][0]["target_pose"]
    if location == "query": return data["query"][0]
    support_row = data["support"][0]
    return support_row if location == "support" else data["load_groups"][support_row["load_group"]]


def readable(x):
    if isinstance(x, float) and (x != x or abs(x) == float("inf")):
        return {"nonfinite_float":str(x)}
    if isinstance(x, dict):
        return {k:readable(v) for k,v in x.items()}
    if isinstance(x, list):
        return [readable(y) for y in x]
    return x


def main(run, destination, archived):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as d:
        pkg = Path(d)
        builder_path = HERE/"archived_validation_before.py" if archived else ROOT/"inference/runtime_validation.py"
        builder = import_from_path("boundary_builder_version",builder_path)
        with patch.object(exporter,"apply_public_validation",builder.apply_public_validation):
            exporter.build(run, pkg)
        sys.path.insert(0,str(pkg))
        try:
            predictor = import_from_path("public_release_entry_under_test",pkg/"predict.py")
            acq = import_from_path("public_release_acquisition_under_test",pkg/"code/acquisition_evidence.py")
        finally:
            sys.path.pop(0)
        path = ROOT/"inference/checks/public_position_only.json"
        source = json.loads(path.read_bytes())
        source["support"] = source["support"][:1]
        source["query"] = source["query"][:1]
        checks = []
        for label,location,key,block,expected,norm,requirement in cases():
            data = deepcopy(source)
            section(data,location)[key] = deepcopy(block)
            original = deepcopy(data)
            try:
                out = predictor.prepare(data)
                accepted, error, normalized = True, None, section(out,location)[key]
                detail = None
                if key in ("measurement_method","data_quality","batch_token"):
                    detail = acq.support_variance(out["support"],torch.empty(0))[1]["rows"][0][key]
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                accepted,error,normalized,detail = False,f"{type(exc).__name__}: {exc}",None,None
            assert readable(data)==readable(original), "prepare modified the caller's input"
            match = accepted == expected and (not accepted or norm is None or normalized == norm)
            entry = {"case":label,"requirement":requirement,"field":key,"input":readable(block),
                     "expected_accept":expected,"accepted":accepted,"matches_expectation":match}
            if accepted:
                entry["normalized"] = readable(normalized)
            else:
                entry["message"] = error
            if detail is not None:
                entry["measurement_encoding"] = detail
            if accepted and not expected and label in ("negative_repeat_breaks_inference","text_quaternion_components"):
                try:
                    result=predictor.FrozenScenePredictor(pkg/"best.pt",pkg/"code").predict(data)
                    entry["forward_outcome"]="completed"
                except Exception as exc:
                    entry["forward_outcome"]=f"{type(exc).__name__}: {exc}"[:250]
            checks.append(entry)
        # Confirm the categorical types remain explicit through prepare -> evidence.
        kinds={r["case"]:r.get("measurement_encoding",{}) for r in checks}
        assert kinds["synthetic_alias"]["kind"]=="synthetic" and kinds["laser_alias"]["kind"]=="laser"
        assert kinds["stereo_alias"]["kind"]=="stereo" and kinds["other_instrument"]["kind"]=="other"
        assert kinds["numeric_zero_quality"]["value"]==0 and kinds["missing_labeled_quality"]["observed_mask"]==0
        assert kinds["declared_quality_category"]["kind"]=="high" and kinds["opaque_quality_category"]["kind"]=="other"
        assert kinds["zero_batch_number"]["kind"]=="nominal" and kinds["opaque_batch_token"]["kind"]=="nominal"
        provenance = json.loads((pkg/"provenance.json").read_bytes())
        report={"scope":"Fresh development export; public prepare boundary with controlled single-field changes",
                "trained_run":run,"development_input":str(path.relative_to(ROOT)),
                "entry_sha256":sha256((pkg/"predict.py").read_bytes()).hexdigest(),
                "entry_builder_sha256":sha256(builder_path.read_bytes()).hexdigest(),
                "builder_under_test":str(builder_path.relative_to(ROOT)),
                "weights_sha256":provenance["weights_sha256"],
                "actual_public_source_sha256":sha256(path.read_bytes()).hexdigest(),"python":sys.executable,
                "torch":str(torch.__version__),"checks":checks,
                "contract_unmet":[r["case"] for r in checks if r["requirement"]=="contract" and not r["matches_expectation"]],
                "singleton_compatibility_unmet":[r["case"] for r in checks if r["requirement"]!="contract" and not r["matches_expectation"]]}
        destination.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
        print(json.dumps({"total":len(checks),"export_hash":report["entry_sha256"],"contract_unmet":report["contract_unmet"],
                          "singleton_compatibility_unmet":report["singleton_compatibility_unmet"]},ensure_ascii=False))


if __name__ == "__main__":
    opts=ArgumentParser()
    opts.add_argument("--run",default="strict_growth_1200_v012_s17")
    opts.add_argument("--output",type=Path,default=HERE/"entrypoint_cases.json")
    opts.add_argument("--archived-before", action="store_true", help="Replay the archived pre-fix builder in a scratch export")
    args=opts.parse_args()
    main(args.run,args.output,args.archived_before)

