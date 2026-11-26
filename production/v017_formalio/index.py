"""Build a receipt-only index, and export six project-native task views per new scene."""
import collections, hashlib, importlib.util, json, os, sys, time, traceback
from pathlib import Path
root=Path(__file__).resolve().parents[1]/"strict_v1"
adapter_file=next((root.parent.parent/"sources").glob("*/任务数据适配/build_tasks.py"))
impl=importlib.util.spec_from_file_location("project_task_adapter",adapter_file)
adapter=importlib.util.module_from_spec(impl)
impl.loader.exec_module(adapter)
def read(p):
    return json.loads(p.read_text())
def write(p,s):
    temp=p.with_name(f".{p.name}.tmp")
    temp.write_text(s);os.replace(temp,p)
def store(p,value):
    write(p,json.dumps(value,indent=2,allow_nan=False)+"\n")
def tables(records,models):
    ordered=sorted(records,key=lambda item:item["dataset"]["scene_id"])
    seen=collections.Counter(item["plan"]["evaluation_splits"]["seen_model_scene_holdout"] for item in ordered)
    brands=sorted({item["plan"]["brand"] for item in ordered})
    labels=[dict(physical_id=item["dataset"]["scene_id"],robot=item["dataset"]["robot_model"],
                 field_count=item["dataset"]["columns"],rows=item["dataset"]["rows"],data_sha256=item["dataset"]["sha256"],
                 dataset_file=item["dataset"]["csv"],brand=item["plan"]["brand"],family=item["plan"]["family"],
                 kinematic_group=item["plan"]["kinematic_group"],native_replay_conditions=item["verification"]["native_replay"],
                 evaluation_splits=item["plan"]["evaluation_splits"],leave_one_brand_out_test_fold=item["plan"]["brand"],parent_fixed_scene_id=item["plan"]["parent_fixed_scene_id"],verified_collision=True,final_eligible=True)
            for item in ordered]
    store(root/"robot_models.json",models)
    store(root/"generation_summary.json",dict(version="production_registry_v4_physics",scene_count=len(ordered),model_count=len(models),
          total_rows=sum(i["rows"] for i in labels),native_replay_conditions=sum(i["native_replay_conditions"] for i in labels),
          expected_mass_conditions=5,poses_per_scene=200,coordinate_frame="scene",splits=dict(seen),brands=brands,
          datasets=[item['dataset'] for item in ordered]))
    write(root/"dataset_index.jsonl","".join(json.dumps(row,separators=(',',':'))+'\n' for row in labels))
    # Brand folds have one excluded brand each. Validation/calibration splits are disjoint within the remaining brands.
    store(root/"brand_folds.json",dict(scope="leave-one-brand-out outer folds; other brands give train/development/calibration by fixed scene split; seen-model test rows from other brands excluded",
          folds={brand:dict(test_brand=brand,remaining_brands=[b for b in brands if b!=brand]) for brand in brands}))
def audit_publish(item,models):
    summary=item["dataset"];fid=summary["scene_id"]
    data=adapter.read_scene(root,root/"scenes"/(fid+".json"),models)
    groups=adapter.pose_groups(data[2],data[3],.5)
    split=item["plan"]["evaluation_splits"]["seen_model_scene_holdout"]
    tasks=[adapter.make_task(data,groups,split,20261117,8,4,0,profile,.5) for profile in adapter.PROFILES]
    for task in tasks:adapter.validate_task(task)
    blob="".join(json.dumps(t,separators=(',',':'),allow_nan=False)+"\n" for t in tasks)
    path=root/"task_views"/(fid+".jsonl")
    write(path,blob)
    store(root/"adapter_receipts"/(fid+".json"),dict(id=fid,model=summary["robot_model"],source_sha256=summary["sha256"],
          rows=len(data[2]),clusters=len(groups),profiles=list(adapter.PROFILES),tasks=len(tasks),split=split,
          task_file=str(path.relative_to(root)),task_sha256=hashlib.sha256(blob.encode()).hexdigest(),adapter_sha256=adapter.digest(adapter_file)))
failed=set()
while not (root/"STOP_INDEX").exists():
    items=[read(p) for p in (root/"receipts").glob("*.json")]
    keys={x["dataset"]["robot_model"] for x in items}
    models={key:read(root/"models"/(key+".json")) for key in keys}
    tables(items,models)
    for item in items:
        fid=item['dataset']['scene_id']
        if fid in failed or (root/"adapter_receipts"/(fid+".json")).exists():continue
        try:audit_publish(item,models)
        except Exception as error:
            traceback.print_exc();failed.add(fid)
            store(root/"adapter_errors"/(fid+".json"),dict(error=repr(error),traceback=traceback.format_exc()))
    print("INDEX",len(items),len(list((root/"adapter_receipts").glob("*.json"))),"adapter_errors",len(failed),flush=True)
    time.sleep(10)
