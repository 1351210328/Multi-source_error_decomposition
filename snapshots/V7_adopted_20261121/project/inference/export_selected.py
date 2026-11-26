"""Export one immutable shared model and validate its standalone public-input CLI in a fresh interpreter."""
from argparse import ArgumentParser
import ast
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"production"),str(ROOT/"experiments"/"v001")]
from audit.training_partitions import verify_completed
from cohort import stratified
from fast_scene import load_scene
from inference.predict import FrozenScenePredictor
from inference.runtime_schema import apply_acquisition_contract
from inference.runtime_validation import apply_public_validation
from inference.runtime_feedback import apply_feedback_contract
import torch


def digest(p):return sha256(p.read_bytes()).hexdigest()


def local_dependencies(folder):
    included=set();todo={"model"}
    while todo:
        stem=todo.pop();file=folder/(stem+".py")
        if stem in included:continue
        included.add(stem)
        for line in ast.walk(ast.parse(file.read_text())):
            if isinstance(line,ast.Import):
                targets=[alias.name for alias in line.names]
            elif isinstance(line,ast.ImportFrom) and line.module:
                targets=[line.module]
            else:continue
            for module in targets:
                dep=module.split(".")[0]
                if dep not in included and (folder/(dep+".py")).exists():todo.add(dep)
    return [folder/(stem+".py") for stem in sorted(included)]


def build(name,save_to):
    run=ROOT/"runs"/name;proof=verify_completed(run)
    source=run/"code"
    (save_to/"code").mkdir()
    for file in local_dependencies(source):shutil.copy2(file,save_to/"code"/file.name)
    trained_sources={p.name:digest(p) for p in sorted((save_to/"code").glob("*.py"))}
    contract=apply_acquisition_contract(save_to/"code")
    feedback_contract=apply_feedback_contract(save_to/"code")
    shutil.copy2(run/"best.pt",save_to/"best.pt")
    for file in ("predict.py","observability.py"):shutil.copy2(ROOT/"inference"/file,save_to/file)
    apply_public_validation(save_to/"predict.py")
    contract["entrypoint_trained_domain_sha256"]=digest(ROOT/"inference"/"predict.py")
    contract["entrypoint_release_sha256"]=digest(save_to/"predict.py")
    contract["entrypoint_builder_sha256"]=digest(ROOT/"inference"/"runtime_validation.py")
    shutil.copy2(ROOT/"experiments/acquisition_evidence_v1/DESIGN.md",save_to/"采集字段证据.md")
    reg=ROOT/"experiments/public_metadata_v1/registration.json"
    if reg.is_file():shutil.copy2(reg,save_to/"acquisition_registration.json")
    amendment=reg.with_name("boundary_amendment.json")
    if amendment.is_file():shutil.copy2(amendment,save_to/"boundary_amendment.json")
    feedback_root=ROOT/"experiments/public_feedback_v1"
    for source,dest in ((feedback_root/"registration.json","feedback_registration.json"),(feedback_root/"PROTOCOL.md","关节反馈字段说明.md")):
        if source.is_file():shutil.copy2(source,save_to/dest)
    shutil.copy2(ROOT/"manifests"/"genshin_network_environment.json",save_to/"environment.json")
    config={"run":name,"training_audit":proof,"raw_output_units":["mm","degree rotvec"],"weights_sha256":digest(save_to/"best.pt"),
            "source_during_training":trained_sources,"runtime_contract":contract,"runtime_feedback_contract":feedback_contract,
            "source":{p.name:digest(p) for p in sorted((save_to/"code").glob("*.py"))}}
    (save_to/"provenance.json").write_text(json.dumps(config,indent=2)+"\n")
    inventory=json.loads((ROOT/"experiments"/"scale_plan_v1"/"strict_growth_1200"/"physical_cohort.json").read_bytes())
    sid=stratified(inventory["entries"],"development",1,1799)[0]
    scene=load_scene(sid,"scene",root=Path(inventory["physical_root"]))
    public=scene.sample_task(n_support=16,n_query=3,profile="mixed",seed=29,support_poses=8)["inputs"]
    example=save_to/"example.json";example.write_text(json.dumps(public,indent=2)+"\n")
    expected=FrozenScenePredictor(run/"best.pt").predict(public)
    result=save_to/"example_prediction.json"
    cmd=[sys.executable,str(save_to/"predict.py"),"--checkpoint",str(save_to/"best.pt"),"--input",str(example),"--output",str(result)]
    subprocess.run(cmd,cwd=save_to,stdout=subprocess.DEVNULL,check=True,env=dict(os.environ,PYTHONPATH=""))
    actual=json.loads(result.read_bytes())
    if actual.keys()!=expected.keys():raise ValueError("Standalone deployment changed the schema")
    import numpy as np
    for a,e in zip(actual["query"],expected["query"]):
        if a["query_index"]!=e["query_index"] or a["load_group"]!=e["load_group"]:raise ValueError("Standalone query identity changed")
        funcs=[(a["total"],e["total"]),*[(v,e["contributions"][s]) for s,v in a["contributions"].items()]]
        for av,ev in funcs:
            for k in av:
                if not np.allclose(av[k],ev[k],atol=2e-6,rtol=1e-6):raise ValueError("Standalone prediction mismatch")
    if actual["completion"]!=expected["completion"]:raise ValueError("Standalone completion changed")
    (save_to/"使用说明.md").write_text("\n".join([f"# 固定现场推理包 {name}","",
       "从项目根目录运行以下命令；示例输入只含可公开给模型的支持观测与查询条件。将输入文件换为同结构的现场记录即可使用。","",
       "```bash",f"scripts/network_python deployment/{name}/predict.py --checkpoint deployment/{name}/best.pt --input deployment/{name}/example.json","```","",
       "每条新查询得到总位置/姿态与四类来源的位置/姿态贡献。所有位置均以mm计，姿态误差使用声明坐标系中的旋转向量，单位为度。负载以kg计，质心在法兰系中以mm计。可空字段同时提供value与observed_mask，已知零值保留。公开补全记录区分observed、imputed和unresolved。","",
       "如同一现场需分批查询，可以长驻 FrozenScenePredictor 实例：首批使用 condition(public) 获取支持风险缓存，后续 predict(public, support_cache=cache)。缓存绑定支持记录、模型实例与权重，更新现场观测后应重新构造缓存。一次调用内部包含物理求解与反事实计算，部署期间保持权重固定。","",
       "测量方式、质量与批次各自带有已观测标记。若同一姿态、同一负载下有跨类别的独立重复观测，推理包可以估计各组的相对位置离散程度，并用于缺精度记录的加权。已知测量精度优先采用输入值。证据条件及开发验证见《采集字段证据.md》。正式仿真和既有实测均缺乏跨仪器对照，其指标只覆盖其中的单一或缺失类别。","",
       "可选的六轴反馈以度为单位，支持逐轴缺失。独立到位的重复记录可以为同一工况的反馈变化和末端离散度提供证据；证据足够时，推断会调整相应位置观测的权重。仅报告反馈等于指令、固定角零偏或缺少重复时，无法凭该字段确定各物理来源。见关节反馈字段说明。","",
       "environment.json 给出用于复现的环境。provenance.json 包含训练分区审计及代码指纹。example_prediction.json 为打包后在新的Python进程中实际运行得到的示例输出。"])+"\n")
    files={str(p.relative_to(save_to)):digest(p) for p in save_to.rglob("*") if p.is_file()}
    (save_to/"manifest.json").write_text(json.dumps({"run":name,"files":files},indent=2)+"\n")


def main(preview):
    if Path(sys.executable).parent.parent.name!="genshin":raise EnvironmentError("Use genshin")
    torch.set_num_threads(2)
    if preview:
        with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as tmp:build(preview,Path(tmp))
        print("Validated portable predictor and masked public output");return
    selection=ROOT/"experiments"/"final_protocol_v1"/"selected.json"
    while not selection.exists():time.sleep(30)
    spec=json.loads(selection.read_bytes());name=spec["run"]
    if verify_completed(ROOT/"runs"/name)!=spec["audit"]:raise ValueError("Selection does not match verified training")
    parent=ROOT/"deployment";parent.mkdir(exist_ok=True)
    lock=(parent/"operator.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    target=parent/name
    if not target.exists():
        tmp=Path(tempfile.mkdtemp(prefix=".building.",dir=parent))
        build(name,tmp);os.rename(tmp,target)
    manifest=json.loads((target/"manifest.json").read_bytes())
    if any(digest(target/p)!=h for p,h in manifest["files"].items()):raise ValueError("Modified deployment artifact")
    record={"run":name,"directory":str(target),"manifest_sha256":digest(target/"manifest.json"),"selection_sha256":digest(selection)}
    link=parent/"selected.json"
    if link.exists() and json.loads(link.read_bytes())!=record:raise ValueError("Different deployment already exists")
    if not link.exists():
        with link.open("x") as f:json.dump(record,f,indent=2)


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("--preview",metavar="RUN")
    main(p.parse_args().preview)
