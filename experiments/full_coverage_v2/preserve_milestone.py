"""Preserve and verify the complete selected first-stage model, its scored release and its provenance."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT=Path(__file__).resolve().parents[2]
NAME="strict_growth_1200_v012_s41"
REG=ROOT/"milestones"
TARGET=REG/"01_v012_839_s41"

def read(p):return json.loads(p.read_bytes())
def digest(p):return sha256(p.read_bytes()).hexdigest()
def verify(p):
    meta=read(p/"manifest.json")
    for rel,value in meta["files"].items():
        if digest(p/rel)!=value:raise ValueError(rel)
    return meta

def main():
    REG.mkdir(exist_ok=True)
    if TARGET.exists():
        print("Verified preserved milestone",verify(TARGET)["name"]);return
    deployment=read(ROOT/"deployment/selected.json")
    assert deployment["run"]==NAME
    package=Path(deployment["directory"])
    assert deployment["manifest_sha256"]==digest(package/"manifest.json")
    final=ROOT/"reports/final_release";report=read(final/"receipt.json")
    for f,h in report["files"].items():assert digest(final/f)==h
    for f,h in read(package/"manifest.json")["files"].items():assert digest(package/f)==h
    selected=ROOT/"experiments/final_protocol_v1/selected.json"
    assert digest(selected)==deployment["selection_sha256"]
    assert digest(package/"best.pt")==read(selected)["audit"]["weights_sha256"]["best.pt"]
    tmp=Path(tempfile.mkdtemp(dir=REG,prefix=".stage1."))
    directories={"training":ROOT/"runs"/NAME,"deployment":package,"final_report":final,
                 "source_review":ROOT/"reports/final_component_review","scale_development":ROOT/"reports/scale_development"}
    for key,folder in directories.items():
        shutil.copytree(folder,tmp/key,ignore=shutil.ignore_patterns("__pycache__","*.pid","watcher.log"))
    for to,orig in {"selection.json":selected,"deployment_selection.json":ROOT/"deployment/selected.json",
            "real_test.json":ROOT/"evaluation/locked_final/paired64.json","formal_protocol.md":ROOT/"experiments/final_protocol_v1/PROTOCOL.md",
            "final_training_registry.csv":ROOT/"audit/training_registry_final.csv",
            "public_equivalence.json":ROOT/"experiments/public_metadata_v1/real_release/verified/finished.json",
            "environment.json":ROOT/"manifests/genshin_network_environment.json"}.items():shutil.copy2(orig,tmp/to)
    (tmp/"README.md").write_text("# 第一阶段冻结成果\n\n共享 v012，43 个机型、839 个训练安装，初始化 41。保留实际训练代码、运行日志、权重、独立部署包、正式实机与仿真成绩和文件指纹。后续实验从单独目录读取或复制本阶段权重。\n")
    files={str(p.relative_to(tmp)):digest(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
    (tmp/"manifest.json").write_text(json.dumps({"name":NAME,"created_utc":datetime.now(timezone.utc).isoformat(),
         "source_selection_sha256":digest(selected),"weights_sha256":digest(package/"best.pt"),"files":files},indent=2)+"\n")
    verify(tmp);os.rename(tmp,TARGET)
    print("Preserved",TARGET,len(files),digest(TARGET/"manifest.json"))

if __name__=="__main__":main()

