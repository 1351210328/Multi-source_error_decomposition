from pathlib import Path
from hashlib import sha256
import shutil
root=Path.cwd()
p=root/"inference/export_selected.py"
backup=root/"audit/historical_sources/export_selected_core.py"
if backup.exists():raise FileExistsError(backup)
if sha256(p.read_bytes()).hexdigest()!="729f5b03db3deb2efcfe5b4d2bf42790f78b175a31b2294775fe0b8e613ba46d":raise ValueError("Exporter changed")
shutil.copy2(p,backup)
s=p.read_text()
def once(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
once("from inference.predict import FrozenScenePredictor","from inference.predict import FrozenScenePredictor\nfrom inference.runtime_schema import apply_acquisition_contract\nfrom inference.runtime_validation import apply_public_validation")
once('    shutil.copy2(run/"best.pt",save_to/"best.pt")','''    trained_sources={p.name:digest(p) for p in sorted((save_to/"code").glob("*.py"))}
    contract=apply_acquisition_contract(save_to/"code")
    shutil.copy2(run/"best.pt",save_to/"best.pt")''')
once('    shutil.copy2(ROOT/"manifests"/"genshin_network_environment.json",save_to/"environment.json")','''    apply_public_validation(save_to/"predict.py")
    contract["entrypoint_trained_domain_sha256"]=digest(ROOT/"inference"/"predict.py")
    contract["entrypoint_release_sha256"]=digest(save_to/"predict.py")
    contract["entrypoint_builder_sha256"]=digest(ROOT/"inference"/"runtime_validation.py")
    shutil.copy2(ROOT/"experiments/acquisition_evidence_v1/DESIGN.md",save_to/"采集字段证据.md")
    reg=ROOT/"experiments/public_metadata_v1/registration.json"
    if reg.is_file():shutil.copy2(reg,save_to/"acquisition_registration.json")
    shutil.copy2(ROOT/"manifests"/"genshin_network_environment.json",save_to/"environment.json")''')
once('            "source":{','            "source_during_training":trained_sources,"runtime_contract":contract,\n            "source":{')
once('       "environment.json 给出用于复现的环境。','''       "测量方式、质量与批次各自带有已观测标记。若同一姿态、同一负载下有跨类别的独立重复观测，推理包可以估计各组的相对位置离散程度，并用于缺精度记录的加权。已知测量精度优先采用输入值。证据条件及开发验证见《采集字段证据.md》。正式仿真和既有实测均缺乏跨仪器对照，其指标只覆盖其中的单一或缺失类别。","",
       "environment.json 给出用于复现的环境。''')
p.write_text(s)

