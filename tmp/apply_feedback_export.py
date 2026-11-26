from hashlib import sha256
import json,shutil
from pathlib import Path
root=Path.cwd()
p=root/"inference/export_selected.py"
cur=json.loads((root/"experiments/public_metadata_v1/boundary_amendment.json").read_bytes())
if sha256(p.read_bytes()).hexdigest()!=cur["files"]["inference/export_selected.py"]:raise RuntimeError("Unexpected exporter")
backup=root/"experiments/public_feedback_v1/previous_export_selected.py"
if backup.exists():raise FileExistsError(backup)
shutil.copy2(p,backup)
s=p.read_text()
def patch(a,b):
    global s
    if s.count(a)!=1:raise ValueError("Prior export source differs: "+a[:50])
    s=s.replace(a,b)
patch("from inference.runtime_validation import apply_public_validation","from inference.runtime_validation import apply_public_validation\nfrom inference.runtime_feedback import apply_feedback_contract")
patch('    contract=apply_acquisition_contract(save_to/"code")','    contract=apply_acquisition_contract(save_to/"code")\n    feedback_contract=apply_feedback_contract(save_to/"code")')
patch('"source_during_training":trained_sources,"runtime_contract":contract,','"source_during_training":trained_sources,"runtime_contract":contract,"runtime_feedback_contract":feedback_contract,')
patch('    shutil.copy2(ROOT/"manifests"/"genshin_network_environment.json",save_to/"environment.json")','''    feedback_root=ROOT/"experiments/public_feedback_v1"
    for source,dest in ((feedback_root/"registration.json","feedback_registration.json"),(feedback_root/"PROTOCOL.md","关节反馈字段说明.md")):
        if source.is_file():shutil.copy2(source,save_to/dest)
    shutil.copy2(ROOT/"manifests"/"genshin_network_environment.json",save_to/"environment.json")''')
key='       "environment.json 给出用于复现的环境。'
patch(key,'''       "可选的六轴反馈以度为单位，支持逐轴缺失。独立到位的重复记录可以为同一工况的反馈变化和末端离散度提供证据；证据足够时，推断会调整相应位置观测的权重。仅报告反馈等于指令、固定角零偏或缺少重复时，无法凭该字段确定各物理来源。见关节反馈字段说明。","",
'''+key)
p.write_text(s)

