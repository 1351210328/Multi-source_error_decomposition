"""Check result lineage before publishing a research checkpoint on the server."""
from pathlib import Path
import json
import hashlib
from test_frozen import HERE,ROOT

def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    stage=HERE.parent
    expected=read(HERE/'lock.json')
    for f,h in expected['checksums'].items():assert sha(Path(f))==h
    actual=read(HERE/'results.json');release=read(HERE/'decision.json');public=read(HERE/'public_verification.json')
    assert all(x==855965 for x in actual['all']['rows_by_budget']) and actual['installations']==427
    assert actual['identical_frozen_totals'] and public['total_identical'] and public['support_actual_orientation_optional']
    assert read(stage/'threshold/locked_thresholds.json')['distinct_rows']==865685
    assert read(HERE/'transfer.json')['summary']
    assert (stage/'RESULTS.md').stat().st_size>100
    paths=['threshold/locked_thresholds.json','model/development_selection.json','model/constrained/selection.json','consensus/development_selection.json','evaluation/selection_protocol.json','evaluation/lock.json','evaluation/decision.json','evaluation/public_verification.json','evaluation/results.json','evaluation/transfer.json','bounds/calibration_candidate_bounds.json','RESULTS.md','predict_world.py']
    doc=dict(candidate=release['selected'],checkpoint=str(Path(expected['checkpoint']).relative_to(ROOT)),checkpoint_sha256=sha(Path(expected['checkpoint'])),world_inference_entry=str((stage/'predict_world.py').relative_to(ROOT)),world_data='manifests/active_world_dataset.json',selection_source='development',position_threshold_mm=expected['position_mm'],rotation_threshold_deg=expected['orientation_deg'],artifacts_sha256={str(p):sha(stage/p) for p in paths})
    (stage/'release.json').write_text(json.dumps(doc,indent=2)+'\n')
    marker=ROOT/'manifests/active_world_model.json'
    marker.write_text(json.dumps({'release':str((stage/'release.json').relative_to(ROOT)),'release_sha256':sha(stage/'release.json'),'role':'research model, selected by development with fixed world coordinate tolerances'},indent=2)+'\n')
    f=ROOT/'README.md';s=f.read_text()
    title='## 当前固定容差误差分解实验'
    if title not in s:
        anchor='## 当前固定工位世界坐标实验'
        assert anchor in s
        s=s.replace(anchor,title+'\n\n固定位置和姿态容差由优化前模型的开发集总残差向量长度均值乘 20% 得到。结果、适用条件和可复现权重见[固定容差测试报告](experiments/fixed_tolerance_v5/RESULTS.md)，正式研究入口见 [active_world_model.json](manifests/active_world_model.json)。\n\n## 前一阶段的世界坐标基准实验',1)
        t=f.with_suffix('.md.tmp_world_v5');t.write_text(s);t.replace(f)
    print(doc['candidate'],doc['checkpoint_sha256'])
if __name__=='__main__':main()

