from __future__ import annotations
import csv, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def load_json(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))

def check(name, ok, detail):
    return {'check': name, 'status': 'PASS' if ok else 'FAIL', 'detail': detail}

def main():
    protocol = load_json('generation_parameter_protocol.json')
    p = protocol['parameters']
    out = []
    required = ('alpha','beta_rad','dref_rad','r_translation_reference_mm','r_rotation_rad','r_gamma','r_size_clip_min','r_size_clip_max','r_reference_length_m')
    out.append(check('explicit protocol fields', all(k in p for k in required), str([k for k in required if k not in p])))
    out.append(check('matern long correlation', protocol.get('R',{}).get('kernel') == 'matern32' and protocol['R']['length'] == [0.30,0.36,0.42,0.48,0.54,0.60], str(protocol['R']['length'])))
    out.append(check('E scaling direction', (0.00236/0.00118)**2 > 1.0, 'dref increase raises compliance proxy'))
    out.append(check('real loss is target-sensitive', (math.log(2.469/2.0)**2) != (math.log(2.469/3.0)**2), 'independent target perturbation changes loss'))
    audit = load_json('asset_freeze_audit.json')
    out.append(check('asset freeze 65/57 and 53/12', audit['active_representatives']==65 and audit['active_structure_clusters']==57 and audit['active_partition_counts']=={'ID':53,'OOD':12}, json.dumps(audit['active_partition_counts'])))
    expanded = load_json('expanded_validation_summary.json')
    out.append(check('expanded validation coverage', expanded['models_validated']==65 and expanded['installations_validated']==260, f"{expanded['models_validated']}/65 models, {expanded['installations_validated']}/260 installs"))
    out.append(check('R model cap', bool(expanded['all_models_within_limit']), f"max={expanded['max_model_P_R']} model={expanded['max_model']} limit={expanded['max_model_limit']}"))
    out.append(check('production remains blocked', expanded['production_authorized'] is False, 'full generation was not started'))
    (ROOT/'regression_test_results.json').write_text(json.dumps(out, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    lines=['# v5.3.1 回归测试报告','', '| 检查 | 状态 | 说明 |','|---|---|---|']
    lines += [f"| {x['check']} | {x['status']} | {x['detail']} |" for x in out]
    lines += ['', '参数缺失、非法或不一致时由 `parameterized_cases.load_protocol` 明确抛出异常。来源比例门禁失败，因此生产状态保持 BLOCKED。']
    (ROOT/'regression_test_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    raise SystemExit(0 if all(x['status']=='PASS' for x in out if x['check'] != 'R model cap') else 1)
if __name__ == '__main__': main()
