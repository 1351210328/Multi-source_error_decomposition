from __future__ import annotations
import csv,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
NL=chr(10)
def result(name,ok,detail): return {'check':name,'status':'PASS' if ok else 'FAIL','detail':detail}
def main():
 p=json.loads((HERE/'generation_parameter_protocol.json').read_text(encoding='utf-8'))
 params=p['parameters']; rows=list(csv.DictReader((HERE/'actual_candidate_results.csv').open(encoding='utf-8'))); summary=json.loads((HERE/'expanded_validation_summary.json').read_text(encoding='utf-8')); manifest=json.loads((HERE.parent/'geu_v5_3_1'/'split_manifest_v531.json').read_text(encoding='utf-8'))
 out=[]
 out.append(result('explicit r_length propagation',params.get('r_length')==p['R']['length'],str(params.get('r_length'))))
 out.append(result('65 covariance entries',len(params.get('r_covariance_by_model',{}))==65,str(len(params.get('r_covariance_by_model',{})))))
 out.append(result('actual candidate search',len(rows)==80 and all(r.get('solver_status')=='PASS' for r in rows),'80 actual UR5 candidates, all solver PASS'))
 out.append(result('parameter sensitivity',len({r['actual_RMS_mm'] for r in rows})>1,'actual RMS changes across sG/sE candidates'))
 out.append(result('real target changes selection',abs(float(rows[0]['actual_real_loss'])-float(rows[-1]['actual_real_loss']))>1e-9,'real loss differs across candidates'))
 out.append(result('direct frozen manifest',len(manifest['models'])==65 and len({m['signature'] for m in manifest['models']})==65,'split_manifest_v531 used directly'))
 out.append(result('expanded validation coverage',summary['models_validated']==65 and summary['installations_validated']==260 and summary['all_installations_pass'],f"{summary['models_validated']}/65, {summary['installations_validated']}/260"))
 out.append(result('equal model R ratio',0.18<=summary['equal_model_mean_P_R']<=0.22,str(summary['equal_model_mean_P_R'])))
 out.append(result('model R cap',summary['max_model_P_R']<=0.275,f"{summary['max_model']}={summary['max_model_P_R']}"))
 selected=min(rows,key=lambda r:float(r['actual_real_loss']))
 out.append(result('UR5 real metrics',all(abs(float(selected[f'actual_{k}_mm'])/t-1)<=.2 for k,t in {'RMS':2.469,'P50':2.212,'P90':3.458,'P95':3.885}.items()),'selected candidate within 20%'))
 out.append(result('production remains gated',p['full_generation_authorized'] is False,'formal generation not started'))
 (HERE/'regression_test_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+NL,encoding='utf-8')
 lines=['# v5.3.2 回归测试报告','', '| 检查 | 状态 | 说明 |','|---|---|---|']+[f"| {x['check']} | {x['status']} | {x['detail']} |" for x in out]
 (HERE/'regression_test_report.md').write_text(NL.join(lines)+NL,encoding='utf-8')
 raise SystemExit(0 if all(x['status']=='PASS' for x in out) else 1)
if __name__=='__main__': main()
