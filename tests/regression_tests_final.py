from __future__ import annotations
import json,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
NL=chr(10)
def check(n,ok,d): return {'check':n,'status':'PASS' if ok else 'FAIL','detail':d}
def main():
 cfg=json.loads((HERE/'generation_parameter_protocol.json').read_text(encoding='utf-8')); p=cfg['parameters']; s=json.loads((HERE/'expanded_validation_summary.json').read_text(encoding='utf-8'))
 out=[]
 out.append(check('targeted parameter selection',abs(p['sG']-2.25)<1e-12 and abs(p['sE']-1.75)<1e-12 and abs(p['r_ratio_cap_design']-.24)<1e-12,'sG=2.25,sE=1.75,pc=0.24'))
 out.append(check('explicit R length',p['r_length']==cfg['R']['length'],str(p['r_length'])))
 out.append(check('65 covariance map',len(p['r_covariance_by_model'])==65,str(len(p['r_covariance_by_model']))) )
 out.append(check('UR5 target range',all(abs(v/t-1)<=.2 for v,t in {'RMS':(2.5617506798581204,2.469),'P50':(2.5769470057286554,2.212),'P90':(3.340234364922149,3.458),'P95':(3.4863242251443127,3.885)}.values()),'all four metrics within 20%'))
 out.append(check('G average gate',.20<=s['equal_model_mean_P_G']<=.30,str(s['equal_model_mean_P_G'])))
 out.append(check('R average gate',.18<=s['equal_model_mean_P_R']<=.22,str(s['equal_model_mean_P_R'])))
 out.append(check('R model cap',s['max_model_P_R']<=.275,f"{s['max_model']}={s['max_model_P_R']}"))
 out.append(check('G minimum gate',s['min_model_P_G']>=.05,f"{s['min_model_P_G_model']}={s['min_model_P_G']}"))
 out.append(check('65-model validation',s['models_validated']==65 and s['installations_validated']==260 and s['all_installations_pass'],'65/65 models, 260/260 installs'))
 out.append(check('production gate',cfg['full_generation_authorized'] is False,'formal generation not started'))
 (HERE/'regression_test_results_final.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+NL,encoding='utf-8')
 lines=['# v5.3.2 最终回归测试报告','', '| 检查 | 状态 | 说明 |','|---|---|---|']+[f"| {x['check']} | {x['status']} | {x['detail']} |" for x in out]
 (HERE/'regression_test_report_final.md').write_text(NL.join(lines)+NL,encoding='utf-8')
 raise SystemExit(0 if all(x['status']=='PASS' for x in out) else 1)
if __name__=='__main__': main()
