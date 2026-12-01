import csv,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4]; V9=ROOT/'03_数据与实验/V9/real'; OUT=Path(__file__).resolve().parent
cases=json.loads((V9/'cases.json').read_text(encoding='utf8')); by={}
for c in cases:
 key=(c['site'],c['budget'],c['mode']); x=by.setdefault(key,{'n':0,'scored':0,'v8':[],'v9':[],'support':[],'p95':[],'rms':[]});x['n']+=1;x['scored']+=c['scored'];x['v8'].append(c['baseline']['mae']);x['v9'].append(c['candidate']['mae']);x['support'].append(c['support_median']['mae']);x['p95'].append(c['candidate']['v_p95']);x['rms'].append(c['candidate']['v_rmse'])
rows=[]
for (site,budget,mode),x in sorted(by.items()): rows.append(dict(site=site,budget=budget,mode=mode,cases=x['n'],scored=sum(x['scored'] for _ in [0]),v8_mae_mean_mm=np.mean(x['v8']),v9_mae_mean_mm=np.mean(x['v9']),support_median_mae_mean_mm=np.mean(x['support']),v9_over_v8=np.mean(x['v9'])/np.mean(x['v8']),v9_p95_vector_mean_mm=np.mean(x['p95']),v9_vector_rms_mean_mm=np.mean(x['rms']),source_sha256=hashlib.sha256((V9/'cases.json').read_bytes()).hexdigest(),role='historical_model_evaluation_not_used_as_independent_parameter_test'))
with (OUT/'v9_real_evaluation_summary.csv').open('w',encoding='utf8',newline='') as f:w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
summary=json.loads((V9/'summary.json').read_text(encoding='utf8')); (OUT/'v9_real_evaluation_note.md').write_text('# V9 实测评估记录\n\nV9 `cases.json` 包含 240 个历史模型评估案例、317,540 个评分行。它记录的是模型与支持预算的评估结果，不包含原始机器人位置行，不能作为 G/E/R 参数真值或独立实测误差分布。V9 与 V8 已经共同参与项目模型选择，因此本轮将其标记为历史评估，不参与参数搜索、不宣称独立测试。\n\n`summary.json` 的 source_sha256 与 `cases.json` 摘要已保留在 CSV。\n',encoding='utf8')
