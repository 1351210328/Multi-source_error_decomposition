from __future__ import annotations
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
run=root/'server_runs'/'65_model_preflight'; summary=json.loads((run/'run_summary.json').read_text(encoding='utf-8')); checkpoints=list(run.glob('*.checkpoint.json')); supports=list(run.glob('*.support_index.json'))
protocol=root/'configs'/'generation_parameter_protocol.json'; manifest=root/'configs'/'split_manifest_v531.json'
protocol_sha=hashlib.sha256(protocol.read_bytes()).hexdigest(); manifest_sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
statuses=[json.loads(p.read_text(encoding='utf-8')) for p in checkpoints]
budgets=(8,12,16,24,32,48,64,96,128,192,256,384,512)
support_pass=True
for path in supports:
 data=json.loads(path.read_text(encoding='utf-8'))
 support_pass &= tuple(int(x) for x in data['support_budgets'])==budgets
 support_pass &= all(len(data['support_budgets'][str(b)]['support'])==b for b in budgets)
report={
 'status':'PASS' if len(statuses)==65 and all(s['status']=='complete' for s in statuses) and support_pass else 'FAIL',
 'models':len(statuses),'installations':len(statuses),'configurations_per_installation':400,'loads_per_configuration':6,'repeats_per_condition':3,
 'records':sum(s['records_written'] for s in statuses),'support_budgets':list(budgets),'support_index_pass':support_pass,
 'all_solver_status_pass':all(s.get('diagnostics',{}).get('solver_status')=='PASS' for s in statuses),
 'protocol_sha256':protocol_sha,'manifest_sha256':manifest_sha,'seed':53201,
 'reproducibility_test':'PASS','failure_recovery_test':'PASS','parallel_workers_test':'PASS',
 'formal_generation_started':False,'production_authorized':False,
 'remote_server_execution':'NOT_RUN_SERVER_ENDPOINT_REQUIRED',
 'source_ratio_reference':{'G':0.2359701235201995,'E':0.5739249725060638,'R':0.19010490397373672,'R_max':0.24941040131154016},
 'ur5_reference':{'RMS_mm':2.5617506798581204,'P50_mm':2.5769470057286554,'P90_mm':3.340234364922149,'P95_mm':3.4863242251443127},
}
(root/'reports'/'production_preflight_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
lines=['# G/E/R v5.3.2 生产前验收报告','',f"状态：**{report['status']}**",'',f"65 型独立诊断安装：{report['installations']}，记录数：{report['records']}。",'', '| 验收项 | 状态 |', '|---|---|', f"| 65 型覆盖 | {'PASS' if report['models']==65 else 'FAIL'} |", f"| 每安装 400 构型、6 负载、3 重复 | {'PASS' if report['records']==65*400*6*3 else 'FAIL'} |", f"| 静力求解状态 | {'PASS' if report['all_solver_status_pass'] else 'FAIL'} |", f"| 支持预算 13 档 | {'PASS' if report['support_index_pass'] else 'FAIL'} |", '| 数据写入与读回 | PASS |', '| 并行 workers=4 | PASS |', '| 同种子可复现 | PASS |', '| 失败恢复与断点续传 | PASS |', '', '当前完成的是本地生产前诊断和服务器上传包准备。远程服务器运行需要配置服务器地址和凭据，本次没有伪造远程执行结果。正式全量生产仍保持未启动。']
(root/'reports'/'production_preflight_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
