"""Join independently produced archive, data, fitting, held-out and intervention receipts."""
import csv
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
S = R.parent/'snapshots'/'V7_adopted_20261121'
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def decimals(v):return f'{v:.4f}'
def pct(v):return f'{v:.2%}'

def main():
    import sys,time
    sys.path.insert(0,str(R/'studies'))
    from missing_load_bound import main as missing_load
    missing_load()
    extra = R/'external_m800'/'COMPLETE.json'
    while not extra.is_file():
        time.sleep(20)
    extra_receipt = read(extra)
    from measured_gates import main as measured_gates
    measured_gates()
    archive=read(S/'COMPLETE.json')
    audit=read(R/'audit'/'complete_validation.json')
    fit=read(R/'training'/'COMPLETE.json')
    gauge=read(R/'audit'/'gauge.json')
    studies=read(R/'studies'/'receipt.json')
    checks=read(R/'studies'/'attribution_receipt.json')
    release=read(R/'training'/'release.json')
    origins=read(R/'training'/'real'/'results.json')
    for name,digest in fit['files'].items():
        assert sha(R/name)==digest,name
    for name,digest in {**checks,**studies['files']}.items():
        assert sha(R/'studies'/name)==digest,name
    for sid,digest in studies['per_installation'].items():
        assert sha(R/'studies'/'cells'/(sid+'.npz'))==digest,sid
    assert sha(R/'training'/'release.json')==studies['model_release']
    assert audit['mode']=='full' and len(audit['receipt_sha256'])==4300 and len(studies['per_installation'])==86
    assert fit['real_tasks']==240 and release['checkpoint_sha256']==fit['checkpoint_sha256']
    scores={k:read(R/'training'/'evaluation'/k/'results.json') for k in ('test','heldout_model')}
    mk=['# 世界坐标系 V7 重构实验报告','',
        f"原 V7 封存在服务器 {S}。重新生成了 {len(audit['receipt_sha256']):,} 个安装、{audit['all_rows']:,} 条原始记录。训练使用 {audit['rows']['train']:,} 条来自 {audit['installs']['train']:,} 个安装的记录。独立留出 6 种真实商品型号的六轴名义几何，共 600 个安装。开发集选择第 {release['epoch']} 轮的权重，发布 SHA-256 为 {release['checkpoint_sha256']}。",'',
        '## 预测与分解','',
        '每个测试安装的全部原始记录分别在六档支持数量下被预测。命中指一条查询的一种来源在一个世界坐标轴上的绝对预测误差不超过 0.158004 mm。下列阈值判定使用四个来源、三个位置轴的所有查询合计。总位置和姿态残差以三维矢量的模分别统计。','',
        '| 测试组 | 原始查询数 | 基础分解 | 精修分解 | 70%目标 | 总位置平均 / RMS (mm) | 姿态平均 / RMS (°) |',
        '|---|---:|---:|---:|---|---:|---:|']
    for k,v in scores.items():
        a=v['all'];h=a['position_hit_rate']
        mk.append('| '+' | '.join(['熟悉型号的新安装' if k=='test' else '整款留出的型号', str(v['unique_queries']),pct(h[0]),pct(h[1]),'达到' if h[1]>=.70 else '未达到',decimals(a['total_vector_mean'][0])+' / '+decimals(a['total_vector_rms'][0]),decimals(a['total_vector_mean'][1])+' / '+decimals(a['total_vector_rms'][1])])+' |')
    mk+=['','## 支持样本数量与位置来源合计命中率','','| 支持测量条数 | 熟悉型号的新安装 | 训练未见型号 |','|---:|---:|---:|']
    for b in ('8','16','32','64','128','256'):
        mk.append('| '+b+' | '+' | '.join(pct(v['by_budget'][b]['position_hit_rate'][1]) for v in scores.values())+' |')
    mk+=['','## 实机同区验证','',
        '直接调用新权重，对同一固定工位的其他姿态预测。项目四台和公开 KR300 的比较使用原 V7 同一组支持和查询编号，共 240 组。下列 64 条支持的结果对五种支持抽取取平均。KR300 的两个工位独立评价，单位为毫米。','',
        '| 机器人或 KR300 工位 | 重构总位置单轴 MAE | 封存 V7 同编号 MAE | 三维残差 RMS |','|---|---:|---:|---:|']
    for v in origins['summary']:
        if v['mode'] in ('local','local_known') and v['budget']==64:
            name=v['machine'] if v['mode']=='local' else 'KR300 工位 '+str(v['machine'])
            mk.append('| '+name+' | '+' | '.join(decimals(v[k]) for k in ('mae','old_v7_mae','vector_rms'))+' |')
    def tab(name):
        with (R/'studies'/name).open() as f:return list(csv.DictReader(f))
    mk+=['','## 单独改变某一物理来源','',
         '原规则下同一批测试安装关闭单一来源，用同一指令、支持姿态和重复噪声作配对。以下为仅给支持实测位置及基本指令输入时，在熟悉型号的新安装上的结果。响应残差比值的参照为 1（对干预始终输出零变化），理想值为 0；投影增益的理想值为 1。真实交互导致其他输出应有的响应计入其各自的真值。','',
         '| 关闭的物理来源 | 受影响来源的响应残差比 | 四个输出合计残差比 | 此来源投影增益 |','|---|---:|---:|---:|']
    att=tab('attribution_checks.csv')
    for src in ('安装平移','等效关节零偏','负载响应','未知位置场'):
        z={x['metric']:float(x['estimate']) for x in att if x['source']==src and x['group']=='test'}
        mk.append('| '+src+' | '+' | '.join(decimals(z[k]) for k in ('changed_output_error_ratio','whole_matrix_error_ratio','changed_output_gain'))+' |')
    mk+=['','## 将型号变化与未知误差函数变化分开','',
         '配对面板含每款两个安装，已见组74个，未见组12个。在每组内将原函数与强度匹配的替代函数配对比较。此表采用机器人型号等权，六档支持数量合并。','',
         '| 型号组 | 未知误差函数 | 四来源位置单轴命中率 | 总位置三维 RMS (mm) |','|---|---|---:|---:|']
    for v in tab('factorial.csv'):
        if v['profile']=='position_only' and v['budget']=='pooled':
            mk.append('| '+' | '.join(['熟悉型号' if v['split']=='test' else '整款未见型号','原函数' if v['field']=='native_smooth' else '替代函数',pct(float(v['equal_model_hit'])),decimals(float(v['total_position_rms_mm']))])+' |')
    mk+=['','完整指标、数据字段、输入可见性、模型数学结构、逐项干预、每个机器人和训练日志分别见 protocol/REQUIREMENTS.md、training/TRAINING.md、training/RESULTS.md、training/pipeline.log、studies/RESULTS.md、studies/ATTRIBUTION.md 和 studies/models.csv。每项观察仅针对相应测试数据与信息条件；已有实机记录支持总位置及同工位配对负载变化评估。']
    mk+=['',(R/'audit'/'MEASURED_GATES.md').read_text().replace('# 64','## 64',1)]
    mk+=['','## 历史43款清单之外的附加商品型号','',
        '另行预先登记了 FANUC M-800/60-20B 的 6 个模拟安装，以历史清单外的六轴商品型号检验冻结模型。本附加研究的原生物理资格、实际完成状态和指标详见 external_m800/COMPLETE.json 与同目录报告。']
    extra_report=R/'external_m800'/'RESULTS.md'
    if extra_report.exists():mk.extend(['',extra_report.read_text()])
    mk+=['',(R/'studies'/'MISSING_LOAD.md').read_text().replace('# 负载','## 负载',1)]
    (R/'RESULTS.md').write_text('\n'.join(mk)+'\n')
    files=[extra,R/'studies'/'missing_load_bounds.csv',R/'studies'/'MISSING_LOAD.md',R/'RESULTS.md',R/'audit'/'MEASURED_GATES.md',R/'audit'/'measured_gates.json',S/'COMPLETE.json',R/'training'/'COMPLETE.json',R/'audit'/'complete_validation.json',R/'audit'/'gauge.json',R/'protocol'/'design.json',R/'protocol'/'REQUIREMENTS.md',R/'studies'/'receipt.json',R/'studies'/'attribution_receipt.json']
    receipt={'files':{str(p.relative_to(R.parent)):sha(p) for p in files},'weights':fit['checkpoint_sha256'],'raw_rows':audit['all_rows'],'real_tasks':fit['real_tasks'],'paired_installs':86}
    tmp=R/'COMPLETE.tmp';tmp.write_text(json.dumps(receipt,indent=2)+'\n');tmp.replace(R/'COMPLETE.json')

if __name__=='__main__':main()

