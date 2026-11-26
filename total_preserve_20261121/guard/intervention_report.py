"""Convert the independent active-response comparison to a short human-readable report."""
import sys,json,csv
from pathlib import Path
p=Path(sys.argv[1]);name=sys.argv[2];j=json.loads((p/'COMPLETE.json').read_bytes())
def table(src,pop):
    x=j['pooled_position'][src+':'+pop];b=x['baseline'];c=x['candidate']
    def d(k):return f"{b[k]:.6f} → {c[k]:.6f}"
    return [x['query_pairs'],d('own_rms'),d('other_rms'),d('absolute_gain_error'),d('absolute_share_error')]
translate={'installation':'安装平移','joint':'等效关节零偏','load':'负载响应','unknown':'未知场'}
lines=[f'# {name}冻结模型的局部干预验证','',f"独立的12个盲测安装分别只关闭一个来源，6个支持规模、两折、8种信息条件合计 {j['paired_episodes']:,} 个配对条件。冻结前向应用于基线和干预后的支持数据。三项机械来源复用每个查询的八组已存原生世界位姿并重新计算Shapley，未知场使用保存的条件均值。对照保留姿态、负载、支持及查询编号、掩码和同一重复噪声。安装、关节和负载三个输出及四种来源的姿态与上版逐元素相等。",'',
'## 实际改变预测的查询','',
'每次干预有两个前向输入。只要新版本在其中任一侧改变了相对于冻结重构版的输出，查询即计入这一行。表中每格为重构基线 → 新候选，前两项单位为三维RMS毫米。其余来源的响应残差对照实际机械交互计算。后两项分别为模型投影增益距离1、响应能量份额偏离原生份额的绝对值；均越小越好。','',
'| 单独关闭来源 | 比较次数 | 此来源残差 | 其余来源合计残差 | 增益偏差 | 来源份额偏差 |','|---|---:|---:|---:|---:|---:|']
for k in translate:
    if k+':changed' not in j['pooled_position']:continue
    lines.append('| '+' | '.join(map(str,[translate[k],*table(k,'changed')]))+' |')
with (p/'attribution_metrics.csv').open() as f:rows=list(csv.DictReader(f))
bad=[x for x in rows if x['comparison']=='worse' and x['population']=='changed' and x['unit']=='mm' and x['metric'] in ('own_rms','other_rms') and x['model']!='all' and x['budget']!='all' and x['profile']!='all']
bad.sort(key=lambda x:float(x['candidate'])-float(x['baseline']),reverse=True)
lines+=['','## 分型号、分支持规模的零退化核对','']
if bad:
    lines+=['有可核实的来源响应或串扰退步。下表取增加最多的几项。','','| 型号 | 支持条数 | 信息条件 | 关闭来源 | 指标 | 查询次数 | 原值 mm | 新值 mm |','|---|---:|---|---|---|---:|---:|---:|']
    for x in bad[:5]:
        lines+=['| '+' | '.join([x['model'],x['budget'],x['profile'],translate[x['source']],{'own_rms':'自身响应残差','other_rms':'其余项响应残差'}[x['metric']],x['query_pairs'],f"{float(x['baseline']):.7f}",f"{float(x['candidate']):.7f}"])+' |']
else:lines+=['在含变动查询的已登记分型号、预算与信息条件下未发现自身或其它项响应残差RMS上升。投影增益与响应占比仍应独立核查。']
lines+=['','完整分组结果见 attribution_metrics.csv、全部干预×输出的物理和预测响应矩阵见 response_matrix.csv。原正式配对干预面板及M-800因支持范围宽而未触发的记录分别见上级目录 domain_audit.json、domain_validation.json。两个试验使用各自预先登记的候选与数据划分。']
(p/'RESULTS.md').write_text('\n'.join(lines)+'\n')
