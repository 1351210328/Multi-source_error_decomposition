"""Render the registered calibration counts as reader-facing tables."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
r=json.loads((HERE/"results.json").read_bytes())
a='v5_constrained_no_install_shift';b='v6_load_gate'
p=r['all']['pooled'];q=r['gate_true']['pooled']
names=['安装','关节','负载','未知']
lines=['# v6负载门控模型的独立校准集验证','',
'在单独留存的427个校准安装（43种机器人）上比较锁定的 v5 constrained_no_install_shift 和 v6 load_gate。两个模型使用完全相同的命令、支持记录、可见字段和查询。每个预算都使用全部853,060条原始物理记录并按姿态组交叉预测，六档共5,118,360次。所有观测行等权。位置的固定单轴容差为0.1580035494毫米，姿态旋转向量为0.00359387685度。','',
'## 校准总体','',
'单项指一个来源一个轴达标，按世界X/Y/Z等权平均。同轴联合指一条查询在同一轴的四个来源都过门限，再对三轴平均。十二项指同一查询的四来源和三个轴同时达标。置信区间按整台安装配对重采样5,000次得到，重复测量、六档预算及两个模型的对应关系一起保留。变化量与区间单位为百分点。','',
'| 位置指标 | v5 | v6 | 变化 | 安装配对95%区间 |','|---|---:|---:|---:|---:|']
def row(label,key,idx):
    def get(v):
        for i in idx:v=v[i]
        return v*100
    x,y=[get(p['arms'][m][key]) for m in [a,b]];lo,hi=[get(t) for t in p['paired_installation_cluster_percentile_95ci'][key]]
    return f'| {label} | {x:.4f}% | {y:.4f}% | {y-x:+.4f} | {lo:+.4f} ～ {hi:+.4f} |'
for i,name in enumerate(names):lines.append(row(name+'单项','source_axis_avg_domain',(i,0)))
lines+=[row('四来源同轴','domain_joint',(0,)),row('十二项','joint_all_3d',(0,)),'',
'姿态的四来源同轴达标率均为61.5156%，十二项均为42.9079%。总预测的三维向量RMSE为1.149422毫米和0.034321度，两个版本相同。','',
'## 支持预算与门控资格','',
'| 支持记录数 | 同轴 v5 → v6 | 十二项 v5 → v6 |','|---:|---:|---:|']
for budget,d in r['all']['budgets'].items():
    rowvals=[]
    for k in ['domain_joint','joint_all_3d']:
        x,y=[d['arms'][m][k][0]*100 for m in [a,b]];rowvals.append(f'{x:.3f}% → {y:.3f}%')
    lines.append('| '+' | '.join([budget,*rowvals])+' |')
lines+=['','门控根据模型实际看到的值与掩码判断。当安装平移、安装旋转、关节偏置、柔顺系数都完整，且各负载组的质量全部缺失时，使用新负载估计。此校准集实际满足的有68个安装，占810,120次查询预算组合（15.83%）。资格判断按每个支持折独立进行。此处所有资格案例都来自生成器的负载字段隐藏设置。','',
'在资格子群中，负载位置单项通过率从86.4474%提高到93.3404%，四来源同轴从39.7868%提高到41.5729%，十二项从14.2143%提高到14.9148%。未触发的观测沿用相同父模型。正式推断、数据权重或现场门控覆盖率变化时，这个观察到的总体提升也会变化。','',
'## 复核与文件','',
'本次核对 v5 和 v6 的冻结权重及代码散列、每个复用缓存的散列、每个支持折的原始行摘要。两版本在门控外使用相同的父类条件化、前向实现以及逐张量相同的公共权重。对全部810,120次满足资格的查询独立运行两个锁定模型，逐条核对总量逐位相同、父预测和缓存一致；在非资格查询上又直接重算46,080次，分量与总量均逐位相等，其余非资格查询复用已核验的父预测。','',
'results.json 给出总体、门控内、门控外三个群体各自的合并结果及六档结果，包括每来源逐轴、每来源三轴、四来源同轴、四来源十二项命中率、绝对三维RMSE及模型差异的安装配对区间。scenes 下每个安装有逐预算与资格分组的计数和平方和。receipt.json 和 protocol.json 登记权重、阈值、数据身份和运行指纹。本次只评估锁定权重，校准集没有参与本轮选型。']
(HERE/'README.md').write_text('\n'.join(lines)+'\n')

