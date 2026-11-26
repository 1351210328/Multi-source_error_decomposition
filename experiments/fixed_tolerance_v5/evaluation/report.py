"""中文验收摘要，比例始终采用固定开发容差。"""
import json
from pathlib import Path
import numpy as np
from test_frozen import HERE, ROOT

def read(p):return json.loads(p.read_bytes())

def main():
    stage=HERE.parent
    r=read(HERE/'results.json');lock=read(HERE/'lock.json');t=read(stage/'threshold/locked_thresholds.json')
    m=read(HERE/'transfer.json')
    whole=np.array(r['all']['four_sources_three_axes'])
    same=np.array(r['all']['four_sources_same_axis']);single=np.array(r['all']['single_axis'])
    allthree=np.array(r['all']['source_three_axes']);upper=np.array(r['all']['upper_three_axes'])
    names=['原 v4','关闭旧校正','开发选定方案']
    q=t['aggregate']['mean_residual_vector_length'];n=r['all']['rows_by_budget'][0]
    lines=['# 固定工程容差下的误差分量预测','',
       f"原模型在 433 个开发安装、{t['distinct_rows']:,} 条不同记录、六档支持预算上的平均位置残差长度为 {q['position_mm']:.6f} mm，平均旋转残差长度为 {q['orientation_deg']:.6f}°。两者乘 20% 并冻结，位置为 {lock['position_mm']:.6f} mm，姿态为 {lock['orientation_deg']:.6f}°。输入统一为固定工作站世界坐标。",
       '',f"本次冻结后测试覆盖 {r['installations']} 个安装、{r['model_count']} 个型号、{n:,} 条不同观测，每个方法评估六个相同查询档位。每一条原始观测在同一档位仅计一次。下表按行、支持档位等权。各方法逐条给出相同总预测。数据来自仿真，真实分量需要独立测量。该标准测试分区在历史实验中使用过。",
       '','## 固定数值容差的达标率','','| 分量残差绝对值满足容差的情形 | 原 v4 | 关闭旧校正 | 开发选定方案 |','|---|---:|---:|---:|']
    def row(label,arr):return '| '+label+' | '+' | '.join(f'{v*100:.3f}%' for v in arr)+' |'
    for j,axis in enumerate('XYZ'):lines.append(row(f'世界 {axis} 轴四个位置来源同时满足',same.mean(0)[:,j]))
    for j,d in enumerate(('位置','姿态')):lines.append(row(f'四个{d}来源且三轴均满足',whole.mean(0)[:,j]))
    for j,s in enumerate(('安装','关节','负载','未知')):lines.append(row(f'{s}位置来源三个轴均满足',allthree.mean(0)[:,j,0]))
    lines+=['','| 支持条数 | 原 v4（位置12项） | 关闭旧校正 | 开发选定 | 任意闭合预测可达上限 |','|---:|---:|---:|---:|---:|']
    for k,b in enumerate(r['budgets']):lines.append(row(str(b),[*whole[k,:,0],upper[k,0]]))
    lines+=['',f"位置12项全部通过的理论比例上限为 {100*upper.mean(0)[0]:.3f}%。当任一轴的冻结总残差超过四倍固定容差，四分量在该轴不能同时落入容差。逐轴及逐来源的机会仍由每条记录的预测质量决定。",
        '',f"独立解析几何面板使用 8 种连续扰动的匿名机械几何、16 个安装。原 v4、关闭旧校正、开发选定的模型在位置12项上分别通过 "+'、'.join(f"{m['summary'][k]['all_xyz'][0]*100:.3f}%" for k in r['methods'])+'。这是仿真跨几何诊断。',
        '','完整锁定记录、逐安装评估、各信息完整度下的源/轴指标和按机型自助法区间见本目录。阈值及逐行基准位于 ../threshold，模型、训练计划与开发选择位于 ../model，独立校准与上限分析位于 ../bounds。']
    (stage/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()

