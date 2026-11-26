"""Render the independent blind evidence from its immutable score files after authorized release."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from dataset import HERE, STAGE, read, digest


def ep(x):
    return f"{x['parent']:.4f} → {x['selected']:.4f} ({x['selected_minus_parent']:+.4f}, [{x['paired95'][0]:+.4f}, {x['paired95'][1]:+.4f}])"


def main():
    output = HERE / 'response_study_v2/blind'
    r = read(output/'finished.json')
    lock = read(STAGE/'selection/locked.json')
    assert r['selected_weight_sha256'] == lock['checkpoint_sha256']
    assert r['per_condition_sha256'] == digest(output/'response_by_condition.csv')
    rows = list(csv.DictReader((output/'response_by_condition.csv').open()))
    sources = dict(installation='安装', joint='固定关节偏差', payload='负载', unknown='未知均值')
    names = dict(flex='非线性柔顺', com='负载质心', coupled='质心与柔顺联合', installation='安装', joint='关节偏差', unknown='未知均值场')
    lines = ['# 原生干预独立盲测', '',
        f"入选模型为 `{lock['candidate']}`，权重 SHA-256 为 `{r['selected_weight_sha256']}`。对照为 4,300 安装阶段的冻结权重 `{r['baseline_sha256']}`。两个模型使用相同的公开观测和查询命令，固定后经原始部署入口独立评分。",
        '',f"数据有 {r['parents']} 个全新安装，覆盖 {r['models']} 个已知型号、{r['variants']} 个原生通过的干预、{r['episodes']:,} 个成对任务和 {r['query_evaluations']:,} 个查询评价。支持/查询、缺失、坐标、指令库独立性和技术排除记录见本目录 README 和 population_blind.json。", '',
        '## 两个共同主要终点', '',
        '单独改变非线性柔顺。表内数据为任务内三维向量响应 RMSE，再按安装与型号等权汇总；区间来自同一安装上两模型差的配对重采样。负值表示入选模型误差较小。', '',
        '| 预测来源 | 安装数 | 真响应 RMS（mm） | 父模型（mm） | 入选（mm） | 差值与 95% 区间（mm） |',
        '|---|---:|---:|---:|---:|---:|']
    for src in ('payload','unknown'):
        x=r['primary'][src]
        lines.append(f"| {sources[src]} | {x['parents']} | {x['truth']:.6f} | {x['parent']:.4f} | {x['selected']:.4f} | {x['selected_minus_parent']:+.4f} [{x['paired95'][0]:+.4f}, {x['paired95'][1]:+.4f}] |")
    lines += ['',f"在主干预里，{r['primary_unknown_near_zero_queries']:,} / {r['primary_unknown_total_queries']:,} 个未知真响应低于 0.01 mm。两个模型的整机总输出最大绝对差为 {r['max_total_difference']:.4g}（前三维 mm，后三维 °）。", '',
        '## 每类机构变化下的位置响应', '',
        '每格按父模型 → 入选模型（差值，配对 95% 区间）列出，单位 mm。安装受物理验收影响，每种干预分别列出可用安装数。', '',
        '| 干预 | 安装数 | 安装来源 | 关节来源 | 负载来源 | 未知均值 |', '|---|---:|---|---|---|---|']
    for mech in names:
        z=r['mechanisms'][mech]
        lines.append('| '+' | '.join([names[mech],str(z['payload']['mm']['parents']),*[ep(z[s]['mm']) for s in sources]])+' |')
    lines+=['','## 每类机构变化下的姿态响应','',
      '来源量为生成器的三维旋转向量。每格为父模型 → 入选模型，单位 °。含所有配对区间、条件/来源、方向、近零假响应的明细在机器可读结果中。','',
      '| 干预 | 安装来源 | 关节来源 | 负载来源 | 未知来源 |','|---|---:|---:|---:|---:|']
    for mech in names:
        z=r['mechanisms'][mech]
        lines.append('| '+' | '.join([names[mech],*[f"{z[s]['deg']['parent']:.5f} → {z[s]['deg']['selected']:.5f}" for s in sources]])+' |')
    lines+=['','## 主要终点对可见信息的依赖','',
        '两个支持预算在同一安装内等权，之后各型号等权。负载方向误差仅在真响应超过 0.01 mm 且预测方向非零的查询上计算。全分量方向覆盖率在 CSV 中。','',
        '| 坐标 | 缺失模式 | 负载响应，mm（父 → 入选） | 未知假响应，mm（父 → 入选） | 可见负载方向误差，°（父 → 入选） |','|---|---|---:|---:|---:|']
    def average(frame,profile,source,metric,method):
        by_model=defaultdict(list)
        for x in rows:
            if (x['frame'],x['profile'],x['mechanism'],x['unit'],x['source'],x['method'])==(frame,profile,'flex','mm',source,method) and x[metric]!='':
                by_model[x['model']].append(float(x[metric]))
        return np.mean([np.mean(v) for v in by_model.values()]) if by_model else None
    for fr in ('scene','actual_base'):
        for pr in ('full','mixed','position_only'):
            vals=[]
            for source,metric in [('payload','mean_response_rmse'),('unknown','false_response_rms'),('payload','direction_deg')]:
                pair = [average(fr,pr,source,metric,m) for m in ('parent','selected')]
                vals.append(' → '.join('预测响应全零，方向无定义' if x is None else f'{x:.4f}' for x in pair))
            lines.append('| '+' | '.join([fr,pr,*vals])+' |')
    direct = [r for r in rows if (r['mechanism'], r['source'], r['unit'], r['profile']) == ('flex','payload','mm','full')]
    totals = {}
    for m in ('parent', 'selected'):
        part = [r for r in direct if r['method'] == m]
        totals[m] = (sum(int(r['direction_count']) for r in part), sum(int(r['observable_queries']) for r in part))
    lines += ['',f"在 full 的 {totals['selected'][1]:,} 个负载真响应可见查询评价上，父模型对 {totals['parent'][0]:,} 个给出可定义方向，入选模型对 {totals['selected'][0]:,} 个给出可定义方向。表中约 4° 是入选模型这部分非零响应的条件方向误差。"]
    lines += ['','## 证据范围','',
        '这里的差值比较锁定模型在独立原生模拟物理干预上的来源响应。实机更换质量时，测量得到整个系统总响应；机械已知、未知与交互可同时改变。模拟干预支持声明的物理模型和归因规则下的判断，实机归因仍取决于可观测量及独立干预。',
        '',f"注册任务 SHA-256 为 `{r['registration_sha256']}`。条件明细 `response_study_v2/blind/response_by_condition.csv` 的 SHA-256 为 `{r['per_condition_sha256']}`。",
        '']
    target=HERE/'数据与独立盲测结果.md'
    data='\n'.join(lines)
    target.write_text(data)


if __name__=='__main__':
    main()

