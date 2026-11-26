"""Present position source rates and low-support accuracy for each held-aside installation split."""
def rows(load):
    lines=['','### 分来源与支持记录数量','',
           '下表按四个位置来源分别计算达标率，每个来源的 X、Y、Z 均参加统计。总体目标为四来源合并达 70%。','',
           '| 数据分区 | 安装平移 | 有效关节零偏 | 负载响应 | 未知位置场 | 总姿态误差向量 RMS（度） |','|---|---:|---:|---:|---:|---:|']
    budgets=['','| 数据分区 / 支持记录数 | 8 | 16 | 32 | 64 | 128 | 256 |','|---|---:|---:|---:|---:|---:|---:|']
    for role,label in [('development','开发'),('calibration','校准'),('test','已见型号的新安装'),('heldout_model','训练未见的型号')]:
        r=load('training/evaluation/'+role+'/results.json')
        idx=r['source_output_order'].index('deployed_V8')
        rates=r['all']['position_source_rates'][idx]
        lines.append('| '+label+' | '+' | '.join(f'{q:.2%}' for q in rates)+f" | {r['all']['observed_total_vector_rms'][1]:.5f} |")
        budgets.append('| '+label+' | '+' | '.join(f"{r['by_budget'][str(k)]['deployed_source_position_axis_hit']:.2%}" for k in (8,16,32,64,128,256))+' |')
    return lines+['','下表给出每种支持记录数下四来源合并的达标率。']+budgets+['']

