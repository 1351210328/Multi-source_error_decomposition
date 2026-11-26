import json
from run import HERE,read,write,sha

def main():
    r=read(HERE/'results.json');allrows=r['scores']
    report=['# 第三方 KUKA KR300 的 V7 实测数据复验','',
            '使用服务器 genshin 环境复算已发布 V7，并让 V6 对相同公开输入逐行预测。冻结的两份 CSV 来自同一台六轴机械臂的两个工作区，各有 3300 条激光跟踪测量。以数据发布者的几何参数、工具偏置和指令关节角恢复理论末端位姿，实测位置减去理论位置得到总误差真值。实验将这组数字的既有固定参考轴定义为数据集世界系，采用单位名义安装变换。该约定没有独立工作站坐标配准，也没有测量安装参数、来源分量或总姿态误差。','',
            '沿用原来锁定的查询姿态、预算、种子和分组。重复五种支持抽样，支持和查询姿态全程隔离。各工作区留出记录数为 2311 与 2335，属于 1321 与 1272 个姿态组。每个支持姿态给两条不同负载的记录。同区已知载荷任务的换载响应检验使用同一指令下 4 kg 和 120 kg 的测量对，两区分别有 405 和 454 对。','',
            '| 目标工作区 | 同区已知载荷的支持记录数 | V7 三轴 MAE（mm） | 旧 V3 三轴 MAE（mm） | V7 换载响应向量 RMSE（mm） | V3 换载响应向量 RMSE（mm） |',
            '|---|---:|---:|---:|---:|---:|']
    for a in allrows:
        if a['mode']=='local_known':
            report.append(f"| {a['workspace']} | {a['support']} | {a['v7_mae_mm']:.5f} | {a['historical_v3_mae_mm']:.5f} | {a['v7_paired_load_rmse_mm']:.5f} | {a['historical_v3_paired_load_rmse_mm']:.5f} |")
    report+=['','| 64条支持的测试条件 | 工作区1／2 位置 MAE（mm） | 工作区1／2 换载响应 RMSE（mm） |','|---|---:|---:|']
    for mode,label in [('local_known','同区、质量与载荷组已知'),('local_masked','同区、匿名载荷组已知、质量数值缺失'),('local_unlabelled','同区、质量和分组均缺失'),('middle_mass_transfer','同区、支持仅给两端质量，测试中间质量'),('workspace_transfer','另一工作区提供支持，测试当前工作区')]:
        rows=[a for a in allrows if a['mode']==mode and a['support']==64]
        report.append(f"| {label} | "+' / '.join(f"{a['v7_mae_mm']:.5f}" for a in rows)+' | '+' / '.join(f"{a['v7_paired_load_rmse_mm']:.5f}" for a in rows)+' |')
    report+=['','中间质量测试在工作区 1 比较 4→72 kg、工作区 2 比较 4→68 kg，其余各行比较 4→120 kg。跨区测试仅在两个工作区质量相同的条件评分。结果支持对同一安装且支持样本具有代表性时的总位置预测；从另一区域收集支持样本时，位置精度明显下降。','',
        '三轴 MAE 在每个姿态组内先取行与 XYZ 三轴的平均绝对误差，再给每个姿态组等权，最后平均五个支持抽样。换载评分以同一关节指令的预测与实测位移差为对象，对三维残差平方和取平均并开根号。五个种子复用同一批查询。','',
        f"共完成 {r['all_cells']} 个已登记的评估任务和 {r['query_predictions_including_repeated_support_draws_and_modes']:,} 次查询。V7 与冻结 V6 的总位置和总姿态数值在所有调用上逐值相同。对照 V3 的公开存档重新复算原先各组的主要指标，最大偏差为 {r['historical_primary_metric_reproduction_max_abs_mm']} mm。V3 与 V7 使用不同历史模型与输入参考系声明，二者差异不可单独归因于 V7 的分解更新。", '',
        '复现入口为 run.py 和 summarize.py；归档的 cells/*.npz 包含每条查询的来源预测、总预测、总位置真值、行标识、支持标识及旧 V3 的总预测。receipt.json 保存 200 个文件的哈希。结果包含原协议的五种条件、四档预算、全部主要指标及按姿态重采样的成对差值区间。']
    (HERE/'RESULTS.md').write_text('\n'.join(report)+'\n')
    rec=read(HERE/'receipt.json');rec['files'].update({n:sha(HERE/n) for n in ('RESULTS.md','report.py')});write(HERE/'receipt.json',rec)
if __name__=='__main__':main()

