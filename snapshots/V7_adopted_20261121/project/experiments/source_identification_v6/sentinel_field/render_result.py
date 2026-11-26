"""Write the complete-input experiment's six-budget results table."""
from pathlib import Path
import json
H=Path(__file__).resolve().parent
def main():
 d=json.loads((H/'development_result.json').read_bytes())
 rows=['# 连续质量未知场的开发集结果','',
       f"训练用 3,013 个安装的 6,024,995 行，开发用另外 {d['installations']} 个安装的 {d['unique_rows']:,} 行。全部机械参数和连续质量在推断时公开。每档支持数均对同一批开发安装进行两种采样，表中按查询等权合并。每个安装的测量、支持和查询在两个模型间完全配对。", '',
       '|支持记录|总位置平均残差，v5→新场（mm）|总位置向量 RMSE，v5→新场（mm）|未知位置三轴全部达标，v5→新场|四源同一位置轴同时达标，三轴平均，v5→新场|四源三个位置轴 12 项全部达标，v5→新场|',
       '|---:|---:|---:|---:|---:|---:|']
 for k,pair in d['aggregate']['both'].items():
  vals=[pair['v5'],pair['bounded_field']]
  a=[k if k!='all' else '合计']
  for key,scale,indices in [('mean_norm_mm_deg',1,[0]),('vector_RMSE_mm_deg',1,[0]),('unknown_three_axis_position_orientation',100,[0]),('four_sources_on_same_axis',100,[0,1,2]),('all12_position_orientation',100,[0])]:
   numbers=[sum(v[key][i] for i in indices)/len(indices)*scale for v in vals]
   a.append(' → '.join(f'{x:.4f}' for x in numbers)+('%' if scale==100 else ''))
  rows.append('|'+'|'.join(a)+'|')
 p=d['aggregate']['both']['all'];v=p['v5'];f=p['bounded_field'];ci=d['paired_95pct_interval_bounded_minus_v5']
 rows+=['','区间按机器人型号分层、以安装为抽样单元进行 4,000 次配对重采样。',
        f"总位置向量 RMSE 的变化（新场减 v5）为 {f['vector_RMSE_mm_deg'][0]-v['vector_RMSE_mm_deg'][0]:+.5f} mm，95% 区间 [{ci['vector_RMSE'][0][0]:+.5f}, {ci['vector_RMSE'][0][1]:+.5f}] mm。位置 12 项达标率的变化为 {100*(f['all12_position_orientation'][0]-v['all12_position_orientation'][0]):+.3f} 个百分点，95% 区间 [{100*ci['all12'][0][0]:+.3f}, {100*ci['all12'][0][1]:+.3f}]。",
        f"姿态向量 RMSE 从 {v['vector_RMSE_mm_deg'][1]:.8f}° 变为 {f['vector_RMSE_mm_deg'][1]:.8f}°，姿态 12 项达标率分别为 {100*v['all12_position_orientation'][1]:.4f}% 与 {100*f['all12_position_orientation'][1]:.4f}%。仿真生成器设定未知姿态误差恒为零。", '',
        '12 项位置指标与未知项三轴同时达标的比例在此表相同，原因是完整输入下两模型的三项已知机械源在每一轴都达标。两种采样方式各自的六档指标、XYZ 三轴逐项结果、姿态和置信区间保存在 development_result.json。开发结果仅覆盖完整信息和当前生成机制。']
 (H/'完整输入候选结果.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':main()
