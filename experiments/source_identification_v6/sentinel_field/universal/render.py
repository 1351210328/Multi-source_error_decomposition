from pathlib import Path
import json
H=Path(__file__).resolve().parent
def main():
 d=json.loads((H/'development_results.json').read_bytes());c=json.loads((H/'calibration/result.json').read_bytes());p=json.loads((H/'continuous_priors.json').read_bytes())
 lines=['# 无型号名的连续质量未知位置预测','',
 '在完整输入的直接预测实验中，所有机械参数、支持记录和查询记录的负载质量及质心都已公开。在独立校准中沿用实际混合缺失方式，只更新具备完整机械信息的查询。以下两项均是离线研究比较。',
 '',
 '## 完整信息开发比较','','3,013 个安装参与训练，共 6,024,995 行。433 个不同安装用于开发评价，共 865,685 条物理记录。每档预算在扩展姿态与构成负载对两种采样方式下都覆盖全部查询。连续公式只用公开的机械位移尺度、名义臂展和额定载荷估计幅值先验。幅值根据支持实测残差进一步更新。其方程共四个系数，不含型号或查表。','',
 '|支持数|v5 位置平均（mm）|无型号位置平均（mm）|v5 位置 RMSE（mm）|无型号位置 RMSE（mm）|v5 位置 12 项达标|命名先验|无型号先验|严格剔除目标型号训练后|',
 '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for b,v in d['by_layout']['both'].items():
  names=['v5','named_prior','continuous_prior','strict_heldout_model_prior'];old=v['v5'];gen=v['continuous_prior']
  l=[b if b!='all' else '合计',f"{old['mean_norm_mm_deg'][0]:.4f}",f"{gen['mean_norm_mm_deg'][0]:.4f}",f"{old['vector_RMSE_mm_deg'][0]:.4f}",f"{gen['vector_RMSE_mm_deg'][0]:.4f}"]
  l.extend([f"{v[n]['all12_position_orientation'][0]*100:.3f}%" for n in names]);lines.append('|'+'|'.join(l)+'|')
 lines+=['','严格留一型号的 43 组实验，在拟合空间协方差、幅值回归、质量斜率先验时，都剔除了该型号的全部训练安装。位姿计算使用其公开名义运动学。它检验了未知位置分支在这些仿真型号间的转移能力。v5 是此前在全部 43 型上训练好的对照，缺失信息回退分支在全新机器人上的精度仍需独立评价。开发集未覆盖新厂家、几何族之外的机器人以及真实安装。','',
 '## 混合缺失的独立校准','',
 '427 个独立安装覆盖 853,060 行，每档查询均完整计数。校准方案沿用世界坐标划分、每个安装的字段可见性和采样布局。无型号直接场只更新未知位置与对应总位置，其它输出保留 v5。缺失必需机械字段、支持的负载质量或质心时，整组回退。仅个别查询负载信息缺失时，该查询回退。有 135 个安装触发；触发查询 1,624,080 次，占 31.73%。其余 3,494,280 次的预测保持原值。','',
 '|支持数|总体总位置均值 v5→无型号（mm）|总体位置 RMSE v5→无型号（mm）|总体位置12项 v5→无型号|触发子集均值 v5→无型号（mm）|触发子集 RMSE v5→无型号（mm）|触发子集12项 v5→无型号|',
 '|---:|---:|---:|---:|---:|---:|---:|']
 for b in c['aggregate']['all']['by_budget']:
  l=[b if b!='all' else '合计']
  for n in ['all','triggered']:
   a=c['aggregate'][n]['by_budget'][b];v,w=a['v5'],a['field_branch']
   for k in ['mean_norm_mm_deg','vector_RMSE_mm_deg','all12_position_orientation']:
    m=100 if k.startswith('all12') else 1;sfx='%' if m==100 else ''
    l.append(f"{m*v[k][0]:.4f} → {m*w[k][0]:.4f}{sfx}")
  lines.append('|'+'|'.join(l)+'|')
 lines+=['','六档总体总位置均值、位置向量 RMSE 和位置 12 项达标率均改善。本可见性规则不调整姿态。分层及各轴的实际分子、分母与按型号分层的配对区间见 calibration/result.json。','',
 '独立研究接口为 predict_public.py。实际未知型号只要具备受支持的六轴几何、正额定载荷及所需公开字段，即可由相同数值公式推断。接口测试对未知场直接删除型号名或写入新名字得到了逐值相等的结果。实际部署能力还依赖提供这些几何参数的上游接口和适合的真实误差机制。连续质量模型继承当前仿真均值的 tanh 场假设和小重复噪声尺度。']
 (H/'无型号未知场开发与独立校准.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
