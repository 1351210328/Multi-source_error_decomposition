"""Assemble frozen empirical-training-maximum results and the separate absolute-bound diagnostic."""
import json
from . import envelope_report as rep

def main():
    rep.D=rep.H/'envelope_max_release'
    rep.main()
    d=rep.D
    summary=rep.read(d/'summary.json')
    bound=rep.read(d/'absolute_bound_on_real_development.json')
    registry=rep.read(rep.P/'rebuild_v7_20261121/generation/native/registry.json')['models']
    heavy=[m['synthetic_error_policy']['model_mean_error_target_mm'] for m in registry if (rep.P/'rebuild_v7_20261121/generation/models'/(m['key']+'.json')).exists() and m['reference_payload_kg']>=100]
    original=(d/'RESULTS.md').read_text()
    key='# 单侧包络候选验证'
    title=['# 训练最大幅度的单侧包络验证','','原 2,590 个训练安装中，未知位置分量相对模型名义幅度的逐轴最大值为 X 4.436116、Y 3.836916、Z 4.418990。安全倍率预先固定为 1.0。各机器人和支持数使用同一规则。该阈值来自模拟训练样本，不提供真机来源误差的真值。','','两个已有局部留出面板和 12 个局部密集安装曾用于比较另一条已冻结的策略，本次属于复核。原域和两个稀疏局部面板内实际修正均为零。12 个密集安装的重复评估中修正 255 次，按型号细分后全部 3,456 个位置来源轴条件通过。实机总误差仅在 R2700 四个支持数条件有改善。']
    note=['','## 原生成器绝对界的独立诊断','','原始生成器为未知分量的条件均值输出 tanh 有界场，输出幅度不超过校准系数乘初始幅度。校准系数上限 8，场景目标不超过型号生成中心 C 的 1.2 倍，初始幅度不超过场景目标的 0.35 倍，所以任意单轴条件均值绝对值不超过 3.36C。此式针对原虚拟生成器，实机和观测随机噪声需要单独检验。','','43 个型号的 C 范围为 2 到 7.5 mm，最小界 6.72 mm。实机开发数据按该最小界筛查如下。','','| 实机/工作区 | 最大未知预测绝对值(mm) | 超过6.72 mm的坐标/总坐标 |','|---|---:|---:|']
    for arm,z in bound['by_arm'].items():note.append(f"| {arm} | {max(z['max_abs_mm']):.4f} | {z['exceed_6_72']}/{z['all_candidate_coordinates']} |")
    note+=['',f"在这批真实机器中，仅 UR5 有对应的原生成器型号。原始目录中 {len(heavy)} 个额定负载≥100 kg 型号的最小 C 为 {min(heavy):.6f} mm，给出最小边界 {3.36*min(heavy):.6f} mm，高于全部实机开发预测峰值。真实 R2700 没有已知、可代入的合成生成中心 C，不能把最小目录值当成它自己的参数。此诊断不参与训练最大幅度候选的推断。"]
    text=original.replace(key,'\n'.join(title)).replace('用2590个训练安装估计未知位置场在XYZ轴上的幅度上界分位数。','用2590个训练安装取未知位置场在XYZ轴上的最大归一化幅度。')
    (d/'RESULTS.md').write_text(text+'\n'.join(note)+'\n')
    m=rep.read(d/'COMPLETE.json')
    for f in ('RESULTS.md','absolute_bound_on_real_development.json'):m[f]=rep.sha(d/f)
    m['../envelope_max_report.py']=rep.sha(rep.H/'envelope_max_report.py')
    m['../envelope_absolute_bound.py']=rep.sha(rep.H/'envelope_absolute_bound.py')
    (d/'COMPLETE.json').write_text(json.dumps(m,indent=2))
if __name__=='__main__':main()
