"""Assemble the v6 research release and distinguish frozen-total and alternative-total evidence."""
import hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ST=HERE.parent;ROOT=ST.parents[1]
def read(path):return json.loads(path.read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pair(arr,j=0):return [float(a) for a in arr[[0,2],j]]
def fmt(v):return f'{100*v:.4f}%'
def main():
    t=read(HERE/'results.json');l=read(HERE/'lock.json');r=t['all']
    for f,h in l['checksums'].items():assert digest(Path(f))==h
    cv=read(ST/'covariance/development.json');p=read(ST/'paired_visibility/results.json')
    new=read(HERE/'new_load_test.json');compat=read(HERE/'public_verification.json')
    assert compat['total_identical'] and compat['base_rejected'] and t['identical_frozen_totals']
    assert all(x==855965 for x in r['rows_by_budget']) and t['installations']==427
    joint=np.asarray(r['four_sources_same_axis']).mean(0).reshape(3,2,3).mean(2)
    twelve=np.asarray(r['four_sources_three_axes']).mean(0)
    source=np.asarray(r['single_axis']).mean(0).reshape(3,4,2,3).mean(3)
    vec=np.sqrt(np.square(np.asarray(r['axis_rmse'])).mean(0).reshape(3,4,2,3).sum(3))
    upper=np.mean(r['upper_three_axes'],0)
    nn=np.array(r['rows_by_budget']);n=len(nn);N=int(nn.sum())
    lines=['# 工作站世界坐标下的误差来源识别','',
    '本轮沿用由优化前总位置残差平均长度确定的固定位置容差 0.15800355 mm，姿态容差 0.00359388°。研究发布版本逐条保留第五版的总误差和姿态分解，只在公开的安装平移/旋转、关节偏置和柔度完整且各负载质量未知时，通过支持样本的位置及可选实测姿态重新估计负载贡献。输入仍允许缺少实测姿态。独立确定的负载组标识用于关联观测，不作为质量的数值。内部推定的负载用于计算误差贡献，公开参数补全字段维持旧接口行为。','',
    '## 数据和选择','',
    '标准样本集覆盖43种六轴机械臂、4,300个安装及8,599,705条原始记录。3,013个训练安装、6,024,995条观测用于本轮拟合；433个开发安装的六档查询用于评估。训练先用名义运动学、雅可比和负载重力矩估计现场缺失参数，再按八种开关状态重建对TCP的贡献。开发时比较全局替换及仅在物理参数完整、质量未知时启用这一方法，同时比较从来源标签学习未知场协方差的候选。按预先写定的逐源达标率和同轴联合达标率选定了负载条件分支。锁定后检查 427 个测试安装，实际包含 41 个型号；该标准分区亦曾用于前期研究展示。','',
    '## 锁定测试','',
    f'独立于本次拟合的测试包含 {int(nn[0]):,} 条不同观测，六档支持预算共 {N:,} 次查询。以下按记录、预算等权，位置单项和同轴四项均按 X/Y/Z 等权，12项要求同一条记录的四个来源在三个轴同时合格。','',
    '| 指标 | 第五版 | 本轮模型 |','|---|---:|---:|']
    def row(k,vals):lines.append('| '+k+' | '+' | '.join(fmt(v) for v in vals)+' |')
    for j,s in enumerate(['安装','关节零偏','负载响应','未知']):row(s+'位置单源达标率',source[[0,2],j,0])
    row('位置四源同轴',pair(joint));row('位置12项',pair(twelve));row('姿态12项',pair(twelve,1))
    lines+=['',f'在固定总残差下，位置12项均达标的理论上限为 {fmt(upper[0])}。按安装/型号或原始行加权时结果可能不同；分组命中与配对区间记录在 evaluation/results.json。','',
    '| 支持记录数 | 第五版位置12项 | 本轮位置12项 |','|---:|---:|---:|']
    for b,v in zip(t['budgets'],np.array(r['four_sources_three_axes'])):row(str(b),v[[0,2],0])
    lines+=['','## 信息可见性与模型局限','',
    f"在匹配的 {p['scenes']} 个不同机型开发安装（{p['unique_rows']:,} 条不同查询）上，固定旧模型、命令、支持和查询编号，通过有控制地公开一个字段比较观测条件。位置四源同轴达标率，依次为只给必须字段 {fmt(p['all'][0][4])}、另给安装平移 {fmt(p['all'][1][4])}、另给支持实测姿态 {fmt(p['all'][2][4])}、两者都提供 {fmt(p['all'][3][4])}。这里只表示同一仿真条件下增加信息的效果，并不假设真实工位可无成本获取这些测量。",'',
    '在433个开发安装、32条支持、公开全部物理输入时，独立静力重算确认三项已知机械源的位置RMSE约为0.00026–0.00033 mm。该组的主要偏差来自未知场。实际生成方程中也能构造安装平移和未知常值相互抵消的不同场景；参数构造、其在连续分布中的意义、独立PhysX有限精度复核在 identifiability/ 中。','',
    '锁定后又在8种重新生成的匿名连续几何、16个安装上专门提供机械参数并遮挡负载质量。固定0.15800355 mm容差，以下为窗口内每轴四源联合命中率，按6档预算平均。','',
    '| 新几何支持条件 | 第五版 | 本轮 |','|---|---:|---:|']
    z=np.array(new['mean_hit_rate'])
    row('仅实测位置',z[:,0,0]);row('同时实测位置和姿态',z[:,1,0])
    lines+=['','现存四台自有实机和公开KR300均未恢复可验证的固定工位世界基准，也缺少四来源独立真值。本报告的来源识别与新几何迁移结论限于所述模拟实验。','',
    '## 工件','',
    '正式研究推断入口为 predict_world.py，使用 genshin。源估计与物理反演记录在 mechanics/，锁定权重为 mechanics/load_gate/best.pt。新阈值方法的开发与测试管线见 evaluation/。sentinel_field/ 另行研究是否可直接预测未知误差并改善总误差，该路线可能改变逐条总输出，与本轮正式版本分开记录。']
    (ST/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    paths=[ST/'RESULTS.md',ST/'predict_world.py',HERE/'lock.json',HERE/'protocol.json',HERE/'new_load_test.json',HERE/'results.json',HERE/'public_verification.json',ST/'sentinel/results.json',ST/'identifiability/native_result.json',ST/'paired_visibility/results.json',ST/'mechanics/load_gate/selection.json',ST/'covariance/development.json']
    out=dict(checkpoint=str(Path(l['checkpoint']).relative_to(ROOT)),checkpoint_sha256=digest(Path(l['checkpoint'])),code_dir=str(Path(l['code_dir']).relative_to(ROOT)),world_entry=str((ST/'predict_world.py').relative_to(ROOT)),predecessor='experiments/fixed_tolerance_v5/release.json',position_threshold_mm=l['position_mm'],rotation_threshold_deg=l['orientation_deg'],files_sha256={str(f.relative_to(ST)):digest(f) for f in paths})
    (ST/'release.json').write_text(json.dumps(out,indent=2))
    print(joint.tolist(),twelve.tolist(),vec[[0,2],:,0].tolist())
if __name__=='__main__':main()

