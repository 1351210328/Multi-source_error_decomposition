"""Summarize completed, frozen research runs; never modify any release or weights."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;P=H.parent
def read(f):return json.loads((H/f).read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    with (H/'matched_real.csv').open() as f: real=list(csv.DictReader(f))
    cp=read('confirmation/summary.json');iv=read('guard/envelope_max_confirmation/COMPLETE.json')
    prior=read('physical/envelope_max_release/summary.json');new=read('local_native_confirm/VERIFIED.json');gp=read('experts/diagnostic_scores/COMPLETE.json')
    regressed=any(r['failed_per_model_source_axis_groups']>0 for r in cp.values())
    changed=sum(r['changed_axes'] for r in cp.values());ww=iv['changed_queries_metric_regressions']
    minbest=sum(float(r['envelope_max'])<=float(r['best_prior_code'])+1e-12 for r in real if int(r['support'])==64)
    history_met=minbest==6
    q='本轮继续以重构 V7 作为研究基准。冻结的保守修正在 KR210-R2700 上取得局部总量改善；六个工位的历史最优目标尚未达到。'
    issue=('独立确认发现单次位置分量指标退化。' if regressed else '独立确认中单次分量精度通过，但关闭未知来源时，归因占比和响应幅度指标有退化。') if regressed or ww else ('新增的测试中，修正实际触发，逐项检查通过。' if changed else '新增的测试中，候选没有改变位置分量预测。')
    sections=[f"""# 重构 V7 总位置误差优化与分量保全复核

2026 年 11 月 21 日。{q}{issue}

## 比较对象及判据

基准模型使用世界坐标系，四个物理来源依次是安装平移、有效关节零偏（含折入第一轴的安装轴向转角）、负载响应、未知位置场。本轮在服务器 genshin 环境中固定重构 V7 的权重，优化在每个工位使用支持记录的推理过程。候选只能使用本工位的支持记录以及查询的理论数据。所有候选的总位置和四项相加保持闭合。为缩小归因变化的范围，安装平移、关节零偏、负载三个位置来源以及全部姿态预测均逐值固定；总位置的任何变化均由第四个位置来源承担。冻结权重为 `665d5a5b5fe50684908433815f6aa8451fb6231f01c89c2fa4aaf27828eb690a`。

实机评测有四台项目机器人，以及公开 KR300 的两个工位。支持和查询在同一工位，按姿态分开。8、16、32、64 条支持各取五组；每个单元先算 XYZ 三轴绝对残差均值，再按原评测规则汇总。KR300 按查询姿态等权，主表使用载荷已知的条件。全部同区实机复算涵盖 240 个抽样与资料条件组合，主表为其中 120 个。同机型、同支持数、同划分逐格比较，历史最优允许来自不同版本。使用保存的测量记录做离线预测；实机分量没有独立真值。

有来源真值的仿真按来源和坐标轴检验固定容差命中数、MAE 和 RMS。位置容差为 ±0.158004 mm。位置分量条件真值指同一条件下的来源均值，逐次随机测量误差另计。任一有标签组出现退化便记录，即使总体指标或其他来源更好。主动干预另检查实际改变某一来源时模型有多少响应归到了目标来源，又有多少归到了其他来源。

## 实机总位置平均绝对误差

单位为 mm。几何专家用本工位支持姿态的交叉验证选择几何回归与高斯过程模型；将其总量修正归入未知场的诊断已在有源真值的面板上实测。保守候选使用 2,590 个训练安装中各轴的最大归一化未知场幅度作界，在原预测超过该界而支持数据估计的修正也指向界内时，至多移动到最近的边界。这个经验界在部署条件下仍需验证。

| 工位 | 支持数 | 历史项目最优 | 对应版本 | 重构 V7 | 几何专家诊断 | 保守候选 | 保守候选距历史最优 |
|---|---:|---:|---|---:|---:|---:|---:|"""]
    names={'UR5':'UR5','R2700':'KR210-R2700-2','R3100':'KR210-R3100','R3330':'KR240-R3330','W1':'KR300 工位 1','W2':'KR300 工位 2'}
    vs={'frozen_v012':'839 安装，种子 41','reference_839':'839 安装参考版','rebuild':'重构 V7'}
    for r in real:
        sections.append('| {} | {} | {:.6f} | {} | {:.6f} | {:.6f} | {:.6f} | {:+.6f} |'.format(names[r['site']],r['support'],float(r['best_prior_code']),vs.get(r['prior_version'],r['prior_version']),float(r['reconstructed']),float(r['GP']),float(r['envelope_max']),float(r['remaining_gap'])))
    sections.append(f"""
在 24 个主要实机条件中，保守候选相对重构 V7 有 4 项改善，20 项相同，10 项达到各自的历史最优，64 条支持时为 {minbest}/6。这里的改善按五次抽样的平均数计算。R2700 的 64 条支持条件下五次均改善，逐次 MAE 降幅为 0.000649 至 0.002489 mm；8 条支持时五次中有一次 MAE 增加 0.000152 mm。完整抽样标识和其他资料条件的结果保存在服务器。主表比较的是离线预测精度。

## 有来源真值的测试

- 原正式协议包括开发、校准、已见型号测试、留出型号、单来源干预与额外 M-800 测试。45,360 个支持条件和 45,448,050 次查询评价均未触发局部修正。保守候选另从其中抽出 194,550 次查询，独立前向核对了四源及总量的全部六维输出，逐字节一致。因此原正式测试四源位置单轴命中率继续为已见型号 74.82%、留出型号 74.31%。
- 为评测修正真正生效的条件，第一批另生成 24 个 Isaac Sim 固定安装，来自 6 个六轴型号，12 个用于开发、12 个用于测试，合计 48,470 条独立记录。保守候选在后 12 个安装、6 档支持、8 种输入完整度和两个姿态折的 1,160,880 次查询中改动了 255 次；按型号、预算、资料与来源坐标轴拆分，3,456 个位置条件全部通过。每个条件分别核对命中数、MAE 和 RMS。
- 最终候选锁定后，另生成 6 个型号的 12 个全新安装，共 {new['rows']:,} 条独立记录、{new['native_pose_mass_replays']:,} 次 Isaac Sim 原生姿态与载荷回放。每个安装有 200 个姿态和 5 档质量。下表分别采用原未知场、换用相同能量但不同空间规律的未知场、只改变理论坐标记录、同时改变理论与实测坐标记录。只改理论坐标的试验按事前约定将参考偏差归入未知项；两端同偏时来源真值维持原值。
- 表中“改变坐标数”是发生修正的查询坐标次数，同一原始记录可在不同预算、信息完整度、姿态折下反复计分。“退化组”按型号、预算、资料完整度、未知来源的单轴拆分，其余三个位置来源与所有姿态逐值相同。

| 新安装上的测量条件 | 查询评价次数 | 改变坐标数 | 单次绝对残差增大的坐标数 | 退化组数 / 总组数 |
|---|---:|---:|---:|---:|""")
    labs={'ordinary':'原生成规律','alternate_field':'替换未知场的空间规律','command_only':'理论位置带参考偏差','common_mode':'理论与实测带相同参考偏差'}
    for k,r in cp.items():sections.append(f"| {labs[k]} | {r['n']:,} | {r['changed_axes']:,} | {r['individual_abs_worse']:,} | {r['failed_per_model_source_axis_groups']} / {r['groups']} |")
    sections.append(f"""
同一批最终确认安装另进行了 {iv['paired_episodes']:,} 个成对干预条件。每次只关闭一个来源，使用原生的 8 种机械开关状态重算来源增量，并保持支持与查询的姿态、载荷和重复噪声配对。在至少一侧预测实际改变的查询上，既有归因指标中退化的比较项数为 **{ww}**。指标含目标来源响应、其他来源串扰和响应分配，具有不同的计数单位，不能加到上表的退化组数中。按型号、预算和资料完整度拆分后，目标来源响应残差 RMS、其他来源串扰 RMS、四源合计响应残差 RMS 均通过。20 项退化均来自关闭未知来源的条件，其中 16 项是响应能量占比偏差，4 项是响应幅度增益偏差；同一安装可以出现在多个汇总条件中。以实际改变的 1,235 次查询为例，未知来源响应残差 RMS 从 2.603452 降至 2.559695 mm，但归给未知项的预测变化能量占比从 36.369% 降至 35.696%，本次干预的原生真值为 100%。原始数值见 `guard/envelope_max_confirmation/attribution_metrics.csv`。

## 各候选的取舍

| 冻结候选 | 实际结果 | 对来源精度的判断 |
|---|---|---|
| 本工位拟合的几何模型与高斯过程 | 64 条支持时六个工位总 MAE 均比重构 V7 小。R2700、R3330 和公开 KR300 两个工位均优于各自历史最优 | 把总量修正归入未知项后，第一批局部盲测的未知来源 X/Y/Z 三轴 MAE 全部升高。四源综合命中率也由 65.61766% 降至 65.61692% |
| 用支持数据拟合各轴的未知场修正 | KR300 两工位 64 条支持的总 MAE 降至 0.042705 和 0.038591 mm | 在留出型号局部测试上，未知项 X 轴命中数由 1,131 降至 1,112，Y 轴由 1,224 降至 1,223 |
| 修正理论 TCP 与独立几何参考的偏差 | UR5 的 64 条支持总 MAE 由 0.310111 降至 0.298243 mm | 仅理论坐标带偏差时有 57/3,528 项退化，理论与实测同偏时有 307/3,528 项退化 |
| 训练幅度第 95 百分位的单侧修正 | R2700 的 64 条支持总 MAE 降至 0.066336 mm | UR20 仅测位置时，128、256 条支持下未知来源 Z 轴 MAE 分别增加 0.000611、0.001210 mm |
| 训练最大幅度的单侧修正 | R2700 在 8、16、32、64 条支持均有改善，其余五个工位与重构 V7 一致 | 第一批局部盲测有实质改动且通过逐分量检查；最终独立确认见上表和干预结果 |

现有实机记录只给出了总误差。对同一条记录，如果把安装、关节、负载和未知四个预测向量都逐值固定，加和得到的总误差也会固定。要让总预测改善，就必须改变至少一项预测；其精度能否维持，需要来源真值或额外的可检验物理约束。单侧修正有一个简单的条件保证：当某轴真实未知值位于给定区间内，从区间外朝最近边界移动不会增大该轴的绝对残差。由训练样本所得的区间不能为真实安装的未知来源给出无条件保证。

## 服务器复核材料

项目根目录为 `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition`。本轮研究代码、数据、模型散列、原始指标、盲测回执与决策统一保存在 `total_preserve_20261121/`。服务器同目录有 `matched_real.csv`（所有候选和历史版本的 24 项主对照）、`field_formal/real.csv`（各输入条件）、`confirmation/unknown_by_stratum.csv`（新盲测逐项结果）、`guard/envelope_max_confirmation/response_matrix.csv`（单来源干预的完整矩阵）与 `decision.json`。重构基准权重仍位于 `rebuild_v7_20261121/training/best.pt`。服务器根目录的 `manifests/active_world_model.json` 原先指向 `experiments/marginal_hits_v7/release.json`（重构前 V7）；本轮没有切换这个入口。保守研究候选的调用入口为 `total_preserve_20261121.physical.envelope_max_forward.forward(net, packed)`。
""")
    (H/'RESULTS.md').write_text('\n'.join(sections),encoding='utf-8')
    release=json.loads((P/'rebuild_v7_20261121/training/release.json').read_bytes());fp=P/'rebuild_v7_20261121'/release['checkpoint'];assert digest(fp)==release['checkpoint_sha256']
    checks=['RESULTS.md','PROTOCOL.md','matched_real.csv','physical/envelope_max_release/frozen.sha256','confirmation/summary.json','confirmation/unknown_by_stratum.csv','guard/envelope_max_confirmation/COMPLETE.json','local_native_confirm/VERIFIED.json','field_lock.sha256','physical/envelope_release/frozen.sha256','reference_candidate/frozen.sha256','experts/diagnostic_scores/diagnostic_lock.sha256']
    pointer=P/'manifests/active_world_model.json';actual=json.loads(pointer.read_bytes());assert digest(P/actual['release'])==actual['release_sha256']
    decision=dict(research_baseline='rebuild_v7_20261121',existing_global_release_pointer=actual['release'],global_pointer_sha256=digest(pointer),sha256=digest(fp),production_pointer_modified=False,all_six_history_met_at_64=history_met,ordinary_and_shifted_source_groups_passed=not regressed,active_attribution_metrics_all_passed=(ww==0),new_confirmed_corrected_axis_count=changed,comparison_source='same-workspace archived real data and independent labelled simulation; true source accuracy on real data unobservable',artifacts={k:digest(H/k) for k in checks})
    (H/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(json.dumps({k:v for k,v in decision.items() if k!='artifacts'},indent=2))
if __name__=='__main__':run()

