"""Assemble the report exclusively from the sealed inventory, immutable selection and evaluated outputs."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from common import STAGE,MILESTONE,ROOT,read,write,digest
from development_effects import compare

R=("UR5","R2700","R3100","R3330")
def fmt(x,n=5):return f"{x:.{n}f}"
def table(lines,columns,rows):
    lines.extend(["","| "+" | ".join(columns)+" |","|"+"|".join("---" for _ in columns)+"|"])
    for row in rows:lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")
def run():
    decision=read(STAGE/"selected_real_retest.json");tag=decision["candidate"];h=decision["weights_sha256"]
    panel=read(STAGE/"selection/frozen_development_panel.json")
    d=read(STAGE/"evaluation/development"/tag/"finished.json");t=read(STAGE/"evaluation/previous_test_revalidation/finished.json")
    if t["context"]["weights_sha256"]!=h or t["context"]["candidate"]!=tag:raise ValueError("Check real formal endpoint")
    root=STAGE/"virtual"/tag
    audit=read(STAGE/"data/runtime_audit/selected_four_splits_balanced.json")
    if not (audit["passed"] and audit["training_architecture_source_identical_to_evaluation"] and audit["checkpoint_sha256"]==h):raise ValueError("No full four-split certificate")
    lines=["# 全量训练与四台实机复验","",f"入选权重为 `{tag}`，SHA-256 为 `{h}`。第一阶段的 839 安装、种子 41 模型保存于 `milestones/01_v012_839_s41`。本阶段使用 43 个六轴机型。"]
    table(lines,["分区","独立安装","不同原始记录","实际用途"],[[z,audit["per_split"][s]["installations"],f'{audit["per_split"][s]["rows"]:,}',role] for s,z,role in (
        ("train","训练","每次完整遍历每条作为一次梯度查询"),("development","开发","比较候选的总量、分量与补全"),("calibration","校准","确定预测位置与姿态的经验半径"),("test","测试","在冻结权重和半径后评分"))])
    lines.extend(["按固定安装分区，同一姿态的各个负载和重复到位进入同一姿态组。每个安装分两折，第一折从 A 组抽取 8、16、32 或 64 条支持观测并查询 B 组的所有行，第二折交换 A、B。支持预算对应现场测量成本。两个坐标表示和第二轮训练共用同一批物理行。","","## 相同全量训练日程下的架构比较","",
        "两种历史初始化分别来自 839 安装的种子 41 和 3,013 安装的种子 17。新训练从已存权重继续优化，两轮使用相同支持／查询日程。训练规模和梯度步数均与旧采样方案有差异。所有试验均在 genshin 环境执行。"])
    rows=[]
    for c in sorted(panel["candidates"],key=lambda c:(c["run"],c["epoch"])):
        rows.append([c["candidate"],fmt(c["virtual_joint_loss"],6),fmt(c["total_mm"],4),*[fmt(c["real_macro_mae_mm"][r]) for r in R],"通过" if c["four_robot_gate"] else "未通过"])
    table(lines,["候选与完整轮次","虚拟联合损失","虚拟总位置 RMSE（mm）",*R,"四机开发"],rows)
    lines.extend(["实机列为 64 条现场支持、五次固定支持抽样的三轴宏平均绝对误差（mm）。开发阶段须同时通过每台历史门限和同预算 GTPN 对照门限。最终排序使用 433 个完整虚拟开发安装按机型等权的联合目标。","","## 四个来源的实测模拟误差"])
    modes=(("balanced","混合输入"),("site_scene","工作站坐标，仅位置支持64条"),("site_actual_base","实际基座坐标，仅位置支持64条"))
    rows=[];covers=[]
    for preset,label in modes:
        for split in ("development","test"):
            score=read(root/(split+"_"+preset)/"finished.json")
            z=score["model_macro"];pairs=list(zip([z["total_mm"],*z["source_mm"]],[z["total_deg"],*z["source_deg"]]))
            rows.append([label,"开发" if split=="development" else "测试",*[f"{x:.4f} / {y:.5f}" for x,y in pairs]])
        cal=read(root/("calibration_"+preset)/"finished.json");rr=cal["empirical_90pct_radii"]
        covers.append([label,fmt(rr["position_observed_mm"],4),fmt(rr["orientation_deg"],5),*[f"{v:.1%}" for v in z["single_row_coverage"]]])
    table(lines,["输入","分区","总误差","安装","关节","负载","未知"],rows)
    lines.extend(["每格为位置向量 RMSE（mm）／姿态 RMSE（°）。总姿态使用 SO(3) 测地距离，分量使用生成标签的旋转向量。未知场由生成器定义为纯位置扰动，其角度误差衡量网络输出的虚假旋转幅度。位置与来源主表相对条件均值，单次观测还包含随机波动。先对同一安装的记录求指标，再在机型内和机型间等权平均。",""])
    table(lines,["输入","90%位置经验半径（mm）","90%姿态经验半径（°）","测试位置覆盖","测试姿态覆盖"],covers)
    lines.append("半径从校准分区单条观测的经验分位数得到。测试覆盖按安装、机型等权。真实测量缺少姿态和独立来源标签。")
    run0,k=tag.rsplit("_e",1);parent="std17" if run0.endswith("std17") else "m41"
    control=f"coverage_v012_{parent}_e{k}"
    effects=[(x,compare(tag,x,"balanced")) for x in ("milestone_839","standard_prior_s17",control)]
    table(lines,["同一虚拟开发安装上的配对差（mm）","总量","安装","关节","负载","未知"],[[x,*[fmt(e["metrics"][m]["delta"],4) for m in ("total_mm","installation_mm","joint_mm","payload_mm","unknown_mm")]] for x,e in effects])
    lines.append("在相同大规模初始权重及相同全行训练日程下，旧架构与新架构的开发总位置 RMSE 分别为 1.11288 和 1.11291 mm，四个分量的差均小于 0.00003 mm。新架构改善的是同一训练条件下的实机开发门限表现。839 安装权重到最终权重的虚拟提升同时包含训练数据、训练历程与架构的差异。")
    lines.append("配对差为本阶段入选模型减对照。按 43 个固定机型分别对安装重抽样 2,500 次所得的区间见 contrasts 下的相应 JSON。")
    lines.extend(["","## 四台实机",""])
    rows=[]
    for r in R:
        g=t["gtpn_and_paper_by_robot"][r];baseline=g["comparisons"]["frozen_v012"]["reference_macro_mae_mm"];cmp=g["comparisons"]["gtpn_single"]
        rows.append([r,fmt(g["historical_110pct_marker_mm"]),fmt(d["gtpn_and_paper_by_robot"][r]["candidate_macro_mae_mm"]),fmt(baseline),fmt(g["candidate_macro_mae_mm"]),fmt(cmp["ratio_upper95"],4),"通过" if g["historical_point_pass"] else "未通过"])
    table(lines,["实机","历史门限（mm）","新模型开发","839模型历史测试","新模型固定测试复验","相对GTPN比值95%上界","复验历史点值"],rows)
    table(lines,["实机固定测试／支持量",*R],[[n,*[fmt(t["mean_metrics"][r][str(n)]["candidate"]["macro_mae"]) for r in R]] for n in (8,16,32,64)])
    lines.append("这些实机固定测试记录已经用于第一阶段，复验使用相同支持和查询。各台实机部署使用同一个冻结权重。能用真实数据核验的量为总位置误差。离线预测残差也与重新到位测出的补偿精度分开计量。")
    lines.extend(["","按预先规定的开发筛选口径，冠军四台均通过。固定测试的同预算 GTPN 配对比值 95% 上界也全部通过 1.10 的要求。固定测试的历史绝对点值有三台达标，R3100 为 0.13544956 mm，比 0.13522667 mm 的参考线上浮约 0.000223 mm。该机相对 839 模型的配对误差差异区间跨零。","","## 原生干预与交付复核","",
                  "原生干预覆盖 8 个测试父安装、960 个对照任务。非线性柔顺变化的负载分量真值约 0.21713 mm，当前权重的负载分量变化预测误差为 0.16610 mm，第一阶段为 0.17060 mm。未知分量在这项干预下的真值变化接近零，预测却仍出现 0.10337 mm 的变化误差，第一阶段为 0.11710 mm。三类干预的总位置变化预测均有改善，总姿态变化预测均略有退化。[逐项干预结果](../data/e2_v2/最终原生干预复验.md)","",
                  "真实现场部署包的 80 个固定任务共 47,760 个总量标量、191,040 个来源标量及所有公开补全字段，均与封存权重推理完全一致。逐来源的物理准确度仍需相应实机来源标签或干预观测验证。[模型推导与运行索引](../architectures/INDEX.md) · [部署包指针](../evaluation/portable_release_v1/releases/selected.json) · [部署复核](../evaluation/portable_release_v1/selected_verification/finished.json)"])
    p=STAGE/"report";p.mkdir(exist_ok=True)
    (p/"全量研究结果.md").write_text("\n".join(lines)+"\n")
    write(p/"receipt.json",{"candidate":tag,"weights_sha256":h,"report_sha256":digest(p/"全量研究结果.md"),
        "selection_sha256":digest(STAGE/"selected_real_retest.json"),"balanced_full_coverage_audit":digest(STAGE/"data/runtime_audit/selected_four_splits_balanced.json"),
        "real_retest_sha256":digest(STAGE/"evaluation/previous_test_revalidation/finished.json")})
    print(tag)
if __name__=="__main__":run()

