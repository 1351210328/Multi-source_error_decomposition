"""Render the concise audit table from frozen development and independent calibration reports."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def pct(rate):
    return f"{100*rate:.3f}%"


def main():
    dev=read("development_parent_bounds.json")
    par=read("calibration_parent_bounds.json")
    off=read("calibration_refinement_off_bounds.json")
    cand=read("calibration_candidate_bounds.json")
    paired=read("calibration_comparison.json")
    t=cand["t_by_axis"]
    rows=["# 固定容差的独立校准", "",
          f"开发集的 433 个场景用于确定容差。锁定位置容差为 {t[0]:.9f} mm，姿态容差为 {t[3]:.9f}°。校准覆盖另外 427 个安装的 853,060 条三维记录。六档预算分别评价全部记录，合计 5,118,360 次查询。每个坐标轴上要同时答对安装、关节、负载和未知项；三个轴全部达标还要求同一条查询的 12 项全部成功。", "",
          "|支持记录数|位置 12 项上限|v4 位置实际|候选位置实际|姿态 12 项上限|v4 姿态实际|候选姿态实际|",
          "|---:|---:|---:|---:|---:|---:|---:|"]
    for b in list(cand["budgets"])+["合计"]:
        src=[r["all_budgets"] if b=="合计" else r["budgets"][b] for r in (par,cand)]
        p,c=src
        cells=[b]
        for i in (6,7):
            cells += [pct(c["upper_bound_rates"][i]),pct(p["actual_joint_rates"][i]),pct(c["actual_joint_rates"][i])]
        rows.append("|"+"|".join(cells)+"|")
    rows += ["", "|四项需同时达标的坐标轴或指标|校准理论上限|关闭来源精调|上阶段 v4|开发选定候选|", "|---|---:|---:|---:|---:|"]
    names=["位置 X","位置 Y","位置 Z","姿态 X","姿态 Y","姿态 Z","位置三轴 12 项","姿态三轴 12 项"]
    for i,name in enumerate(names):
        cells=[name,pct(par["all_budgets"]["upper_bound_rates"][i])]
        cells += [pct(a["all_budgets"]["actual_joint_rates"][i]) for a in (off,par,cand)]
        rows.append("|"+"|".join(cells)+"|")
    r=paired["all_budgets"]
    rows += ["","|候选相对 v4 的命中率变化|百分点|95% 配对安装重采样区间（百分点）|","|---|---:|---:|"]
    for i,name in enumerate(["位置同轴四项（三轴平均）","姿态同轴四项（三轴平均）","位置三轴 12 项","姿态三轴 12 项"]):
        if i<2:
            val=r["domain_mean_same_axis_4_source_change_pp"][i]
            lo,hi=r["domain_mean_same_axis_4_source_95pct_pp"][i]
        else:
            idx=6+i-2; val=r["difference_percentage_points"][idx];lo,hi=r["paired_scene_95pct_interval_percentage_points"][idx]
        rows.append(f"|{name}|{val:+.4f}|[{lo:+.4f}, {hi:+.4f}]|")
    rows.extend(["","区间按机器人型号分层、对同一安装的全部记录和预算成组重采样 4,000 次。真实达标率以模型输出逐项对照仿真来源真值；理论上限只判断固定总残差能否写成四个落在容差内的数。","",
                 f"开发集上位置 12 项的上限为 {pct(dev['all_budgets']['upper_bound_rates'][6])}，v4 实际达到 {pct(dev['all_budgets']['actual_joint_rates'][6])}。正文校准表使用独立安装。"])
    (HERE/"独立校准与理论上限.md").write_text("\n".join(rows)+"\n")


if __name__=="__main__":
    main()
