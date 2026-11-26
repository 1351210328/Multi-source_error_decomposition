"""Create the Chinese effect-size table from completed, fingerprint-checked E2 metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from check_parent_history import main as check_parent_history

HERE=Path(__file__).resolve().parent
MECH={"com_shift":"负载质心平移","nonlinear_compliance":"力矩相关柔顺","joint_intervention":"联合干预"}
SOURCE={"installation":"安装","joint":"关节偏差","payload":"负载响应","unknown":"未知场","total":"总误差"}

def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def number(x):
    return f"{x:.4g}" if x else "0"

def report(root):
    check_parent_history()
    finished=json.loads((root/"finished.json").read_text())
    if finished["partition"]!="test":
        raise ValueError("Require completed locked paired response")
    for name,h in finished["artifacts"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:
            raise ValueError("Changed E2 artifact: "+name)
    entries=rows(root/"source_across_conditions.csv")+rows(root/"total_across_conditions.csv")
    lines=["# 同一原生干预下的误差分量响应","",
           f"8 个锁定测试父安装，每个安装覆盖 3 种干预。与上一阶段 839 场景种子 41 的冻结权重逐案例配对，共 {finished['matched_cases']} 组比较。两种权重使用相同支持/查询、遮挡与名义输入。该补充实验对标准 8,599,705 行的分母增量为零。","",
           "每个数值先按该案例 16 个查询计算向量均方根，再按父安装等权平均。真实响应幅度也是始终预测零变化的误差。“新减旧”小于零表示该项新权重更好。",""]
    for unit,title in (("mm","位置响应（mm）"),("deg","姿态响应（°）")):
        lines+=["## "+title,"","| 干预 | 来源 | 真实响应幅度 | 新权重误差 | 839 权重误差 | 新减旧 |",
                "|---|---|---:|---:|---:|---:|"]
        for mech in MECH:
            for src in ("total","installation","joint","payload","unknown"):
                e=next(x for x in entries if x["unit"]==unit and x["source"]==src and x["mechanism"]==mech)
                vals=[number(float(e[k])) for k in ("true_effect","new_response_error","milestone_response_error","new_minus_milestone")]
                lines.append("| "+" | ".join([MECH[mech],SOURCE[src],*vals])+" |")
        lines+=[""]
    lines+=["测试父安装与正式训练、开发及校准均互斥，预训练权重所用父安装的独立检查见 warm_start_parent_guard.json。本次沿用第一阶段的测试父安装，属于同一基准的复验。","","总姿态比较两次姿态误差之间的相对旋转，逐来源姿态沿归因定义比较旋转向量变化。未知姿态的生成真值恒为零。按实际基座/工作站、64/16 条支持、完整/仅位置拆开的数值另见同目录的 source_by_condition.csv 和 total_by_condition.csv。8 个父安装是独立比较单位，多种种子和掩码重复使用同一物理安装。","",f"新权重 SHA-256 为 {finished['weights_sha256']}。","","历史逐案例结果 SHA-256 为 "+finished["historical_results_sha256"]+"。"]
    (HERE/"最终原生干预复验.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--watch",action="store_true")
    a=p.parse_args()
    root=HERE/"selected_locked"
    while a.watch and not (root/"finished.json").is_file():
        time.sleep(45)
    report(root)
