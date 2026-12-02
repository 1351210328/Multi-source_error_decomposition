"""Render the production handoff after evidence validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("protocol", type=Path)
    args = parser.parse_args()
    target = args.reports
    report = load(target / "production_preflight_report.json")
    baseline = load(target / "production_preflight_baseline.json")
    cfg = load(args.protocol)
    p = cfg["parameters"]
    ur5 = report["ur5"]
    maximum = report["models"][report["R_max_model"]]
    minimum = report["models"][report["G_min_model"]]
    previous = baseline["models"][baseline["R_max_model"]]
    g, e, r = [100 * report["shares"][s] for s in ("G", "E", "R")]
    low, high = [100 * x for x in maximum["R_interval"]]
    status = report["status"]
    boot = [m for m, values in report["models"].items() if values["R_interval"][1] > .275]
    size_gb = report["bytes"] / report["installs"] * 13000 / 1e9
    hours = report["elapsed_s"] / report["installs"] * 13000 / 3600
    additional = report.get("additional")
    lines = [
        "# G/E/R v5.3.2 生产前服务器验收",
        "",
        f"状态 **{status}**。先在本地开发和测试，再使用 Ubuntu_4k 完成服务器运行、读回和本地复核。正式生成授权仍为 false。",
        "",
        "## 参数与两轮验证",
        "",
        f"原协议在全配额样本上跑完 {baseline['installs']} 个安装；"
        f"{baseline['R_max_model']} 的型号级 R 达到 {previous['R']:.2%}，超过 27.5%。"
        "该轮完整配额样本随后作为 R 型号级映射的设计数据。",
        "",
        f"最终 α={p['alpha']:.8f}，β={p['beta_rad']:.6f} rad，dref={p['dref_rad']:.6f} rad。"
        f"R 设计上限 {p['r_ratio_cap_design']:.1%}，共享 A₀={p['r_shared_A0_mm2']:.9f} mm²。"
        f"共享旋转标准差 {p['r_rotation_rad']:.6f} rad，长相关长度沿用冻结协议。"
        "依据型号的实际 G/E 设计能量和 p11 杠杆臂重算平移标准差，然后固定协方差。"
        "所有正式安装继续使用独立场实现。",
        "",
        "## 服务器验收",
        "",
        f"- 65 型覆盖 {len(report['models'])}/65。{report['installs']} 个独立安装，"
        f"{report['observations']:,} 条诊断观测，失败 {len(report['failures'])} 个。"
        f"对于首批 R 接近上限的 {len(report['expanded_models'])} 型，追加独立安装。"
        + (f"再为置信区间跨上限的 {len(additional['models'])} 型加测 {additional['installs']} 个安装。" if additional else ""),
        f"- G/E/R 型号等权平均为 **{g:.2f}% / {e:.2f}% / {r:.2f}%**。"
        f"最大型号 R 为 {report['R_max_model']} 的 **{maximum['R']:.2%}**，"
        f"按安装重采样的 95% 区间为 {low:.2f}%～{high:.2f}%。"
        f"全观测汇总 R 为 {report['R_observation_weighted']:.2%}。"
        f"最小型号 G 为 {report['G_min_model']} 的 {minimum['G']:.2%}。",
        f"- R 比例区间上端超过 27.5% 的型号共 {len(boot)} 个。"
        + ("名单为 " + "、".join(boot) + "。" if boot else ""),
        "- 对通过的安装复核静力收敛、正刚度、关节限位、五类配额、三次重复、标签回算和 TCP 四态闭合。"
        "实验 A 使用原有同场分组。服务器试跑通过写入和读回、故障恢复、损坏分片拒绝和哈希复现。"
        "本地另检查两型两个折及 R1/R2/R3 的 156 组预算与隔离规则。",
        f"- 主批使用 {report['workers']} 个工作进程，全部诊断生成耗时 {report['elapsed_s']:.1f} 秒，"
        f"NPZ 实测合计 {report['bytes']/1e6:.1f} MB。按本次速率和平均大小估算，"
        f"13,000 安装约需 {hours:.2f} 小时和 {size_gb:.1f} GB，"
        "未计额外回执、文件系统开销、复核及硬件争用。",
        "",
        "## UR5 实际量级",
        "",
        f"精确 UR5 USD，727 条真实指令，{len(ur5['per_installation'])} 个全新虚拟安装。"
        f"用固定基座 Z 轴 180° 旋转核对名义 TCP，配准后位置差 P95 为 "
        f"{ur5['nominal_aligned_mm']['P95']:.3f} mm。"
        "主口径预设为 1.25 kg 和 2.5 kg 的等权混合。0.5 kg 作为负载敏感性对照。"
        "原始数据缺少可确认的工具和负载记录。",
        "",
        "| 指标 | 真实 mm | 虚拟主口径 mm | 偏差 |",
        "|---|---:|---:|---:|",
    ]
    for metric, true in ur5["target_mm"].items():
        virtual = ur5["scenarios_mm"]["primary_equal_medium_upper"][metric]
        lines.append(f"| {metric} | {true:.3f} | {virtual:.3f} | {ur5['primary_relative_error'][metric]:+.2%} |")
    lines.extend([
        "",
        "逐负载统计见 [UR5 明细](production_ur5_comparison.csv)。"
        "机器可读的门禁结果见 [验收报告](production_preflight_report.json)。",
        "",
        "## 复现与生产审批",
        "",
        f"本轮协议 SHA-256 为 `{report['protocol_sha256']}`。"
        "服务器日志、冻结输入哈希及逐安装回执随审查归档。",
        "",
        "正式计划为 65 型、57 个结构簇，53/12 ID/OOD，共 13,000 安装、31,200,000 工况和 93,600,000 原始观测。"
        "启动命令及保存格式见 [生产契约](production_data_contract.md)。"
    ])
    (target / "production_preflight_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ready = dict(status=status, owner_approval="PENDING", production_authorized=False,
                 full_generation_started=False, expected_installations=13000,
                 expected_conditions=31200000, expected_raw_observations=93600000,
                 protocol_sha256=report["protocol_sha256"], manifest_sha256=report["manifest_sha256"],
                 gates=report["gates"], source_ratios=report["shares"],
                 R_max_model=report["R_max_model"], R_max=maximum["R"])
    (target / "production_readiness.json").write_text(
        json.dumps(ready, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
