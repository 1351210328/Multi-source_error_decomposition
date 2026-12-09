"""Build a factual Chinese production closeout from existing immutable evidence.

No generation, retries, data edits or parameter changes. An ended primary batch
is never presented as successful full production when any required slot failed.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from sync_common import SyncError, file_hash, main_guard, reject_symlink_parents, write_exclusive


def completion_decision(audit, run, finish):
    reasons = []
    if not finish.get("ended_at_utc"):
        reasons.append("主运行尚无结束时间")
    if finish.get("status") != "PASS" or finish.get("returncode") != 0:
        reasons.append("主运行未以成功状态退出")
    if run.get("failed"):
        reasons.append(f"主运行记录 {len(run['failed'])} 个失败安装")
    if run.get("passed") != audit.get("expected_installations"):
        reasons.append("主运行成功安装数未达到冻结清单总数")
    if audit.get("mode") != "full_checksums_and_npz_readback":
        reasons.append("未提供完整分片校验与读回审计")
    if audit.get("status") != "PASS" or audit.get("completeness_status") != "PASS":
        reasons.append("完整审计尚未全部通过")
    for key, label in (("missing_count", "缺失"), ("failure_count", "审计异常"), ("extra_count", "额外目录")):
        if audit.get(key) != 0:
            reasons.append(f"{label}数量为 {audit.get(key, '未记录')}")
    for actual, expected, target in (("valid_installations", "expected_installations", 13000),
                                     ("actual_conditions", "expected_conditions", 31200000),
                                     ("actual_observations", "expected_observations", 93600000)):
        if audit.get(actual) != audit.get(expected) or audit.get(expected) != target:
            reasons.append(f"{actual} 未达到冻结总数 {target}")
    if audit.get("run_identity_errors"):
        reasons.append("存在运行身份或版本核验异常")
    gates = audit.get("source_gates", {})
    if not all(gates.get(key) is True for key in ("G_mean", "R_mean", "R_cap", "all_65_models")):
        reasons.append("来源比例或65型号覆盖门禁未全部通过")
    return ("INCOMPLETE" if reasons else "PASS"), reasons


def number(value, digits=6):
    if value is None:
        return "未记录"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{float(value):.{digits}g}"


def percent(value):
    return "未记录" if value is None else f"{float(value):.4%}"


def wall_seconds(finish):
    if not finish.get("started_at_utc") or not finish.get("ended_at_utc"):
        return None
    return (datetime.fromisoformat(finish["ended_at_utc"].replace("Z", "+00:00")) -
            datetime.fromisoformat(finish["started_at_utc"].replace("Z", "+00:00"))).total_seconds()


def render_report(audit, run, finish, protocol, owner, diagnostic, evidence):
    status, reasons = completion_decision(audit, run, finish)
    conflicts = []
    if audit.get("code_commit") != finish.get("git_commit"):
        conflicts.append("审计与主运行代码提交不一致")
    if audit.get("protocol_sha256") != evidence["protocol"]["sha256"]:
        conflicts.append("审计协议哈希与所附批准配置不一致")
    if diagnostic.get("protocol_sha256") != audit.get("protocol_sha256"):
        conflicts.append("诊断与正式运行协议哈希不一致")
    if conflicts:
        status = "INCOMPLETE"
        reasons.extend(conflicts)
    stats = audit.get("source_statistics", {})
    models = stats.get("models", {})
    parameters = protocol["parameters"]
    adjustment = protocol.get("calibration", {}).get("production_preflight_R_adjustment", {})
    authorization = protocol.get("production_authorization", {})
    unchanged_supported = (not conflicts and owner.get("proposed_change_applied") is False
                           and owner.get("generation_parameters_changed") is False
                           and authorization.get("mechanism_parameters_changed") is False)
    ended = bool(finish.get("ended_at_utc"))
    lines = ["# G/E/R v5.3.2 正式生产结束报告", "",
             f"正式全量验收状态：**{status}**。主批状态：{'已结束' if ended else '尚未确认结束'}；"
             f"进程退出码 `{finish.get('returncode', '未记录')}`。"]
    if status != "PASS":
        lines += ["主批结束不等于正式全量成功。当前数据按实际已生成数量保留，缺失或异常安装仍待审查，不能宣称已完成9,360万条观测。", "",
                  "未通过原因：", *["- " + text for text in reasons]]
    lines += ["", "## 实际规模与保存位置", "",
              "| 项目 | 实际有效数量 | 冻结计划数量 |", "|---|---:|---:|",
              f"| 安装 | {number(audit.get('valid_installations'))} | {number(audit.get('expected_installations'))} |",
              f"| 工况 | {number(audit.get('actual_conditions'))} | {number(audit.get('expected_conditions'))} |",
              f"| 原始观测 | {number(audit.get('actual_observations'))} | {number(audit.get('expected_observations'))} |", "",
              f"有效数据覆盖 {len(models)} 个机器人型号；清单结构簇目标为 {protocol.get('structures', '未记录')}。"
              f"缺失安装 {number(audit.get('missing_count'))}，分片审计异常 {number(audit.get('failure_count'))}，"
              f"额外安装目录 {number(audit.get('extra_count'))}。",
              f"服务器完整数据：`{audit.get('dataset', '未记录')}`。NPZ文件共 {number(audit.get('bytes'))} 字节（不含收据和报告）。",
              "目录内每个 `<完整FK签名>.<安装槽>` 保存 observations.npz、truth.npz、episodes.npz 和 receipt.json；"
              "顶层保存生产身份、参数映射和主运行摘要。完整数据仅保存在服务器，本地及GitHub仅归档代码、配置、清单、统计与报告。", "",
              "| 数据划分 | 有效安装 | 计划安装 | 有效工况 | 有效观测 |", "|---|---:|---:|---:|---:|"]
    for role, expected in sorted(audit.get("expected_roles", {}).items()):
        values = audit.get("roles", {}).get(role, {})
        lines.append(f"| {role} | {number(values.get('installations', 0))} | {number(expected)} | "
                     f"{number(values.get('conditions', 0))} | {number(values.get('observations', 0))} |")
    lines += ["", "## 实际来源统计", "", "以下统计仅包含通过本次分片审计的实际安装；不把缺失安装当作零误差。",
              "", "| 统计口径 | G | E | R |", "|---|---:|---:|---:|"]
    for key, label in (("equal_model_ratios", "每型号先汇总能量，再等权平均比例"),
                       ("observation_pooled_ratios", "全部有效观测能量汇总比例"),
                       ("mean_installation_ratios", "安装比例平均值")):
        values = stats.get(key) or {}
        lines.append(f"| {label} | {percent(values.get('G'))} | {percent(values.get('E'))} | {percent(values.get('R'))} |")
    r_model = stats.get("R_max_model")
    interval = models.get(r_model, {}).get("R_bootstrap_95pct")
    ci = "未记录" if not interval else f"[{percent(interval[0])}, {percent(interval[1])}]"
    minimum_g = min(models, key=lambda key: models[key]["ratios"]["G"]) if models else None
    lines += ["", f"最大型号 R 占比：{percent(stats.get('R_max'))}（{r_model or '未记录'}）；95%安装bootstrap区间：{ci}。",
              f"最小型号 G 占比：{percent(models[minimum_g]['ratios']['G']) if minimum_g else '未记录'}（{minimum_g or '未记录'}）。",
              f"型号 R 位置 RMS 范围：{number(stats.get('R_min_rms_mm'))}～{number(stats.get('R_max_rms_mm'))} mm；"
              f"最大/最小倍数：{number(stats.get('R_rms_max_min_ratio'))}。",
              "置信区间反映安装间有限样本不确定性，不替代27.5%的型号点估计上限。逐型号数值见同批 production_model_statistics.csv。", "",
              "## 数据审计范围", "",
              f"审计模式 `{audit.get('mode', '未记录')}`，完整性状态 `{audit.get('completeness_status', '未记录')}`；"
              f"完整审计总状态 `{audit.get('status', '未记录')}`。"]
    if audit.get("mode") == "full_checksums_and_npz_readback":
        lines += [f"{number(audit.get('valid_installations'))} 个有效安装通过三NPZ文件SHA-256、保存数组读回、"
                  "G+E+R切空间标签闭合及同场支持/查询索引检查。"
                  f"累计核对 {number(audit.get('episode_budget_checks'))} 个折/重复/预算组合。",
                  "支持查询检查复核构型、近邻、逆解分组隔离及13档嵌套预算；审计没有重新运行静力求解或随机场采样。"]
    else:
        lines += ["未提供完整NPZ读回审计；不能据本报告声称数据或标签已全部通过。"]
    physical = audit.get("physical_receipt_summary", {})
    lines += [f"已验证收据记录的最大关节偏转 {number(physical.get('max_deflection_rad'))} rad；"
              f"最大静力残差 {number(physical.get('max_residual_rad'))} rad；"
              f"最小缩放切线刚度 {number(physical.get('min_tangent_scaled'))}；"
              f"最大标签闭合误差 {number(physical.get('max_closure_mm_or_rad'))}。",
              "这些物理数值来自正式生成收据，并非本次报告新增物理实验。真实UR5量级沿用既有独立验收证据，本次没有重新定标。", "",
              "## 失败安装、诊断与负责人决定", ""]
    failures = run.get("failed", [])
    if failures:
        for failure in failures:
            lines.append(f"- `{failure.get('model', '未记录')}`，安装槽 `{failure.get('slot', '未记录')}`：{failure.get('error', '未记录')}。")
    else:
        lines.append("主运行摘要没有记录失败安装。该陈述不代替独立完整性审计。")
    lines += ["", f"负责人决定：**{owner.get('owner_instruction', owner.get('status', '未记录'))}**。"
              f"修复是否应用：`{owner.get('proposed_change_applied', '未记录')}`；"
              f"失败槽重试是否获批：`{owner.get('retry_authorized', '未记录')}`。",
              f"独立诊断对象 `{diagnostic.get('model', '未记录')}` / 槽 `{diagnostic.get('slot', '未记录')}`，"
              f"诊断状态 `{diagnostic.get('status', '未记录')}`；生产构型种子 `{diagnostic.get('production_q_seed', '未记录')}`。",
              f"诊断实测配额：`{json.dumps(diagnostic.get('sampling_metrics', {}).get('counts', {}), ensure_ascii=False, sort_keys=True)}`。"]
    deficient = [row for row in diagnostic.get("local_anchor_trace", []) if row.get("accepted", 4) < 4]
    for row in deficient:
        lines.append(f"局部锚点 {row.get('parent')}：尝试 {row.get('attempts')} 次，接受 {row.get('accepted')} 个，"
                     f"保护边界拒绝 {row.get('guard_rejections')} 次，物理有效性拒绝 {row.get('invalid_rejections')} 次，"
                     f"等价拒绝 {row.get('equivalent_rejections')} 次；计数闭合 `{row.get('accounting_closed')}`。")
    if deficient and diagnostic.get("local_accounting_closed") is True:
        lines.append("诊断证据表明上述锚点在原定尝试次数内未凑满4个局部构型；保持原保护边界、随机数和接受条件，未以补点、换种子或放宽标准掩盖不足。")
    lines += [f"诊断是否写入数据分片：`{diagnostic.get('dataset_shards_written', '未记录')}`；诊断采样不计入正式观测数量。",
              "本报告范围为所附单次主运行回执：主运行1次，该回执范围内重试0次；独立诊断另列，不据此推断其他目录中的运行情况。",
              f"未提交临时目录数量：{len(audit.get('uncommitted_temporary_directories', []))}；"
              "保留已有成果和异常记录，不自动删除、不覆盖、不启动修复或补生成。", "",
              "## 参数、版本与时间", "",
              f"正式运行代码：`{audit.get('code_commit', '未记录')}`；源码目录：`{audit.get('source_root', '未记录')}`。",
              f"α = {number(parameters.get('alpha'), 12)}；β = {number(parameters.get('beta_rad'), 12)} rad；"
              f"dref = {number(parameters.get('dref_rad'), 12)} rad。",
              f"使用冻结的 {len(parameters.get('r_covariance_by_model', {}))} 型号R协方差；"
              f"生产前配置记录 A₀ = {number(adjustment.get('A0_mm2'), 14)} mm²、设计上限 {percent(adjustment.get('design_cap'))}；"
              f"长相关长度 `{parameters.get('r_length', '未记录')}`。",
              f"授权配置声明生成参数修改：`{authorization.get('mechanism_parameters_changed', '未记录')}`；"
              f"负责人失败处理决定声明参数修改：`{owner.get('generation_parameters_changed', '未记录')}`。"
              + ("正式运行继续使用原发布代码和原批准配置，未实施失败槽修复。" if unchanged_supported else
                 "所附证据不足以在本报告中独立确认全部未修改声明；报告程序本身只读取证据。"),
              f"原冻结协议SHA-256：`{authorization.get('frozen_protocol_sha256', '未记录')}`。",
              f"实际批准协议SHA-256：`{audit.get('protocol_sha256', '未记录')}`。",
              f"资产清单SHA-256：`{audit.get('manifest_sha256', '未记录')}`。",
              f"生成器SHA-256：`{audit.get('generator_sha256', '未记录')}`；审计脚本SHA-256：`{audit.get('audit_script_sha256', '未记录')}`。",
              f"主运行开始 `{finish.get('started_at_utc', '未记录')}`，结束 `{finish.get('ended_at_utc', '未记录')}`；"
              f"墙钟时间 {number(wall_seconds(finish))} 秒，生成器实测耗时 {number(run.get('elapsed_s'))} 秒，"
              f"并行进程 {number(run.get('workers'))}；审计耗时 {number(audit.get('elapsed_s'))} 秒。", "",
              "## 证据文件", "", "以下哈希对应本报告实际读取文件；原始运行日志与完整数据继续保留在服务器。", "",
              "| 输入 | 文件 | SHA-256 |", "|---|---|---|"]
    for name, record in evidence.items():
        lines.append(f"| {name} | `{record['path']}` | `{record['sha256']}` |")
    return "\n".join(lines) + "\n", status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit-summary", "run-summary", "run-finish", "protocol", "owner-decision", "diagnostic", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    reject_symlink_parents(args.output)
    output = args.output.resolve()
    if output.exists() or output.suffix.lower() != ".md":
        parser.error("Output must be a new Markdown file")
    inputs, evidence = {}, {}
    for key in ("audit_summary", "run_summary", "run_finish", "protocol", "owner_decision", "diagnostic"):
        path = getattr(args, key).resolve()
        reject_symlink_parents(path)
        inputs[key] = json.loads(path.read_text(encoding="utf-8"))
        evidence[key.replace("_", "-")] = dict(path=str(path), sha256=file_hash(path))
    audit = inputs["audit_summary"]
    for key in ("dataset", "source_root"):
        if audit.get(key):
            protected = Path(audit[key]).resolve()
            if output == protected or protected in output.parents:
                raise SyncError("Report must remain outside dataset and source release")
    text, status = render_report(inputs["audit_summary"], inputs["run_summary"], inputs["run_finish"],
                                 inputs["protocol"], inputs["owner_decision"], inputs["diagnostic"], evidence)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_exclusive(output, text.encode("utf-8"))
    print(json.dumps(dict(report=str(output), formal_completion_status=status), ensure_ascii=False))


if __name__ == "__main__":
    main_guard(main)
