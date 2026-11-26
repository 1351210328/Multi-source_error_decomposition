"""Verify final locks and archive a self-contained metrics report."""

from . import data


def main():
    t = data.T
    release = data.read(t / "release.json")
    assert release["checkpoint_sha256"] == data.sha(t / "best.pt")
    results = {
        role: data.read(t / "evaluation" / role / "results.json")
        for role in ("development", "calibration", "test", "heldout_model")
    }
    audit = data.read(data.R / "audit/complete_validation.json")
    train = data.split("train")
    expected = {
        r["scene_id"]: data.read(data.G / "receipts" / (r["scene_id"] + ".json"))[
            "rows"
        ]
        for r in train
    }
    for epoch in range(1, 5):
        ledger = [
            entry
            for p in sorted((t / "ledger").glob(f"e{epoch}_r*.json"))
            for entry in data.read(p)
        ]
        if len(ledger) != len(expected) or {v[0]: v[1] for v in ledger} != expected:
            raise ArithmeticError("Missing training observations")
    counts = {
        "train": sum(expected.values()),
        **{k: v["unique_queries"] for k, v in results.items()},
    }
    if sum(counts.values()) != audit["all_rows"]:
        raise ArithmeticError("Incomplete total corpus coverage")
    real = data.read(t / "real/results.json")
    assert (
        real["checkpoint"] == release["checkpoint_sha256"] and len(real["cells"]) == 240
    )
    contents = [
        "# 含等效一轴偏置的新模型",
        "",
        f"从新数据的 2590 个训练安装拟合，选定第 {release['epoch']} 个全量训练历元。权重 SHA-256 为 `{release['checkpoint_sha256']}`。安装源仅含世界平移，六个有效关节零偏含合并后一轴偏置。真实工作区内固定支持与查询姿态。",
        "",
        "| 分区 | 型号 | 安装 | 原始查询 | 基础分解命中 | 有界分解命中 | 平均场总位置均值 / RMS mm | 逐次观测总位置均值 / RMS mm | 平均场姿态均值 / RMS ° | 逐次姿态均值 / RMS ° |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role, v in results.items():
        a = v["all"]
        assert v["all_frozen_total_exact"] and v["max_closure"] < 1e-7
        contents.append(
            f"| {role} | {v['robot_models']} | {v['installations']} | {v['unique_queries']} | {a['position_hit_rate'][0]:.2%} | {a['position_hit_rate'][1]:.2%} | {a['total_vector_mean'][0]:.5f} / {a['total_vector_rms'][0]:.5f} | {a['observed_total_vector_mean'][0]:.5f} / {a['observed_total_vector_rms'][0]:.5f} | {a['total_vector_mean'][1]:.5f} / {a['total_vector_rms'][1]:.5f} | {a['observed_total_vector_mean'][1]:.5f} / {a['observed_total_vector_rms'][1]:.5f} |"
        )
    names = ("安装平移", "有效关节零偏", "负载响应", "未知场")
    contents += [
        "",
        "## 有界校正前后的分量性能",
        "",
        "| 分区 | 来源 | 基础命中 | 校正后命中 | 基础三维 RMS mm | 校正后三维 RMS mm | 零预测三维 RMS mm |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for role in ("test", "heldout_model"):
        v = results[role]["all"]
        for j, name in enumerate(names):
            rate = v["position_source_rates"]
            rms = v["position_source_rms"]
            contents.append(
                f"| {role} | {name} | {rate[0][j]:.2%} | {rate[1][j]:.2%} | {rms[0][j]:.5f} | {rms[1][j]:.5f} | {v['zero_position_source_rms'][j]:.5f} |"
            )
    contents += [
        "",
        "## 输入缺失对来源判断的影响",
        "",
        "| 分区 | 输入情况 | 六档合计命中率 | 实测模拟位置 RMS mm |",
        "|---|---|---:|---:|",
    ]
    for role in ("test", "heldout_model"):
        for key, v in results[role]["by_profile"].items():
            contents.append(
                f"| {role} | {key} | {v['position_hit_rate'][1]:.2%} | {v['observed_total_vector_rms'][0]:.5f} |"
            )
    contents += [
        "",
        "## 整型号留出的六台商业六轴机器人",
        "",
        "| 型号 | 六档合计命中 | 逐次测量总位置 RMS mm | 总姿态 RMS ° |",
        "|---|---:|---:|---:|",
    ]
    for name, v in results["heldout_model"]["by_model"].items():
        contents.append(
            f"| {name} | {v['position_hit_rate'][1]:.2%} | {v['observed_total_vector_rms'][0]:.5f} | {v['observed_total_vector_rms'][1]:.5f} |"
        )
    for role in ("test", "heldout_model"):
        v = results[role]
        contents += [
            "",
            f"## {role} 六档及来源",
            "",
            "| 支持条数 | 四源总体命中 | 安装平移 | 有效关节零偏 | 负载 | 未知场 |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for k, q in v["by_budget"].items():
            values = [q["position_hit_rate"][1], *q["position_source_rates"][1]]
            contents.append(
                "| " + k + " | " + " | ".join(f"{z:.2%}" for z in values) + " |"
            )
    contents += [
        "",
        "## 实测数据（同工作区、64 条支持）",
        "",
        "| 机器人或 KR300 工作区 | 三轴 MAE mm | 原 V7 同数据 MAE mm | 三维 RMS mm | 换载 RMS mm |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in real["summary"]:
        if r["budget"] == 64 and r["mode"] in ("local", "local_known"):
            vals = [r["mae"], r["old_v7_mae"], r["vector_rms"], r["load_rms"]]
            contents.append(
                "| "
                + r["machine"]
                + " | "
                + " | ".join(f"{x:.5f}" if x is not None else "—" for x in vals)
                + " |"
            )
    contents += [
        "",
        "| 四台项目实机（64条） | 历史绝对 MAE 门限 mm | 达到门限 | 对同预算 GTPN 单侧 95% 上界 | 达到 1.10 要求 |",
        "|---|---:|---|---:|---|",
    ]
    for name, g in real["gates64"].items():
        contents.append(
            f"| {name} | {g['absolute_marker_mm']:.6f} | {g['absolute_marker_pass']} | {g['paired_gtpn']['ratio_upper95']:.4f} | {g['paired_gtpn_pass']} |"
        )
    contents += [
        "",
        "KR300 的名义姿态由六轴命令与公开运动学/工具定义计算，支持实测姿态缺失。四台项目实机的 UR5 使用记录中的命令姿态；三台 KUKA 使用相应名义 FK 姿态，R3330 工具平移仅从当前支持命令坐标估计。五台机器人均以数据自己的固定记录系为世界参考。四台项目实机的三维 RMS 汇总为各支持抽样均方再开方。",
        "",
        "位置命中容差为 0.158004 mm。机器人的实测姿态和各源真值未作为实机评分端点。仿真总量在本次从头训练的基础模型和有界修正之间逐条相等。所有训练去向、输入条件及分档统计详见 TRAINING.md、ledger、evaluation 和 real。",
        "",
    ]
    (t / "RESULTS.md").write_text("\n".join(contents))
    files = [
        t / "release.json",
        t / "RESULTS.md",
        t / "best.pt",
        t / "data_lock.json",
        t / "real/results.json",
        t / "train_prior.json",
        t / "real_input_audit.json",
        t / "software.json",
        t / "pretraining_protocol.json",
        t / "interface_smoke.json",
        t / "TRAINING.md",
        t / "数学模型与训练协议.md",
        *[t / "ledger" / f"e{i}_training.json" for i in range(1, 5)],
        *[t / "evaluation" / r / "results.json" for r in results],
    ]
    doc = {
        "checkpoint_sha256": release["checkpoint_sha256"],
        "files": {str(p.relative_to(data.R)): data.sha(p) for p in files},
        "row_coverage": counts,
        "completed_roles": list(results),
        "real_tasks": len(real["cells"]),
    }
    if (t / "COMPLETE.json").is_file() and data.read(t / "COMPLETE.json") != doc:
        raise ValueError("Completed release differs")
    data.save(t / "COMPLETE.json", doc)
    print("COMPLETE", doc, flush=True)


if __name__ == "__main__":
    main()
