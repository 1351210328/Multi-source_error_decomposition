# 共享随机场 ρ=0.3 正式生产报告

主批于北京时间 2026-12-02 22:59:34 开始，2026-12-02 23:48:05 结束，生产退出码为 1。整库完整性状态为 **INCOMPLETE**，已保存安装的读回审计异常 0 项，身份异常 0 项。

| 指标 | 冻结计划 | 全量审计实际 |
|---|---:|---:|
| 安装 | 13,000 | 12,998 |
| 工况 | 31,200,000 | 31,195,200 |
| 原始观测 | 93,600,000 | 93,585,600 |
| 型号 | 65 | 65 |

先按型号汇总 TCP 分摊能量再等权平均，G/E/R 为 **21.9932% / 58.6907% / 19.3161%**。最高 R 为 **Syncro 10 的 26.0618%**。G/R 等权比例、单型号 R 上限和 65 型覆盖均通过。Syncro 10 的安装重采样 95% 区间为 25.3442%～26.7836%。

完整审计读取 38,994 个 NPZ 并执行 1,013,844 次支持集与查询集索引核对。共有 2 个计划安装缺失，额外目录 0 个。逐安装清单和逐型号、数据划分统计均随报告归档。

| 失败型号 | 安装槽 | 划分 | 原始异常 |
|---|---:|---|---|
| M-710iC/45M | 30 | Train | `ValueError: Incomplete frozen sampling quotas: {'global': 200, 'local': 98, 'boundary': 25, 'high_torque': 25, 'inverse': 50}` |
| R-1000iA/80F | 13 | Test-OOD | `ValueError: Incomplete frozen sampling quotas: {'global': 200, 'local': 99, 'boundary': 25, 'high_torque': 25, 'inverse': 50}` |

旧库清理结果为 **DELETED**。位置为 `/home/ubuntu/robot_research/Multi-source_error_decomposition/datasets/generated/ger_v5_3_2_formal_20261202_ce928a52`，记录的身份 SHA-256 为 `bb4caf08dbda2c869155d9db3777764cae05e22ec7d96d1c10de1dfbe553f2a3`。清理前核对了目录锁、进程参数、文件租约和 `lsof`。清理清单保存于独立报告路径。

运行 release 为 `460d9d82983706c2ffaa27599eab563a31e3d69a`，批准配置 SHA-256 为 `cb0c57197f3b0bffcb5c960186c46f07ba1ad88100d875d78ed7364458fbdb70`，清单 SHA-256 为 `34d27db6336a5aaa612f6f8b46da77450816279c8a7e13ea1509b5d2e6cf08ff`。

正式数据目录为 `/home/ubuntu/robot_research/Multi-source_error_decomposition/datasets/generated/ger_v5_3_2_formal_repeat_shared_cb0c5719`。首个正式分片为 Syncro 5 槽 14，其回执的 ρ 为 0.3，R 共享种子为 `325463341076113850992318367348234246032`，采样器 SHA-256 为 `72e77956f5907c6f79971183e46b614e8790a0b0e9d36ae079788a812409a323`。

- [批准配置与命令核对](launcher_check_summary.json)
- [隔离单分片验证](pilot_validation.json)
- [首个正式分片核对](first_shard_validation.json)
- [旧库清理](cleanup_result_summary.json)
- [主批运行及状态](batch_completion_summary.json)
- [整库审计摘要与分段清单索引](audit/production_audit_summary.json)
- [逐型号来源占比](audit/production_model_statistics.csv)
- [数据划分统计](audit/production_split_statistics.csv)
