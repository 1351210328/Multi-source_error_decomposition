# G/E/R v5.3.2 正式生产结束报告

正式全量验收状态：**INCOMPLETE**。主批状态：已结束；进程退出码 `1`。
主批结束不等于正式全量成功。当前数据按实际已生成数量保留，缺失或异常安装仍待审查，不能宣称已完成9,360万条观测。

未通过原因：
- 主运行未以成功状态退出
- 主运行记录 2 个失败安装
- 主运行成功安装数未达到冻结清单总数
- 完整审计尚未全部通过
- 缺失数量为 2
- valid_installations 未达到冻结总数 13000
- actual_conditions 未达到冻结总数 31200000
- actual_observations 未达到冻结总数 93600000

## 实际规模与保存位置

| 项目 | 实际有效数量 | 冻结计划数量 |
|---|---:|---:|
| 安装 | 12,998 | 13,000 |
| 工况 | 31,195,200 | 31,200,000 |
| 原始观测 | 93,585,600 | 93,600,000 |

有效数据覆盖 65 个机器人型号；清单结构簇目标为 57。缺失安装 2，分片审计异常 0，额外安装目录 0。
服务器完整数据：`/home/ubuntu/robot_research/Multi-source_error_decomposition/datasets/generated/ger_v5_3_2_formal_20261202_ce928a52`。NPZ文件共 17,229,455,365 字节（不含收据和报告）。
目录内每个 `<完整FK签名>.<安装槽>` 保存 observations.npz、truth.npz、episodes.npz 和 receipt.json；顶层保存生产身份、参数映射和主运行摘要。完整数据仅保存在服务器，本地及GitHub仅归档代码、配置、清单、统计与报告。

| 数据划分 | 有效安装 | 计划安装 | 有效工况 | 有效观测 |
|---|---:|---:|---:|---:|
| Test-ID | 1,060 | 1,060 | 2,544,000 | 7,632,000 |
| Test-OOD | 2,399 | 2,400 | 5,757,600 | 17,272,800 |
| Train | 7,419 | 7,420 | 17,805,600 | 53,416,800 |
| Validation-Calibration | 1,060 | 1,060 | 2,544,000 | 7,632,000 |
| Validation-Selection | 1,060 | 1,060 | 2,544,000 | 7,632,000 |

## 实际来源统计

以下统计仅包含通过本次分片审计的实际安装；不把缺失安装当作零误差。

| 统计口径 | G | E | R |
|---|---:|---:|---:|
| 每型号先汇总能量，再等权平均比例 | 21.9909% | 58.6851% | 19.3240% |
| 全部有效观测能量汇总比例 | 20.6517% | 64.0882% | 15.2601% |
| 安装比例平均值 | 21.8777% | 58.1484% | 19.9739% |

最大型号 R 占比：26.1892%（Syncro 10）；95%安装bootstrap区间：[25.4850%, 26.9147%]。
最小型号 G 占比：15.0263%（NEX35）。
型号 R 位置 RMS 范围：0.350938～1.58241 mm；最大/最小倍数：4.50909。
置信区间反映安装间有限样本不确定性，不替代27.5%的型号点估计上限。逐型号数值见同批 production_model_statistics.csv。

## 数据审计范围

审计模式 `full_checksums_and_npz_readback`，完整性状态 `FAIL`；完整审计总状态 `FAIL`。
12,998 个有效安装通过三NPZ文件SHA-256、保存数组读回、G+E+R切空间标签闭合及同场支持/查询索引检查。累计核对 1,013,844 个折/重复/预算组合。
支持查询检查复核构型、近邻、逆解分组隔离及13档嵌套预算；审计没有重新运行静力求解或随机场采样。
已验证收据记录的最大关节偏转 0.00273193 rad；最大静力残差 9.99427e-11 rad；最小缩放切线刚度 0.995517；最大标签闭合误差 3.55271e-15。
这些物理数值来自正式生成收据，并非本次报告新增物理实验。真实UR5量级沿用既有独立验收证据，本次没有重新定标。

## 失败安装、诊断与负责人决定

- `M-710iC/45M`，安装槽 `30`：ValueError: Incomplete frozen sampling quotas: {'global': 200, 'local': 98, 'boundary': 25, 'high_torque': 25, 'inverse': 50}。
- `R-1000iA/80F`，安装槽 `13`：ValueError: Incomplete frozen sampling quotas: {'global': 200, 'local': 99, 'boundary': 25, 'high_torque': 25, 'inverse': 50}。

负责人决定：**保持原代码，保留失败槽待审查**。修复是否应用：`False`；失败槽重试是否获批：`False`。
独立诊断对象 `M-710iC/45M` / 槽 `30`，诊断状态 `SAMPLING_FAILED`；生产构型种子 `15675242854220654019`。
诊断实测配额：`{"boundary": 25, "global": 200, "high_torque": 25, "inverse": 50, "local": 98}`。
局部锚点 192：尝试 32 次，接受 2 个，保护边界拒绝 30 次，物理有效性拒绝 0 次，等价拒绝 0 次；计数闭合 `True`。
诊断证据表明上述锚点在原定尝试次数内未凑满4个局部构型；保持原保护边界、随机数和接受条件，未以补点、换种子或放宽标准掩盖不足。
诊断是否写入数据分片：`False`；诊断采样不计入正式观测数量。
本报告范围为所附单次主运行回执：主运行1次，该回执范围内重试0次；独立诊断另列，不据此推断其他目录中的运行情况。
未提交临时目录数量：0；保留已有成果和异常记录，不自动删除、不覆盖、不启动修复或补生成。

## 参数、版本与时间

正式运行代码：`494b812b004a4e17d77857bf544b916c7cc5687a`；源码目录：`/home/ubuntu/robot_research/Multi-source_error_decomposition/code/releases/494b812b004a4e17d77857bf544b916c7cc5687a`。
α = 0.00061875；β = 0.000225 rad；dref = 0.002065 rad。
使用冻结的 65 型号R协方差；生产前配置记录 A₀ = 2.4719578464234 mm²、设计上限 22.5000%；长相关长度 `[0.3, 0.36, 0.42, 0.48, 0.54, 0.6]`。
授权配置声明生成参数修改：`False`；负责人失败处理决定声明参数修改：`False`。正式运行继续使用原发布代码和原批准配置，未实施失败槽修复。
原冻结协议SHA-256：`2bd29d7819d5980347333048cbaaa47141ead2d21bd867a5ef61c0443533b787`。
实际批准协议SHA-256：`ce928a52d19f29ce176fbf6c14510b7c416447b3f4838d427c64c83e1ea9f339`。
资产清单SHA-256：`34d27db6336a5aaa612f6f8b46da77450816279c8a7e13ea1509b5d2e6cf08ff`。
生成器SHA-256：`aee9f85c11b2a27e3cd76e829c6f0ebc584b1c524f74a32304ce354f2d7e5828`；审计脚本SHA-256：`b07856ae8887beb98efa2a8e759e08df7b12343882dcc2190ddfd46b6ce3f6e3`。
主运行开始 `2026-12-02T09:26:29.751288+00:00`，结束 `2026-12-02T10:26:59.392863+00:00`；墙钟时间 3629.64 秒，生成器实测耗时 3620.06 秒，并行进程 32；审计耗时 309.098 秒。

## 证据文件

以下哈希对应本报告实际读取文件；原始运行日志与完整数据继续保留在服务器。

| 输入 | 文件 | SHA-256 |
|---|---|---|
| audit-summary | `/home/ubuntu/robot_research/Multi-source_error_decomposition/reports/ger_v5_3_2_formal_20261202_ce928a52/final_audit_parallel/production_audit_summary.json` | `13b64dff17e7d7643b198188987b40fae7456b36b8885fb1102d4a99e6608dad` |
| run-summary | `/home/ubuntu/robot_research/Multi-source_error_decomposition/reports/ger_v5_3_2_formal_20261202_ce928a52/primary_run_summary.json` | `08d09478a2a5aef486078fe569f15d2e67a23164606ce25ca5127f91244bc79d` |
| run-finish | `/home/ubuntu/robot_research/Multi-source_error_decomposition/reports/ger_v5_3_2_formal_20261202_ce928a52/primary_run_finish.json` | `895b173c6e860d32b74dcfcd054d47a16111397c5a0a28d3eef043f94371007a` |
| protocol | `/home/ubuntu/robot_research/Multi-source_error_decomposition/code/releases/494b812b004a4e17d77857bf544b916c7cc5687a/configs/generation_parameter_protocol.production_20261202.json` | `ce928a52d19f29ce176fbf6c14510b7c416447b3f4838d427c64c83e1ea9f339` |
| owner-decision | `/home/ubuntu/robot_research/Multi-source_error_decomposition/code/releases/77f2bbd8b4ef62100d8aa76c681049adae909f83/manifests/20261202_production/sampling_failure_owner_decision.json` | `20c1ccf2a389168bd08256ee960b4838278e2cf863b2a93d02e4202a3247e44b` |
| diagnostic | `/home/ubuntu/robot_research/Multi-source_error_decomposition/reports/ger_v5_3_2_formal_20261202_ce928a52/sampling_failure_diagnostic_summary.json` | `95dbc2f8e68d627ee21706dbd569004326cba447d352c564512b41440c6ab08c` |
