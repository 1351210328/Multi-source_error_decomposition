# v5.3.2 正式生产（2026-12-02）

负责人已在本会话明确授权开始完整正式生产。此次沿用已验收的 v5.3.2 机制、资产、固定参数、采样与任务协议，不进行新的参数搜索或重复物理验收。

## 冻结输入与授权

- 基准代码：`b1a8c5c254b0ec9bcf86fad6982e0ed9e5d99630`，相对三端同步验收版本仅增加文献说明。
- 原冻结配置：[generation_parameter_protocol.json](../../configs/generation_parameter_protocol.json)，SHA-256 `2bd29d7819d5980347333048cbaaa47141ead2d21bd867a5ef61c0443533b787`。
- 本次批准副本：[generation_parameter_protocol.production_20261202.json](../../configs/generation_parameter_protocol.production_20261202.json)，SHA-256 `ce928a52d19f29ce176fbf6c14510b7c416447b3f4838d427c64c83e1ea9f339`。只改变正式生成授权布尔值并追加授权记录；其余内容与原配置逐字段相等。历史审批快照不覆盖。
- 65 种资产清单：[split_manifest_v531.json](../../configs/split_manifest_v531.json)，SHA-256 `34d27db6336a5aaa612f6f8b46da77450816279c8a7e13ea1509b5d2e6cf08ff`。
- 实际 R 协方差使用已完成生产前调整的固定型号映射（设计上限22.5%、A₀=2.4719578464234337 mm²）。不根据历史摘要中的24%/旧A₀重新计算。
- α=0.00061875，β=0.000225 rad，dref=0.002065 rad；65/57/53/12、400构型配额、6负载、3场重复、13支持预算保持不变。

## 执行及数据边界

本地源码先提交 GitHub，再按发布 SHA 部署不可变服务器 release。使用服务器 `/home/ubuntu/anaconda3/bin/python`，每进程 BLAS/OMP/MKL 线程数为1。服务器当前144逻辑CPU，已有其他研究任务，本次初始并行32进程。

正式入口 `scripts/launch_production.py` 包装既有 `docs/geu_v5_3_2/production_generator.py --production --resume`，不重复实现物理生成。每安装原子提交，已经完成的安装在请求指纹和分片哈希一致时可安全跳过。重启仍用同一发布 SHA、批准配置、manifest和输出目录，不覆盖已提交分片。安装失败会保存异常并留缺口，不修改参数、删除合法场或隐瞒失败。

计划生成13,000安装、5,200,000构型、31,200,000工况、93,600,000原始观测；Train/Validation-Selection/Validation-Calibration/Test-ID/Test-OOD安装数为7420/1060/1060/1060/2400。

完整NPZ、逐安装receipt及生成日志仅在服务器。独立新版本目录位于 `/home/ubuntu/robot_research/Multi-source_error_decomposition/datasets/generated/`，不写入V8/V9、诊断数据或其他正式目录。每个安装目录包含 `observations.npz`、`truth.npz`、`episodes.npz`、`receipt.json`；格式详见[冻结数据契约](../geu_v5_3_2/production_data_contract.md)。

完整生成结束后，独立审计脚本从已写分片核对清单、全部哈希、数据读回、各角色数量及来源统计，不重新进行物理仿真。`--quick`只代表进度，不能作为完成验收。最终报告应列出实际成功数、缺失/异常、三种统计口径、版本和数据路径；未达完整规模不得标记生产完成。

## 实际启动记录

北京时间2026-12-02 17:26:28启动；生产提交 `494b812b004a4e17d77857bf544b916c7cc5687a`。发布975文件逐字节核对通过，服务器启动器安全测试4 PASS（包括Linux重复启动锁）。

- 完整数据：`/home/ubuntu/robot_research/Multi-source_error_decomposition/datasets/generated/ger_v5_3_2_formal_20261202_ce928a52`。
- 生产日志：`/home/ubuntu/robot_research/Multi-source_error_decomposition/logs/ger_v5_3_2_formal_20261202_ce928a52`。
- 初始运行编号：`79422736a835457085e913bf64489c8a`。
- 运行已脱离SSH会话，未启动训练；V8/V9、原始数据、生产前诊断目录和仿真资产仍在原位置。
- GitHub归档：[Draft PR #9](https://github.com/1351210328/Multi-source_error_decomposition/pull/9)，不直接合并main。

首次启动命令（完整数据仅在服务器）：

```bash
BASE=/home/ubuntu/robot_research/Multi-source_error_decomposition
RELEASE=$BASE/code/releases/494b812b004a4e17d77857bf544b916c7cc5687a
/home/ubuntu/anaconda3/bin/python -B "$RELEASE/scripts/launch_production.py" \
  --release "$RELEASE" \
  --output "$BASE/datasets/generated/ger_v5_3_2_formal_20261202_ce928a52" \
  --records "$BASE/logs/ger_v5_3_2_formal_20261202_ce928a52" --workers 32
```

恢复时使用同一命令并追加 `--resume`，先检查没有其他活跃生产进程。锁会拒绝同目录重复启动；已完成分片由原生成器验证后跳过。不得改用后续文档提交SHA恢复本次运行。

启动不等于完成。完整性清单、实际数量与最终状态由本次生产完成报告补充。GitHub只归档轻量清单、配置和统计，不上传任何完整数据分片。

## 主批结束及完整审计结果

主批于2026-12-02 18:26:59（北京时间）结束，运行约60.49分钟；32进程，实际提交 **12,998安装、31,195,200工况、93,585,600观测**。计划规模13,000安装、93,600,000观测没有修改。

正式全量完整性：**FAIL / INCOMPLETE**。M-710iC/45M槽30的局部构型为98/100；R-1000iA/80F槽13为99/100。负责人决定“保持原代码，保留失败槽待审查”，未应用修复、未重试或补生成，不得直接用上述恢复命令补填这两个槽。两个代表仍在冻结清单，角色和其他安装保持不变。

全部已提交安装的只读审计通过：38,994个NPZ哈希和读回、1,013,844个折/重复/支持预算组合；覆盖65个型号，额外目录0、数据审计异常0、版本身份异常0。审计版本为 `77f2bbd8b4ef62100d8aa76c681049adae909f83`，16进程耗时309.10秒。先前串行审计完成首500个有效记录后为提高速度中断，其日志及退出码-15保留；没有重新生成数据。

实际型号等权 G/E/R = **21.9909% / 58.6851% / 19.3240%**。最大R为Syncro 10的26.1892%；全部观测能量汇总R为15.2601%，安装比例平均R为19.9739%，三种口径分开报告。来源指标全部通过，但不能替代完整性要求。

数据总占用（含收据）17,480,858,340字节，共51,995文件；完整数据仅在上述服务器独立目录。本地/GitHub保存配置、清单、统计和报告，V8/V9及历史资产目录未写入。

- [最终中文生产结束报告](../../reports/ger_v5_3_2_formal_20261202_ce928a52/FINAL_PRODUCTION_REPORT.md)
- [完整审计摘要](../../reports/ger_v5_3_2_formal_20261202_ce928a52/final_audit_parallel/production_audit_summary.json)
- [65型号来源统计](../../reports/ger_v5_3_2_formal_20261202_ce928a52/final_audit_parallel/production_model_statistics.csv)
- [数据划分统计](../../reports/ger_v5_3_2_formal_20261202_ce928a52/final_audit_parallel/production_split_statistics.csv)
- [实际参数映射](../../reports/ger_v5_3_2_formal_20261202_ce928a52/production_parameter_mapping.csv)
- [回归验证记录](PRODUCTION_REGRESSION_REPORT_20261202.md)
- [存储与安全记录](../../reports/ger_v5_3_2_formal_20261202_ce928a52/data_storage_safety_summary.json)

分段安装清单 `final_audit_parallel/installation_manifest-001.jsonl` 至 `-013.jsonl` 覆盖全部13,000个预期键，每项包含实际状态；两项MISSING明确保留。

本次实际完整审计命令如下（仅只读检查，报告目录必须新建）：

```bash
AUDIT_RELEASE=$BASE/code/releases/77f2bbd8b4ef62100d8aa76c681049adae909f83
/home/ubuntu/anaconda3/bin/python -B "$AUDIT_RELEASE/scripts/audit_production_dataset.py" \
  --source-root "$RELEASE" \
  --protocol "$RELEASE/configs/generation_parameter_protocol.production_20261202.json" \
  --manifest "$RELEASE/configs/split_manifest_v531.json" \
  --dataset "$BASE/datasets/generated/ger_v5_3_2_formal_20261202_ce928a52" \
  --output "$BASE/reports/ger_v5_3_2_formal_20261202_ce928a52/final_audit_parallel" \
  --code-commit 494b812b004a4e17d77857bf544b916c7cc5687a --workers 16
```

原始主运行、诊断、串行审计中断及并行审计的回执分别保留。上述命令是执行记录，不自动触发再次审计或补生成。
