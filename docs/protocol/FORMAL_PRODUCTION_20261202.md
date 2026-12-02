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
