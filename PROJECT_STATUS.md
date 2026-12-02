# 项目状态（2026-12-02）

研究目标：建立具有真实误差量级依据的 G/E/R 合成数据集，支持同场多源误差分解学习。当前数据生成规范为 **v5.3.2**。负责人于2026-12-02授权正式生产；主批已结束，完整审计确认12,998个有效安装、93,585,600条观测，2个局部配额不足安装保留待审查。负责人已明确要求保持原代码，未实施修复或补生成。本批完整性未通过，详情见[正式生产记录](docs/protocol/FORMAL_PRODUCTION_20261202.md)。原生产前审批状态保留于历史报告。

## 冻结范围

- 65 种代表、57 个独立结构簇、53/12 ID/OOD；17 个别名仅审计，已排除的14种代表不回归。
- α = 0.00061875；β = 0.000225 rad；dref = 0.002065 rad。
- 使用最新生产前验收版本的65种固定 R 协方差；设计上限 22.5%，A₀ = 2.4719578464234337 mm²，共享旋转标准差 0.0001 rad。该版本已在本次整理之前形成，本轮未调整参数。
- Matérn 3/2，长相关长度 `(0.30,0.36,0.42,0.48,0.54,0.60)`；三张完整重复场，六负载共享；同场实验A、13档支持预算及安装间随机机制不变。
- 每型号200安装，每安装400构型、6负载、3重复：13,000安装、31,200,000工况、93,600,000条计划观测。

统一[参数配置](configs/generation_parameter_protocol.json) SHA-256：`2bd29d7819d5980347333048cbaaa47141ead2d21bd867a5ef61c0443533b787`。

[资产清单](configs/split_manifest_v531.json) SHA-256：`34d27db6336a5aaa612f6f8b46da77450816279c8a7e13ea1509b5d2e6cf08ff`。

配置保留较早定标摘要字段及后续 `production_preflight_R_adjustment`，运行以固定型号协方差为准；历史23.60/57.39/19.01与最终独立验收22.17/58.68/19.15属于不同轮次，不能混用。本轮为保持冻结字节，没有改写历史字段。

## 已有开发与验收状态

统一生成器已有400构型配额、静力计算、完整随机场、NPZ写入读回、故障恢复及支持查询索引。前轮服务器独立验收覆盖65型、608安装、4,377,600条诊断观测；G/E/R等权平均22.17%/58.68%/19.15%，最大型号R为UR5的26.00%。其95%安装bootstrap区间上端27.62%，仍须保留统计不确定性说明。20个独立UR5安装的主负载假设下四项真实量级误差均在20%内。详见[原始验收报告](docs/geu_v5_3_2/production_preflight_report.md)。这些不是本轮重新运行的结果。

服务器保留V8/V9历史数据、真实数据、仿真资产和两轮G/E/R诊断结果。前序三端整理阶段只扫描、校验、归档和部署；随后负责人明确授权本次正式生产，新数据保存于独立目录，没有启动神经网络训练。

## Git 与前序三端同步记录

- 基准分支：`review/geu-v5.3.2-final-optimization`，Commit `f2c830ca6b564647d61bcfa539b00f1f8ccd0a29`。
- main保持 `11fface27240be132f2e3775e0cab1f80e58bf16`，不直接合并或重写历史。
- 本轮独立分支：`review/three-way-sync-20261202`，独立Draft PR #8。首个已部署并核验SHA为 `c15da0647523bda3eb8ffd2ebf8d59220392cd0f`（935文件、三端0差异）。最新归档SHA通过 `git rev-parse HEAD` 及PR提交查看；最终部署SHA以 `verification_final.json` 实际回执为准。
- 本地完整源码已补齐，文件整理采用显式白名单、不可覆盖release和冲突失败规则；迁移前后文件清单、报告与验证记录见[三端同步报告](THREE_WAY_SYNC_REPORT.md)。

下一步：审查 M-710iC/45M 槽30、R-1000iA/80F 槽13的局部构型配额不足；按负责人决定保持原代码并保留失败槽，不直接运行 --resume 补填缺口。日常开发遵守[新版流程](DEVELOPMENT_WORKFLOW.md)，先提交GitHub，再按提交SHA部署服务器，只回传轻量报告。

## 本次正式生产归档

生产代码提交：`494b812b004a4e17d77857bf544b916c7cc5687a`。当前独立归档分支 `production/ger-v5.3.2-20261202`，Draft PR #9，不合并main。

完整审计确认覆盖65型；12,998有效安装、31,195,200工况、93,585,600条观测。已写分片审计异常0，缺失2，正式全量状态INCOMPLETE。G/E/R型号等权21.99%/58.69%/19.32%，最大R为Syncro 10的26.19%，来源门禁通过。两个失败槽按负责人决定不重试，数学机制、参数和采样器保持原样。

服务器数据：`/home/ubuntu/robot_research/Multi-source_error_decomposition/datasets/generated/ger_v5_3_2_formal_20261202_ce928a52`。本地完整源码仍在项目根的`项目代码/`，只回传轻量清单和统计，完整NPZ留服务器。

见[正式生产结束报告](reports/ger_v5_3_2_formal_20261202_ce928a52/FINAL_PRODUCTION_REPORT.md)、[13,000键清单入口](reports/ger_v5_3_2_formal_20261202_ce928a52/final_audit_parallel/production_audit_summary.json)及[回归记录](docs/protocol/PRODUCTION_REGRESSION_REPORT_20261202.md)。批准配置为[本次授权副本](configs/generation_parameter_protocol.production_20261202.json)，仅授权元数据区别于原冻结配置。
