# 实机总误差评价与比较

早期虚拟训练器的分区审计已影响部分候选的证据等级；正式比较先读取 [训练划分审计说明](PARTITION_AUDIT.md)。

## 入口与证据

- 首篇稿件位于项目的 `sources/04_第一篇论文资料`；可搜索的原文、图1及超参公式摘取位于 `v001/paper_extracted.txt`、`v001/figure_66_image77.png`、`v001/rId186.wmf`、`v001/rId188.wmf`。文稿把 X/Y/Z 列标为平均预测残差，缺少原测试逐条预测及分组索引。下表沿用文稿原值，运算口径明确为各轴绝对残差均值及其算术平均，单位 mm。

| 第一篇 | X | Y | Z | 轴均值 | 1.10倍历史标记 |
|---|---:|---:|---:|---:|---:|
| UR5，表2、3 | .1911 | .1953 | .1735 | .186633 | .205297 |
| KR210 R2700-2，表7 | .3780 | .4878 | .3279 | .397900 | .437690 |
| KR210 R3100，表7 | .1483 | .1104 | .1101 | .122933 | .135227 |
| KR240 R3330，表7 | .1412 | .1999 | .1125 | .151200 | .166320 |

- 这些历史均值缺少可按现在的分组重采样的逐样本数据。10%是本次工作预登记容忍度，0%与5%另列敏感性。原文使用约80/10/10随机划分且称UR5有728条，工程数据实际727条；现行分组和64条现场预算支持独立的同预算重建比较。KUKA三机的表7只报告轴均值。不能把轴均值／标准差改记成向量RMSE，物理补偿的实测重定位与离线残差需各自评价。
- 原始指标与划分协议见 `v001/protocol.md`、`v001/logs/protocol_fingerprint.txt`。主指标是UR5、64条支持、5种子、同一未触及的测试姿态组。主同预算比较看成对比值的一侧95%上界≤1.10，并同时检查相对原文的绝对历史标记。其余机型及预算报告连续估计与区间；事后增加的门槛无法追认为原已注册主终点。各轴MAE、各轴／向量RMSE、残差范数P95同时记录。
- 对同一工况需拆分姿态时，先按六轴周期最大差≤0.5°的连通分量分组。原R3330 68行测试永久锁定，R3100用文件3开发／4测试，训练样本跨侧重合时仅保留较高优先级分组的一侧；UR5及R2700按组划分。五种子17、29、41、53、67共享预算前缀，不允许测试标签选择架构、支持集或超参。对应清单及十份原始CSV SHA-256记在 `v001/manifest.json`。
- UR5命令姿态来自表内旋转向量；名义D-H链采用经指令核对的UR5第五扭角−90°。KUKA有名义链和指令位置，`v002/real_data.py`以及后续等价版本保存KR210 R2700-2、KR210 R3100-2、KR240 R3330精确模型和由FK构造的法兰对齐名义坐标方向。R3330工具点由同场景每份支持集的**目标位置**推算（约696.4 mm法兰杆臂）；不会读取查询实测来拟合TCP。三型号目标位置的独立开发重建RMS≤0.000234 mm，各轴实际末端姿态仍无实测。公开资产 commit、许可证、源码与拟合验证见 `v001/kuka_nominal` 与 `v002/logs/command_pose_audit.json`。
- 外测误差目标是基座系中外测位置减指令位置。旧实测可评总位置，四源与姿态的真值证据在仿真或另行实验。标准误差区间以**同一台历史实机**姿态组和支持种子成对抽样，用于这个数据集内的不确定度，不外推为多台部署的总体置信区间。各样本单向未知测量噪声未拆分。

## 执行环境、版本和对照

在服务器项目根目录运行。下文 `$P` 为 `/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python`。正式神经网络工件可在配置中核对Python路径、Torch来源和包版本。早先使用其他环境的探索工件在v001/v002中单独保留，目录内有中断的旧作业；正式结果以v003及以后genshin运行目录为准。

| 产物 | 位置或命令 |
|---|---|
| 每预算各种子GTPN重建 | `v003/run_genshin.sh` 重建正式64条UR5/KUKA和436条UR5支持池参照；`v003/auxiliary_gtpn.sh` 补8/16/32条 |
| GTPN参数 | 25个1°步长名义KGS点；128宽、4头、4层编／解码、256前馈、0.3 dropout、AdamW、300轮、batch32；另存归一化、外参选择、模型、每轮训练日志与预测 |
| 零、均值、线性/非线性核、UR5几何、每场景MLP | `$P evaluation/v003/supplementary.py --output <新目录>`，既有结果 `v003/runs/statistical_mlp` |
| 同结构实测支持梯度适配及随机初始化对照 | `$P evaluation/v003/adaptation_comparison.py --model-dir runs/<run>/code --checkpoint runs/<run>/best.pt --output <新目录>`；12步、支持姿态组内划分、无外部查询标签，更新预算一致 |
| 固定共享网络真实开发 | `$P evaluation/v003/score_frozen.py --model-dir runs/<run>/code --checkpoint runs/<run>/best.pt --output evaluation/v003/runs/<run>_dev` |
| 无需虚拟预训练的多型号机理结构参照 | `v004/robust_connection.py` 与 `v004/derivation.md`；80个真实开发任务的结果与梯度验证在 `v004/runs/initial_physical_prior` |
| 汇总表、逐种子、成对置信区间 | `OPENBLAS_NUM_THREADS=1 $P evaluation/summarize_real.py --output evaluation/reports/<新版本>`；开发全矩阵在 `reports/development_002`，共233个汇总和1165种子结果。同一目录不会被覆盖。 |

## 封存测试及一次性执行

正式入口为 `v007/locked_suite.py`。定型后以单一运行名、选型证据和理由注册。本研究只使用 `evaluation/locked_final` 作为实机盲测目录。程序核对原始CSV、场景划分、选定模型全部代码和权重、评价脚本、准确的几何资产及所有重建对照。仅在完成冻结后才执行测试前向。

```bash
P=/mnt/sda/ubuntu/anaconda3/envs/genshin/bin/python
"$P" evaluation/v007/locked_suite.py register --run "$SELECTED_RUN" --reason "$SELECTION_RATIONALE"
OPENBLAS_NUM_THREADS=1 "$P" evaluation/v007/locked_suite.py run
```

`SELECTED_RUN` 取已完成的服务器模型运行目录名，`SELECTION_RATIONALE` 由模型负责人说明。进程中断后再执行相同的 `run`。每份机型/预算/种子预测在临时目录完成写入与校验，随后原子提交。恢复时校验每份已提交结果，仅补余下工作。锁文件阻止同时运行，登记后拒绝更换模型或重置选择。完成后再执行只核验已有结果。

80份任务覆盖四机型、四预算、五种子。同预算GTPN、64条支持时五次初始化集成、固定机理及仿射标定、零预测、核/线性与均值对照使用相同支持及查询。主输出为 `seed_metrics.json` 及 `paired64.json`，逐查询六维总量、分项和补全状态分别保留在各任务目录，最后的 `finished.json` 记录输出指纹。开发演练 `v007/rehearsal_001` 已经验证提交1份后恢复7份、首份哈希不变、已完成结果不重算以及拒绝另一个候选。演练从未进入正式目录。

### E3 扩展与集成对照

同支持集5模型初始化的GTPN集成、50%至100%支持量程和v006三种部署方式的设计见 `v006/protocol_addendum.md`。文稿对Mean口径的正反证据、五次初始化集成与五种支持集抽样的区别均在其中，核查可用 `$P evaluation/v006/paper_mean_audit.py`。

| 结果 | 复现入口 | 工件 |
|---|---|---|
| 固定机理模型在32/48/64条及各机型完整支持池50%/75%/100%的变化 | `$P evaluation/v006/strong_budget.py --output <新目录>` | `v006/runs/physical_budget_curve/summary.json`、同目录每查询预测 |
| 每一支持抽样下另训练4个GTPN，连同原同种子模型合计五个独立初始化 | 各运行 `bash evaluation/v006/ensemble_jobs.sh 1` 至 `4` | `v006/runs/<robot>_n64_support<id>_init<id>/` |
| 集成五个预测后计算开发MAE | `$P evaluation/v006/ensemble.py --output evaluation/v006/runs/ensemble_dev` | `ensemble_summary.json`、逐种子和查询预测 |
| v006共享模型固定前向 | `$P evaluation/v003/score_frozen.py --model-dir runs/<run>/code --checkpoint runs/<run>/best.pt --output evaluation/v003/runs/<run>_dev` | 机型、预算、种子、逐查询总量和四项预测 |
| v006随机初始化现场训练和虚拟预训练后现场微调 | `$P evaluation/v006/adaptation_comparison.py --model-dir runs/<run>/code --checkpoint runs/<run>/best.pt --output evaluation/v003/runs/<run>_adaptation` | `scratch_conditional/`、`virtual_finetuned/`及内层姿态组、权重和训练日志 |

同预算GTPN五模型集成已纳入v007正式测试入口。早期独立比较脚本留档于v003/v006。正式测试只按上方v007入口运行。

v006固定、从头训练、微调及强机理预算曲线的完整开发结果见 `reports/e3_strict_v006/README.md`，480份种子级预算对照见 `all_seeds_budgets.csv`，置信区间见 `paired_comparisons_64.json`。重新生成可执行 `OPENBLAS_NUM_THREADS=1 $P evaluation/v006/build_e3_report.py --runs strict1_v006_joint_s41 strict1_v006_fixed_s41 --output <新目录>`。跨版本与消融完整统计另见 `reports/development_004`。
