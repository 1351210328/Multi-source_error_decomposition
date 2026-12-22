# V10 方案 1 规范封装与全球顶刊 SOTA 跨路线对比总览（Walkthrough）

本次任务围绕两条主线完整落地、验证并完成三端同步（本地工作区 + GitHub `research/v10-pre-modeling-foundation-20261218` 最新 Commit `2343c0a2` + 服务器 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/`）：

---

## 一、主线 1：方案 1（零人工探针纯真机天然 `R` 验证）规范封装进 V10 正式体系

1. **实验总体规划升级**：修订 [01_实验设计与测评指标体系规划.md](file:///e:/1/MyPaper/第二项工作/项目代码/docs/01_实验设计与测评指标体系规划.md)，将真机实验二来源 `R` 升级为与来源 `E` 对称的双操作框架——**操作 A（首要真实铁证：零人工合成探针纯真机天然 `R` 验证）** + **操作 B（保留的受控正交探针差分）**。
2. **黑盒评测代码正式封装**：在 [eval_real_v10.py](file:///e:/1/MyPaper/第二项工作/项目代码/code/src/eval/eval_real_v10.py) 中正式封装 `_fit_objective_ge_ref_pos_mm_v10` 与 `eval_real_natural_R_v10`，并将其默认接入 `run_real_exp2_single_source_diff_v10`（同时新增向后兼容 `return_fold_details` 参数以零开销支持逐折 95% CI 统计），未破坏既有 `summary_6_metrics` 与历史评测接口。
3. **主报告无缝并入（零覆盖）**：在 [V10_全量测试集与真机评测总报告.md](file:///e:/1/MyPaper/第二项工作/项目代码/docs/reports/V10_全量测试集与真机评测总报告.md) 增补第 `5.4` 节完整记录方案 1 评测流程与全部 7 个主模型成绩；服务器端正式运行 `eval_real_natural_R_v10` 复现冠军数值至小数点后 6 位（`nat_R_ref_ge_mm=0.460148`、`nat_R_full_ger_mm=0.297214`、`nat_R_obj_orth_r2=+0.062755`、`nat_R_load_leak_rms_mm=0.0`）。

---

## 二、主线 2：8 项全球顶刊跨路线 SOTA 全流程对比与 95% 置信度显著性检验

### 1. 代码与统计检验基础设施
- **4 项经典/混合在线顶刊 SOTA**（[classical_sota.py](file:///e:/1/MyPaper/第二项工作/项目代码/code/src/baselines/classical_sota.py)）：`S1 poe_vjm_ls`（*IEEE/ASME T-MECH 2019 / MMT 2015 / RCIM 2011*）、`S2 poe_vjm_kron_krig`（*IEEE TIE 2024 / RCIM 2016*）、`S3 universal_reml_gp`（*Biometrika 1974 / Stein 1999*）、`S4 phys_res_mlp`（*RCIM 2023 / IEEE TIE 2022*），均严格仅在 `Validation` 网格调参并在全量 `Val-2120` 复核冻结。
- **4 项顶会/顶刊元学习与算子学习 SOTA**（[meta_sota.py](file:///e:/1/MyPaper/第二项工作/项目代码/code/src/baselines/meta_sota.py)）：`S5 phys_tnp_d`（*ICML 2022*）、`S6 anp_multihead`（*ICLR 2019* 纯数据对照组）、`S7 phys_dkt`（*NeurIPS 2020 Spotlight*）、`S8 phys_deeponet`（*Nature Machine Intelligence 2021*），均严格采用原论文官方架构与学习率，在 `GER-v10 Train (7,420)` 按 V10 标准 12 轮多视图协议充分训练至肘部收敛，并在全量 `Val-2120` 无偏选出 `best_val.pt`。
- **95% 置信度四合一配对显著性套件**（[significance_v10.py](file:///e:/1/MyPaper/第二项工作/项目代码/code/src/metrics/significance_v10.py)）：配对百分位 Bootstrap 95% CI（$B=10,000$）、双侧配对 $t$ 检验、Wilcoxon 符号秩非参数检验、全局 8 基线 Holm–Bonferroni FWER 校正、Cohen's $d_z$ 与胜率 Wilson 95% CI。
- **全流程训练、评测与分析执行脚本**：[train_sota_baselines_v10.py](file:///e:/1/MyPaper/第二项工作/项目代码/code/scripts/train_sota_baselines_v10.py)、[run_sota_benchmark_v10.py](file:///e:/1/MyPaper/第二项工作/项目代码/code/scripts/run_sota_benchmark_v10.py)、[test_v10_sota_baselines.py](file:///e:/1/MyPaper/第二项工作/项目代码/code/tests/test_v10_sota_baselines.py)。

### 2. 核心实证结果（详见完整报告与机器可读总表）
- 完整中文报告：[V10_全球顶刊SOTA跨路线全流程对比与统计显著性报告.md](file:///e:/1/MyPaper/第二项工作/项目代码/docs/reports/V10_全球顶刊SOTA跨路线全流程对比与统计显著性报告.md)
- 机器可读总清单：[v10_sota_comparison_summary.json](file:///e:/1/MyPaper/第二项工作/项目代码/results/summaries/v10_sota_comparison_summary.json)

| 核心评测场景 | 本文冠军 `EC-NREML v4-Het` | 次强外部 SOTA 表现 | 95% 置信度配对显著性结论（Holm–Bonferroni） |
|---|---|---|---|
| **`Test-ID (1,060, b=512)`**<br>`full / mq / 3d` (mm) | **`0.2315 / 0.2398 / 0.2514`** | `S2 KronKrig`: `0.3590 / 0.5346 / 0.5288`<br>`S7 Phys-DKT`: `0.4545 / 0.5480 / 0.5535` | **对全部 8 个 SOTA 达成 `1060/1060` 与 `53/53`（100%）全胜**，$p_{\text{W,Holm}} < 10^{-62}$ (`***`) |
| **`Test-OOD (2,400, b=512)`**<br>`full / mq / 3d` (mm) | **`0.2591 / 0.2779 / 0.2967`** | `S2 KronKrig`: `0.4981 / 0.6948 / 0.6909`<br>`S7 Phys-DKT`: `0.5681 / 0.6918 / 0.7001`<br>`S6 ANP`: `1.2721 / 1.4207 / 1.2488` | **对全部 8 个 SOTA 达成 `2400/2400` 与 `12/12`（100%）全胜**，相对最强 `S2` 降错 **46.0%–59.5%**、样本效率提升 **>16×** |
| **9 台真机实验一 `b=512`**<br>9 机宏平均 (`6D / 3D`, mm) | **`0.2956`** (`0.4141 / 0.2621`) | `S3 Univ-REML`: `0.2798` (`ns`)<br>`S2 KronKrig`: `0.2876` (`ns`)<br>`S4 ResMLP`: `0.3155`, `S7 DKT`: `0.3868` | **极显著击败全部 6 个神经/元学习/纯物理 SOTA**（$p_{\text{W,Holm}} \le 1.56 \times 10^{-5}$ `***`）；与 `S2/S3` 在 `b=512` 统计无显著差异（`p=0.58/0.25 ns`），且在 5 条核心多负载/6D 序列全获第 1、在 `b=32/128` 显著反超 `S2` |
| **9 台真机实验二（核心物理分解）**<br>`delta_G / delta_E_nat / delta_E_6d / Op-A OrthR2` | **`0.1257 / 0.2508 / 0.1847 / +0.0628`** | `S2`: `0.5570 / 0.2747 / 1.2772 / -0.1184`<br>`S3`: `0.6457 / 0.2565 / 0.2541 / +0.1226`<br>`S7`: `0.4185 / 0.2863 / 1.2706 / -0.2499` | **`delta_G` 领先全部 8 个 SOTA 达 `4.4×–5.1×`（$p_{\text{W,Holm}}=0.0039$ `**`）**；`delta_E` 与重复结构残差全场第 1；且零神经网络 `S3` 复现相同 `delta_R_opB=2.596 mm` (`p=0.233 ns`) 交叉确证了窄空间一步 REML 规范交换机理 |
| **单次 `b=512` 推理延迟** | **`641 ms (CPU) / 604 ms (GPU)`** | `S2`: `1,177 ms`、`S3`: `835 ms`、`S4`: `1,407 ms` | 比高精在线统计/残差基线快 **`1.30×–2.19×`** |

---

## 三、全量回归验收与三端同步记录
- **本地全量回归测试**：`test_v10_pipeline.py`、`test_v10_io_isolation.py`、`test_v10_models_contracts.py`、`test_v10_sota_baselines.py` **4 套套件 100% 通过**。
- **GitHub 推送记录**（`research/v10-pre-modeling-foundation-20261218`）：`a57ef881`（方案 1 封装与主文档并入）→ `4c836a16`（8 项顶刊 SOTA 与显著性模块及脚本）→ `1268448c`（`Phys-TNP-D` 与 `Phys-DeepONet` 官方架构纠偏）→ `2343c0a2`（SOTA 对比总报告、95% CI 总清单与 `V10/README.md` 更新）。
- **服务器端存档位置**：`/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/v10_sota_benchmarks/`（含 4 份元训练完整检查点与 28 份逐安装/逐折原始评测 JSON）与 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/code/releases/2343c0a29b19a8c7545d32689ed3e34c70c7d19d/`，严格遵守 `/mnt/sdc` 磁盘规范，零占用 `/home/ubuntu/`。
