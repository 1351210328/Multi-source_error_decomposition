# V10 方案 1 正式入轨与全球顶刊跨领域 SOTA 全流程对比实验实施计划

## Goal Description

本计划严格按照既定顺序分两大阶段完成，全程遵循**严守测试集隔离、绝不覆盖既有正式评测成果、代码与文档全中文规范及三端（本地 / GitHub / 服务器）完整同步**原则：

1. **阶段一（任务 1）：将“方案 1（零人工探针纯真机天然 `R` 验证）”正式纳入 V10 实验体系主线**
   - 将此前游离于专题脚本中的方案 1 正式升级为真机实验二来源 `R` 的**操作 A（纯真机天然非刚体残差实测验证）**，与来源 `E` 的“操作 A（1,960 对天然多载）+ 操作 B（6D 受控静力）”形成完全对称的双轨验证体系，同时**完整保留原有来源 `R` 正交探针差分（操作 B）不覆盖**。
   - 同步完成总体实验规划文档更新、评测代码规范封装（只增不改老函数）、单元测试验证以及主线评测总报告整合。
2. **阶段二（任务 2）：全球顶级期刊跨领域 SOTA 方法全流程对比试验与 95% 置信度统计显著性检验**
   - 基于对全球机器人学（*IEEE T-RO, IEEE/ASME T-MECH, IEEE TIE, RCIM, MMT*）、空间统计学（*Biometrika, Technometrics*）与机器学习/算子学习（*ICML, NeurIPS, ICLR, Nature Machine Intelligence*）顶级期刊/顶会的系统文献调研，精选并忠实实现 **8 个分属不同技术路线的代表性 SOTA 方法**。
   - 遵循“有官方超参优先使用官方超参，无官方针对机械臂标定超参的严格仅在 `GER-v10 Train (7,420) / Validation (2,120)` 上合理调优”的公平原则，完成全部 SOTA 方法与我方冠军 `EC-NREML v4-Het` 在 **`Test-ID (1,060)`、`Test-OOD (2,400)` 与 `9 台真机（12 序列，含实验一 + 实验二及方案 1）`** 上的全流程同口径黑盒对比评测。
   - 建立严格的 **95% 置信度四合一配对统计显著性检验套件**（配对 Bootstrap 95% CI、配对 $t$ 检验、Wilcoxon 符号秩检验、Holm–Bonferroni 多重比较校正 + Cohen's $d_z$ 效应量与胜率），产出可发表级别的权威对比报告并同步上传 GitHub 与服务器。

---

## User Review Required

> [!IMPORTANT]
> **决策确认 1：精选的 8 个全球顶刊跨领域 SOTA 对照基线名单是否满意？**
> 以下 8 个方法覆盖 **6 大完全不同的技术路线**（纯物理、物理+Kriging/GP、纯统计混合效应 REML、物理+残差神经网络、Transformer/注意力神经过程元学习、深度核迁移贝叶斯元学习、科学计算神经算子），全部对应真实顶刊/顶会论文。如主人希望增删特定论文方法（例如是否额外纳入自研前代 `PhyNet-GER v9` 作为跨代基线），请在此确认：
> - **特别说明（关于前代 `PhyNet-GER v9`）**：因 `v9` 是在早期 `GER-v9`（不含双编码器与 18-DoF 离轴统一协议）上训练的，为保证绝对公平，本次 8 大 SOTA 中的可学习模型均严格在同一份 `GER-v10 Train (7,420)` 上训练、同一份 `Validation (2,120)` 上调参选模。

> [!IMPORTANT]
> **决策确认 2：4 个需要元训练的顶会神经 SOTA（`Phys-TNP-D`、`ANP-MultiHead`、`Phys-DKT`、`Phys-DeepONet`）训练算力与预计总耗时确认**
> - 本项目 4 个非参数/逐机在线求解 SOTA（`POE-VJM-LS`、`POE-VJM+KronKrig`、`Universal-REML-GP`、`Phys-ResMLP`）无需全量元训练，仅需在 `Val` 上验证合理正则/学习率后直接评测；
> - 4 个跨机械臂元学习顶会 SOTA 需要在 `GER-v10 Train (7,420)` 上执行完整多视图元训练与 `Val-2120` 选模，再与其余 4 个非元训练基线一并跑完全量 `Test-ID (1,060)` + `Test-OOD (2,400)` + `9 台真机 (12 序列)` + 95% 置信度检验。
> - 利用服务器 GPU（优先使用空闲 A6000，若他人在用则礼让排队或双卡错峰）+ 多核 CPU 并发，预计总计算耗时约 **5～9 小时**（非常契合 `/goal` 无人值守长程运行模式）。

> [!NOTE]
> **不破坏既有成果承诺**
> - 所有既有模型检查点（`ec_nreml_v4_het_m160_best_val.pt` 等）、既有 45 份正式测试落盘 JSON、`code/src/models/` 下五条 V10 平行路线源码、以及原有 `eval_real_delta_{G,E,R}_v10` 函数实现均**保持原样不破坏**。
> - 新 SOTA 基线全部隔离存放在新建子包 `code/src/baselines/`，其训练产物与测试回执全部写入服务器合法目录 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/v10_sota_benchmarks/`，绝不占用 `/home/ubuntu/`。

---

## Proposed Changes

### 阶段一（任务 1）：方案 1 正式并入 V10 实验体系、代码与主线文档

```mermaid
flowchart LR
    DOC["docs/01_实验设计与测评指标体系规划.md<br/>来源 R 升级为 操作A(天然实测) + 操作B(受控探针)"]
    CODE["code/src/eval/eval_real_v10.py<br/>新增 eval_real_natural_R_v10()<br/>并接入 run_real_exp2_single_source_diff_v10()"]
    TEST["code/tests/test_v10_pipeline.py<br/>新增方案1全链路契约单元测试"]
    REP["docs/reports/V10_全量测试集与真机评测总报告.md<br/>保留老结果不覆盖 + 新增 5.4 节正式汇总方案1"]
    DOC --> CODE --> TEST --> REP
```

#### [MODIFY] [01_实验设计与测评指标体系规划.md](file:///e:/1/MyPaper/第二项工作/项目代码/docs/01_实验设计与测评指标体系规划.md)
- 在第 `3.3` 节“来源 $R$（非刚体空间残差）”中，与来源 $E$ 完全对称地拆分为：
  - **实验操作 A（纯真机天然非刚体残差实测评估 —— 零人工探针，首要实测铁证）**：明确定义外部统一零参数物理参考基线 `RefGE`（SVD-OLS 刚体 + 非负 18-DoF 线性弹性）、查询 3D 位置空间客观正交补投影 $P_{GE}^\perp$ 及 4 项核心指标：`nat_R_gain_over_ref_ge_mm`（击穿物理红线净降幅）、`nat_R_obj_orth_r2`（客观正交非刚体解释方差 $R^2_\perp$）、`nat_R_load_leak_rms_mm`（1,960 对多载零泄漏）与 `nat_R_repeatable_err_mm`（多逼近重复构型确定性信号误差）；
  - **实验操作 B（6 维关节空间正交非刚体探针差分）**：完整保留原有 `delta_R_pos_rmse_mm`、`delta_R_rot_rmse_deg` 定义不变，并注明其作为理想正交规范差分测试的理论边界。
- 同步在指标总表中补列操作 A 指标定义（与原有 6 项差分指标清晰分列）。

#### [MODIFY] [eval_real_v10.py](file:///e:/1/MyPaper/第二项工作/项目代码/code/src/eval/eval_real_v10.py)
- **只增不改**：保持 `eval_real_delta_G_v10`、`eval_real_delta_E_natural_v10`、`eval_real_delta_E_6d_controlled_v10`、`eval_real_delta_R_v10` 原有逻辑与默认随机种子一字不改。
- 新增正式公共函数：
  - `_fit_objective_ge_ref_pos_mm_v10(req, p00_qry_m)`：外部统一零学习参数物理基线（SVD-OLS 刚体 + 3 步非负 18-DoF 弹性交替拟合 + 查询 3D 位置 `G+E` 正交基 $Q_{GE}$）；
  - `eval_real_natural_R_v10(predictor, datasets, *, budget=512, n_folds=5, leak_budget=256, seed=42)`：在全部 9 台真机（12 序列）执行方案 1 全套天然 `R` 实测检验，返回 12 序列明细、9 物理机等权宏平均、6D/3D 分口径汇总、1,960 对多载 `R` 零泄漏及 `UNIMORE KR210` 重复构型信号剥离指标；
  - 更新 `run_real_exp2_single_source_diff_v10(..., include_natural_r=True, natural_r_budget=512)`：将操作 A 输出挂载至新增键 `natural_R_verification` 与摘要键 `summary_natural_R`，彻底向后兼容原有 `summary_6_metrics`。

#### [MODIFY] [test_v10_pipeline.py](file:///e:/1/MyPaper/第二项工作/项目代码/code/tests/test_v10_pipeline.py)
- 新增 `test_real_natural_r_operation_a_contract()`：在合成多负载/重复构型真机测试对象上校验 `eval_real_natural_R_v10` 的外部客观正交投影防作弊性、零泄漏数值精确性以及 `run_real_exp2_single_source_diff_v10` 返回结构兼容性。

#### [MODIFY] [V10_全量测试集与真机评测总报告.md](file:///e:/1/MyPaper/第二项工作/项目代码/docs/reports/V10_全量测试集与真机评测总报告.md) & [README.md](file:///e:/1/MyPaper/第二项工作/项目代码/V10/README.md)
- **绝对不覆盖任何既有表格与数字**；在主报告第五章新增 `5.4 节（真机实验二·来源 R 操作 A：零人工探针纯真机天然非刚体残差验证）`，正式汇总方案 1 实验过程、全部 7 个主模型 9 机宏平均总表、6D/3D 分表、12 序列逐机表、1,960 对多载零泄漏及可重复构型信号剥离结果，并与 `5.2 / 5.3` 节操作 B 及专题报告建立明确交叉引用。
- 使用正式封装后的 `eval_real_natural_R_v10` 复跑一遍冠军验证与 `plan1_natural_real_r.json` 数值 100% 字节级对表一致。

---

### 阶段二（任务 2）：全球顶刊 8 大 SOTA 跨领域方法对比试验 + 95% 置信度检验

#### 2.1 精选 8 大全球顶刊跨领域 SOTA 方法清单与超参数来源

| 编号 | 模型标识 | 技术路线 | 全球顶级期刊 / 顶会出处 | 超参数来源与公平调参策略 |
| :---: | :--- | :--- | :--- | :--- |
| **S1** | `poe_vjm_ls` | 纯物理刚体+柔顺耦合标定 | **Kamali & Bonev (2019)**, *IEEE/ASME T-MECH* 24(6):2733–2744; **Klimchik et al. (2015)**, *MMT* / **Dumas et al. (2011)**, *RCIM* | 无神经参数；POE 刚体 SVD + 非负 18-DoF VJM 弹性耦合 QP，正则系数 `lam_g, lam_e` 在 `Val` 网格择优；`R ≡ 0`，解析残差协方差 |
| **S2** | `poe_vjm_kron_krig` | 物理标定 + 改进 Kronecker Kriging / ARD-GP | **Min, Ni, Chen, Liu, & Lee (2024)**, *IEEE TIE* 71(4):3884–3893; **Zeng, Tian, & Liao (2016)**, *RCIM* 42:113–120 | **官方范式**：步 1 物理 POE+VJM 分离 `G/E`；步 2 按支持集边际对数似然（L-BFGS MLE）逐机在线优化各向异性 Matérn-3/2 核超参 + Kronecker 通道相关矩阵（`full` 视图同样给予公平伴随差分升级）；初值与约束边界在 `Val` 验证 |
| **S3** | `universal_reml_gp` | 经典纯统计一步联合混合效应通用 Kriging（无神经网络） | **Harville (1974)**, *Biometrika*; **Stein (1999)** *Interpolation of Spatial Data*; **Rasmussen & Williams (2006)** *GPML* | **经典统计黄金范式**：固定物理基 $X_G, X_E$ + 标准关节空间 Matérn-5/2 核，单任务在线极大化 Profile REML 似然求解（零神经网络、无深度核、无伴随算子核），直接量化神经网络上下文学习器的净贡献 |
| **S4** | `phys_res_mlp` | 物理机理 + 逐机残差神经网络混合补偿 | **Tan, Yang, & Ding (2023)**, *RCIM* 80:102476; **Cao et al. (2022)**, *IEEE TIE* 69(4):3865–3875 | 步 1 物理 POE+VJM 标定 `G/E`；步 2 对每台机械臂支持集在线训练轻量 3 层残差 MLP（仅输入构型 $q$ 保证 `R` 零负载泄漏，带早停、权重衰减与异方差对角方差头）；隐宽、学习率、L2、早停轮数严格在 `Val` 网格调优确保高精防过拟合 |
| **S5** | `phys_tnp_d` | Transformer 神经过程（上下文序列元学习） | **Nguyen & Grover (2022)**, *ICML 2022*, *"Transformer Neural Processes"* | **优先采用官方默认超参**：`d_model=128`, `n_layers=6`, `n_heads=4`, `d_ff=256`, `lr=5e-4`, AdamW + Cosine, `grad_clip=1.0`；在 Pitman 物理商空间中通过上下文-目标注意力预测 `G/E/R` 条件后验均值与协方差，在 `Train 7,420` 充分元训练并经 `Val-2120` 选优 |
| **S6** | `anp_multihead` | 注意力神经过程（纯数据上下文元学习） | **Kim et al. (2019)**, *ICLR 2019*, *"Attentive Neural Processes"* | **严格采用 DeepMind 官方架构超参**：确定性 8 头交叉注意力路径 + 全局潜变量路径，`d=128`、3 层编码/解码 MLP、Adam `lr=5e-4`；纯数据端到端（不嵌入物理求解器）直接由支持集预测三头 `G/E/R` 与不确定度，在 `Train 7,420` 充分元训练、在 `Val-2120` 选优 |
| **S7** | `phys_dkt` | 深度核迁移贝叶斯元学习（Deep Kernel Transfer） | **Patacchiola et al. (2020)**, *NeurIPS 2020 Spotlight*, *"Bayesian Meta-Learning for the Few-Shot Setting via Deep Kernels"* | **采用官方核心架构与优化配置**：共享 3 层 MLP 深度特征嵌入 + 精确 GP 边际似然联合元训练（Adam `lr=1e-3`, Cosine），叠加物理 `G+E` 基底与标准深核残差 GP（不含我们的变差图 GAT、伴随推前算子核、混合谱基与异方差网），在 `Train 7,420` 元训练、在 `Val-2120` 选优 |
| **S8** | `phys_deeponet` | 物理引导深度算子网络（DeepONet） | **Lu, Jin, Pang, Zhang, & Karniadakis (2021)**, *Nature Machine Intelligence* 3:218–229 | **采用官方 Branch-Trunk 架构设计**：置换不变 Set-Branch 编码支持集残余误差采样 + 4 层 $\tanh$/GELU Trunk 编码查询构型，潜空间维度 `p=128` 内积融合 + 异方差不确定度头，耦合解析物理 `G+E` 基底；Adam `lr=1e-3` + Cosine 在 `Train 7,420` 充分训练并经 `Val-2120` 选优 |

#### 2.2 新增代码文件规划（完全隔离，不污染现有 `code/src/models/`）

#### [NEW] `code/src/baselines/__init__.py`
- 统一导出 8 大 SOTA 基线构建器、黑盒预测器工厂 `make_sota_baseline_predictor()` 与元数据注册表（含完整论文引文与超参来源标注）。

#### [NEW] `code/src/baselines/classical_sota.py`
- 实现 4 个无需全量元训练的逐机/在线物理与统计 SOTA：
  - `POEVJMLSPredictor` (`S1: poe_vjm_ls`)
  - `POEVJMKronKrigPredictor` (`S2: poe_vjm_kron_krig`，Min et al. 2024 *IEEE TIE* 改进 Kronecker Kriging + L-BFGS MLE)
  - `UniversalREMLGPPredictor` (`S3: universal_reml_gp`，Harville 1974 / Stein 1999 经典无神经一步联合 REML)
  - `PhysResMLPPredictor` (`S4: phys_res_mlp`，Tan et al. 2023 *RCIM* / Cao et al. 2022 *IEEE TIE* 物理+逐机残差 MLP)
- 全部严格实现 `UnifiedRequestV6 / UnifiedRequestV10 -> PredictionV10` 黑盒接口并经过 `validate_prediction_v10` 校验（确保 `y_hat == g_hat + e_hat + r_hat_cond`、协方差严格 SPD、`R` 零负载泄漏）。

#### [NEW] `code/src/baselines/meta_sota.py`
- 实现 4 个跨机械臂元学习顶会/顶刊 SOTA（全部继承 PyTorch `nn.Module` 与统一预测器包装，复用 V10 官方 `compute_v10_training_loss` 三视图损失函数在 `Train 7,420` 公平元训练）：
  - `PhysTNPDModel` (`S5: phys_tnp_d`，Nguyen & Grover, ICML 2022)
  - `ANPMultiHeadModel` (`S6: anp_multihead`，Kim et al., ICLR 2019)
  - `PhysDKTModel` (`S7: phys_dkt`，Patacchiola et al., NeurIPS 2020)
  - `PhysDeepONetModel` (`S8: phys_deeponet`，Lu et al., *Nature Machine Intelligence* 2021)

#### [NEW] `code/scripts/train_sota_baselines_v10.py`
- 负责：
  1. 在 `Validation` 子集（53 机型全覆盖）上对 `S1–S4` 的合理正则/学习率执行只读验证网格寻优并锁定最优配置；
  2. 在 `GER-v10 Train (7,420)` 上利用 GPU 并发训练 `S5–S8`（含收敛监控与全量 `Val-2120` 选出各自最优 `best_val.pt`，确保 4 个顶会神经 SOTA 均充分收敛而非半成品！）。

#### [NEW] `code/src/metrics/significance_v10.py`
- 实现顶刊标准 **95% 置信度配对统计显著性检验模块**：
  - `paired_bootstrap_ci_95(a, b, n_boot=10000, seed=42)`：计算差值均值与 95% 百分位/BCa 置信区间；
  - `paired_significance_suite(ref_vals, base_vals, *, lower_is_better=True)`：一次返回差值均值、95% CI、`p_ttest`（配对 $t$ 检验）、`p_wilcoxon`（Wilcoxon 符号秩检验）、`cohens_dz`（效应量）与 `win_rate`（及 Wilson 95% CI）；
  - `holm_bonferroni_adjust(p_values)`：跨 8 大 SOTA 多重比较族错误率校正（$\alpha = 0.05$）；
  - 同时支持**逐安装实例配对**（`Test-ID N=1,060`、`Test-OOD N=2,400`）与**按机型聚类配对**（`Test-ID 53 机型`、`Test-OOD 12 机型`）及**真机按 12 序列 / 60 独立折次配对**多层级显著性核验。

#### [NEW] `code/scripts/run_sota_benchmark_v10.py`
- 全流程 SOTA 统一黑盒评测与 95% 置信度检验主执行器：
  1. 对我方冠军 `EC-NREML v4-Het (s2)` 执行一次只读逐安装/逐折明细导出（零改权重，与正式总报告数值逐项核对一致）；
  2. 对全部 8 大 SOTA 方法执行完整 V10 测试协议：
     - `Test-ID (1,060)`：`full` 7 档预算（`8..512`）+ `b=512` 三视图（`full / missing_obs_q / missing_obs_q_rot`），保存逐安装 10 项指标向量；
     - `Test-OOD (2,400)`：同上全量评测 + 逐安装向量；
     - `9 台真机 (12 序列)`：实验一（7 档预算 × 5 折）+ 实验二（`delta_G / delta_E_nat / delta_E_6d / delta_R_opB` + **正式封装的方案 1 `natural_R_opA`**），保存逐序列×逐折明细；
     - 附带单任务推理时延（`b = 512`, GPU & CPU）与参数量对比基准。
  3. 自动调用 `significance_v10.py` 生成完整 95% 置信度显著性检验表与机器可读汇总 JSON `results/summaries/v10_sota_comparison_summary.json`。

#### [NEW] `docs/reports/V10_全球顶刊SOTA跨路线全流程对比与统计显著性报告.md`
- 全中文撰写发表级对比报告，包含：
  1. 8 大全球顶刊/顶会 SOTA 方法的学术谱系、公式机制与官方/验证集超参数溯源表；
  2. `Test-ID (1,060)`、`Test-OOD (2,400)` 全三视图与 7 档预算效率横向对比总表；
  3. 9 台真机（12 序列）实验一与实验二（完整含操作 A 天然 `R` 验证与操作 B 受控探针）全量横向对比总表；
  4. **95% 置信度统计显著性总表**（配对均值差、95% Bootstrap CI、配对 $t$ / Wilcoxon $p$ 值、Holm–Bonferroni 校正 $p_{\text{adj}}$、Cohen's $d_z$ 效应量与逐台胜率）；
  5. 推理时延与计算复杂度对照表及深度机理讨论。
- 同步在 `V10/README.md` 挂载 SOTA 对比报告入口，最后全部提交推送至 GitHub 并同步服务器最新 release。

---

## Verification Plan

### Automated Tests
1. **阶段一评测代码与既有测试全量回归**：
   ```powershell
   e:\1\MyPaper\第二项工作\.research_venv\Scripts\python.exe e:\1\MyPaper\第二项工作\项目代码\V10\tests\test_v10_pipeline.py
   e:\1\MyPaper\第二项工作\.research_venv\Scripts\python.exe e:\1\MyPaper\第二项工作\项目代码\V10\tests\test_v10_io_isolation.py
   e:\1\MyPaper\第二项工作\.research_venv\Scripts\python.exe e:\1\MyPaper\第二项工作\项目代码\V10\tests\test_v10_models_contracts.py
   ```
2. **新增 SOTA 基线契约与显著性检验单元测试**（新增 `code/tests/test_v10_sota_baselines.py`）：
   - 校验全部 8 大 SOTA 基线严格通过 `validate_prediction_v10`（形状闭合、`y_hat == g_hat + e_hat + r_hat_cond`、协方差矩阵严格正定、支持 3 档合法视图与 3D 单靶球模式、`R` 头对查询负载变化零泄漏）；
   - 校验 `significance_v10.py` 在已知分布合成样本上 95% CI、Wilcoxon、配对 $t$ 检验与 Holm–Bonferroni 校正的数值正确性。

### Numerical & Reproducibility Verification
1. **方案 1 封装一致性核对**：使用正式封装函数 `eval_real_natural_R_v10` 在服务器重跑 `EC-NREML v4-Het`，确认输出与已归档的 `plan1_natural_real_r.json`（`9-rob RefGE=0.4601, GER=0.2972, OrthR2=+0.0628, LoadLeak=0.00000`）完全一致。
2. **冠军基准一致性核对**：确认用于 95% 置信度配对检验的 `EC-NREML v4-Het` 逐安装明细聚合均值，与已冻结主报告 `v10_formal_test_summary.json` 小数点后 4 位 100% 一致，证实零改动、零覆盖。
3. **SOTA 充分收敛与合理调参核对**：检查 4 个可学习 SOTA（`S5–S8`）的训练/验证曲线，确保全部收敛良好、无欠拟合或梯度爆炸；检查 `S1–S4` 在 `Validation` 上的网格调优记录，确保绝无“稻草人弱基线”。
4. **三端同步核验**：确认 `git status` 干净、通过仓库提交策略检查、成功推送 GitHub 并将完整最新提交同步部署至服务器 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/code/releases/<SHA>`。
