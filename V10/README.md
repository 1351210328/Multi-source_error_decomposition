# V10 研发主目录（面向真机优先、物理信息隔离与零冗余设计的多源误差分解）

本目录承载多源机械臂位姿误差分解项目 **`V10`** 版本的完整设计规范、数据集协议、输入输出与物理隔离底座、黑盒评测流水线与自动化自检测试。`V10` 严格遵循以下核心原则：

1. **聚焦核心指标，杜绝冗余与伪指标**：在训练损失、验证选模与虚拟集测试中严格锁定 **10 个核心指标**（总位姿精度 2 项 + `G / E / R` 分量位姿精度 6 项 + 单点 6D 概率校准 2 项），不引入无量纲伪 $R^2$、分块联合 `joint6d_nll` 或重复性分离支线指标。
2. **两档输入视图（三项细分测试条件）与物理信息隔离墙**：严格收束为 **全量输入（`full`，含双编码器关节输出侧实测角 `obs_q_rad` 与实测 3D 姿态）** 与 **允许实测信息缺失（细分为 `missing_obs_q` 仅缺输出侧实测关节角、`missing_obs_q_rot` 输出侧实测关节角与实测 3D 姿态双缺失）**；**机器人名义物理信息与负载信息一律不允许缺失**（空载显式输入 `0.0 kg, [0, 0, 0] m`）；**实测 3D 末端姿态遵循“有则必输、无则允缺”**，实测关节角（双编码器输出侧口径）允许缺失。机械臂静态物理信息只允许进入零学习参数解析物理引擎，可学习神经网络仅读取与物理标尺碰撞后的无量纲关系诊断量。
3. **全链路围绕三大科学问题，严格同分布评测**：虚拟测试与真机测试统一围绕 **① 总误差预测能力、② 多源物理误差分解能力、③ 不同支持集预算（`8 ~ 512`）下的样本效率** 展开；虚拟测试同步包含全量 7 档预算曲线与固定 **`b = 512` 下的三组对照测试（全量输入 vs. 仅缺实测关节角 vs. 实测关节角与 3D 姿态双缺失）**；真机评测采用与模型内部架构解耦的黑盒接口与受控单源物理差分 6 指标（`delta_{G/E/R}_{pos/rot}`）闭环验证。
4. **坚守物理融合底色，坚持零冗余与可溯源设计**：虚拟数据集中的每一项误差机理与参数均具备机器人学权威文献、国际标准或核心部件样本依据；模型架构底座与评测链路坚持零死参数、零冗余模块。

---

## 目录结构与研发阶段进度

### 模型设计前的基础底座（阶段一至阶段三：已全部定稿、落代码并通过自动化验收）

1. **阶段一：全阶段实验设计与测评指标体系规划** ✅
   - 设计文档：[docs/01_实验设计与测评指标体系规划.md](./docs/01_实验设计与测评指标体系规划.md)（真机实验二来源 `R` 已正式纳入对称双操作架构：操作 A 零人工探针纯真机天然验证 + 操作 B 受控正交探针差分）
   - 核心指标与训练损失边界：[src/metrics/metrics_v10.py](./src/metrics/metrics_v10.py)
   - 虚拟集双实验（7 档预算 + `b=512` 全量/缺失对照）与真机双实验黑盒评测：[src/eval/eval_sim_v10.py](./src/eval/eval_sim_v10.py)、[src/eval/eval_real_v10.py](./src/eval/eval_real_v10.py)（已正式封装 `eval_real_natural_R_v10` 并接入 `run_real_exp2_single_source_diff_v10`）
   - 评测命令行入口：[scripts/run_eval_v10.py](./scripts/run_eval_v10.py)

2. **阶段二：虚拟数据集 `GER-v10` 物理机理、全参数溯源与生成器实现** ✅
   - 设计文档：[docs/02_虚拟数据集生成方案与参数理论依据.md](./docs/02_虚拟数据集生成方案与参数理论依据.md)
   - 机器可读参数协议：[configs/generation_parameter_protocol.v10.json](./configs/generation_parameter_protocol.v10.json)
   - 协议校验、生成器（含先导尺度门禁）与只读读取器：[src/dataset/protocol.py](./src/dataset/protocol.py)、[src/dataset/generator.py](./src/dataset/generator.py)、[src/dataset/loader.py](./src/dataset/loader.py)
   - 生成命令行入口：[scripts/run_generate_v10.py](./scripts/run_generate_v10.py)

3. **阶段三：模型输入输出契约、零参数解析物理引擎与物理信息隔离底座** ✅
   - 设计文档：[docs/03_模型输入输出与物理信息隔离设计规范.md](./docs/03_模型输入输出与物理信息隔离设计规范.md)
   - 层 1 / 层 5 强制输入输出校验：[src/io/contracts.py](./src/io/contracts.py)
   - 层 2 零学习参数解析物理引擎：[src/io/physics_engine.py](./src/io/physics_engine.py)
   - 层 3 四大类无量纲关系诊断量与因果隔离容器：[src/io/diagnostics.py](./src/io/diagnostics.py)
   - 输入输出级 5 项架构约束验收检验套件：[src/io/verification.py](./src/io/verification.py)
   - 全链路自动化自检测试：[tests/test_v10_pipeline.py](./tests/test_v10_pipeline.py)、[tests/test_v10_io_isolation.py](./tests/test_v10_io_isolation.py)

### 模型研发与 Validation 严格选模阶段（阶段四及阶段五验证选模已完成；Test 与真机集严格封存待解封）

4. **阶段四：五条平行机理-数据耦合深度神经网络设计与实现（全部通过随机权重 5 项架构门禁）** ✅
   - 方法总设计与迭代定型文档：[docs/04_方法总体设计与多路线平行候选模型方案.md](./docs/04_方法总体设计与多路线平行候选模型方案.md)
   - 统一零参数 Pitman 商空间底座、3D 安全弹性列均衡与可微 KKT QP：[src/models/quotient_base.py](./src/models/quotient_base.py)
   - 五条平行独立路线实现：[ec_nreml.py](./src/models/ec_nreml.py)（路线 1：`EC-NREML`）、[se_pddeq.py](./src/models/se_pddeq.py)（路线 2：`SE-PDDEQ`）、[po_icnp.py](./src/models/po_icnp.py)（路线 3：`PO-ICNP`）、[pfg_vnp.py](./src/models/pfg_vnp.py)（路线 4：`PFG-VNP`）、[js_pno.py](./src/models/js_pno.py)（路线 5：`JS-PNO`）
   - 统一注册表、元训练器与全路线契约门禁：[src/models/registry.py](./src/models/registry.py)、[src/models/trainer_v10.py](./src/models/trainer_v10.py)、[scripts/run_train_v10.py](./scripts/run_train_v10.py)、[tests/test_v10_models_contracts.py](./tests/test_v10_models_contracts.py)
5. **阶段五（前半段）：服务器端 `GER-v10` 13,000 分片全量生成、五路线专属定制、20 轮肘部收敛验证、严格单因素消融与 3 随机种子选模** ✅
   - 验证选模与严谨消融总报告：[reports/V10_五路线验证选模与迭代消融报告.md](./reports/V10_五路线验证选模与迭代消融报告.md)
   - 机器可读汇总统计：[reports/v10_validation_model_selection_summary.json](./reports/v10_validation_model_selection_summary.json)
   - **最终验证胜出模型**：**路线 1 终版 `EC-NREML v4-Het`（`M_ind=160, d_model=80, d_emb=24, n_gat=2, n_film=3, min_ell=0.06, Het`，`302,031` 参数，预设入口 `build_v10_champion_model()`）**，经 20 轮肘部法收敛验证、6 项统一锚点严格单因素消融与 3 粒配对随机种子检验（3/3 全胜同方差版本），在全量 `2,120` 台 `Validation (b=512)` 三视图官方综合评分达到 **`-0.0068`**（3 种子均值 `-0.0018 ± 0.0044`，`full = 0.2323 mm / mq = 0.2406 mm / 3d = 0.2522 mm`），训练后权重在真实 Validation 分片三视图全数通过 5 项物理契约复核（尺度误差 `3.43e-12 ~ 7.89e-12`，刚体平移误差 `1.42e-13 ~ 7.61e-13`，查询负载泄漏严格 `0.0`）。
   - **其他高潜力平行路线定制终版**：`PO-ICNP v3`（5 层域解耦 Transformer + `3x/4x` 偏置）优化至 `0.6583`（`-24.3%`），`JS-PNO v3`（80 地标光滑 Matérn-3/2 局部帧）优化至 `0.8536`（`-7.7%`）。
6. **阶段五（后半段）：封存测试集正式解封与全量双实验评测（`Test-ID`、`Test-OOD` 与 9 台真机 12 序列）** ✅
   - 正式测试总报告：[reports/V10_全量测试集与真机评测总报告.md](./reports/V10_全量测试集与真机评测总报告.md)
   - 机器可读测试总清单：[reports/v10_formal_test_summary.json](./reports/v10_formal_test_summary.json)
   - 双卡 GPU 并发测试执行脚本：[scripts/run_formal_test_suite_v10.py](./scripts/run_formal_test_suite_v10.py)
   - **全量正式测试核心结果（零测试期调参）**：
     - **`Test-ID (1,060, b=512)`**：`EC-NREML v4-Het` 三视图总精度 **`0.2315 / 0.2398 / 0.2514 mm`**（3 种子完胜同方差 `v4-Homo` 及其余 4 条路线）；
     - **`Test-OOD (2,400 未见新拓扑, b=512)`**：`EC-NREML v4-Het` 达 **`0.2591 / 0.2779 / 0.2967 mm`**（`3d cov3d = 0.9565`），较第二名平行路线 `PO-ICNP v3`（`0.3984 / 0.4360 / 0.4599 mm`）领先 **`35%–36%`**；`v4-Homo` 在无编码器 `G` 分解上 3/3 种子微幅反超（`-6 µm`）；
     - **9 台真机（12 序列，`b=512/b_max`）**：`EC-NREML` 家族 9 机宏平均 **`0.2947 – 0.2987 mm`**（6D `IPA UR10`: **`0.4141 mm / 0.0484°`**，8 台 3D: **`0.2606 – 0.2621 mm`**），全面领先其余四条路线（`0.4511 – 0.4887 mm`）；真机受控差分 `delta_G = 0.1257 mm`、`delta_E_nat (1,960 对) = 0.2468–0.2508 mm`、`delta_E_6d = 0.1847 mm`，同时诚实揭示并定位了 `EC-NREML` 在真机 `delta_R` 上的 `G-R` 规范交换机理（`RMSE(Δy)=0.451 mm` 仍居第一，但 `corr(ΔG, ΔR) = -0.98`）。
7. **独立专题取证与真机 `R` 多维实证增补（不覆盖任何既有正式测试结果）** ✅
   - 专题取证总报告：[reports/V10_空间混杂与正交化权衡专题取证报告.md](./reports/V10_空间混杂与正交化权衡专题取证报告.md)
   - 机器可读原始回执目录：[reports/forensic_r_study/](./reports/forensic_r_study/)（含 `val2120_probe_bc_check.json`、`plan1_natural_real_r.json`、`plan2_multiband_probe_r.json`、`plan3_soft_rsr_sweep.json`）
   - **核心增补结论（严格只读、零修改冠军权重）**：通过五项递进式专题实验（真机逐因子归因、全量 `Val-2120` RSR 副作用体检、9 台真机零人工探针天然 `R` 验证、三频段受控探针扩展与 10 档 Soft-RSR 双端帕累托扫描），严格证明：① `EC-NREML` 是 9 台真机纯真实数据上**唯一击穿物理 `G+E` 红线（`0.4601 → 0.2972 mm`, `-35.4%`）且客观正交非刚体 `OrthR2` 唯一为正**的方法，且在减速器 2×–4× 谐波探针上总追踪误差低至 **`0.178 mm`**（领先其余路线 2.2–3.3 倍）；② 老实验二人工正交探针的 `ΔR` 偏大源于无双编码器下 6D 关节零偏固有重合（`cos=1.0000`）与窄空间放大下的空间混杂规范互换，Soft-RSR 10 档帕累托扫描证实硬/软正交虽可压低人工探针 `ΔR` 至 `0.58–0.66 mm`，但必然导致真实物理分解 `G_pos` 翻倍恶化（`+91%–99%`）与 95% 区间覆盖率跌至 `84.9%`，从而确证原版 `EC-NREML v4-Het`（`g=1.0`）已处真实物理世界的帕累托最优点。
8. **阶段六：全球顶刊跨技术路线 SOTA 全流程对比与 95% 置信度统计显著性检验** ✅
   - SOTA 全流程对比与显著性总报告：[reports/V10_全球顶刊SOTA跨路线全流程对比与统计显著性报告.md](./reports/V10_全球顶刊SOTA跨路线全流程对比与统计显著性报告.md)
   - 机器可读对比与 95% 显著性总清单：[reports/v10_sota_comparison_summary.json](./reports/v10_sota_comparison_summary.json)
   - 8 项全球顶刊/顶会 SOTA 基线与 95% 显著性检验实现：[src/baselines/](./src/baselines/)（`classical_sota.py` S1–S4、`meta_sota.py` S5–S8）、[src/metrics/significance_v10.py](./src/metrics/significance_v10.py)、[scripts/train_sota_baselines_v10.py](./scripts/train_sota_baselines_v10.py)、[scripts/run_sota_benchmark_v10.py](./scripts/run_sota_benchmark_v10.py)、[tests/test_v10_sota_baselines.py](./tests/test_v10_sota_baselines.py)
   - **核心对比与 95% 置信度检验结论**：对阵涵盖 6 大截然不同技术范式的 8 项顶刊/顶会 SOTA（*T-MECH / IEEE TIE / RCIM / Biometrika / ICML / ICLR / NeurIPS / Nature MI*），本文冠军 `EC-NREML v4-Het` 在 `Test-ID (1,060)` 与 `Test-OOD (2,400)` 全 3 视图与全 7 档预算上均以 **`100.0%` 胜率（`1,060/1,060`、`2,400/2,400`、`53/53`、`12/12`）** 极显著胜出（全局 Holm–Bonferroni 校正 Wilcoxon $p < 10^{-62}$ `***`；跨拓扑较 2024 *IEEE TIE* `KronKrig` 降错 `46%–60%`、样本效率提升 `>16×`）；在 9 台真机上显著击败全部 6 个神经/元学习/纯物理 SOTA（逐折 $p_{\text{Holm}} \le 1.56 \times 10^{-5}$ `***`），在核心物理分解 `delta_G`（`0.1257 mm`，领先 `S2/S3` 达 `4.4×–5.1×`，$p_{\text{Holm}}=0.0039$ `**`）、`delta_E_nat / delta_E_6d` 与方案 1 操作 A 重复结构残差上全面包揽第 1，同时单次 `b=512` 推断仅需 `604–641 ms`（比 `S2/S3/S4` 快 `1.3×–2.2×`）。

---

## 本地自检命令

```bash
python V10/tests/test_v10_pipeline.py
python V10/tests/test_v10_io_isolation.py
python V10/tests/test_v10_models_contracts.py
python V10/tests/test_v10_sota_baselines.py
```
