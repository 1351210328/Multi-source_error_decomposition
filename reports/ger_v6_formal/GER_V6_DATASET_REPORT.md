# GER-v6 物理保真多源位姿误差数据集与统一任务协议完成报告

- **版本标识**：`GER-v6.0.0-physical-field`
- **协议文件**：`configs/generation_parameter_protocol.v6.json`
- **划分清单**：`configs/split_manifest_v6.json`
- **服务器正式数据集路径**：`/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/ger_v6_formal_e12e274b`（27 GB，13,000 台分片）
- **审计报告路径**：`reports/ger_v6_formal/`（含 SHA-256 指纹与 7 份全量分片清单 `installation_manifest-0000..0006.jsonl`）

---

## 1. 全量生成与哈希审计总览（13,000 / 13,000 100% 通过）

| 角色划分 (Role) | 代表机型数 | 验证通过安装实例数 | 单台网格 (`构型 × 负载 × 到达`) | 总原始观测条数 | 审计通过率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 53 (ID) | **7,420 / 7,420** | `400 × 8 × 3 = 9,600` | 71,232,000 | **100.00%** |
| **Validation-Selection** | 53 (ID) | **1,060 / 1,060** | `400 × 8 × 3 = 9,600` | 10,176,000 | **100.00%** |
| **Validation-Calibration** | 53 (ID) | **1,060 / 1,060** | `400 × 8 × 3 = 9,600` | 10,176,000 | **100.00%** |
| **Test-ID** | 53 (ID) | **1,060 / 1,060** | `400 × 8 × 3 = 9,600` | 10,176,000 | **100.00%** |
| **Test-OOD** | 12 (OOD) | **2,400 / 2,400** | `400 × 8 × 3 = 9,600` | 23,040,000 | **100.00%** |
| **总计 (Total)** | **65（57 结构簇）** | **13,000 / 13,000** | **`9,600 / 实例`** | **124,800,000** | **100.00%** |

---

## 2. 顶层 `G / E / R` 三源物理占比与分梯队统计（全库 13,000 台实测）

相比 `v5.3.2` 倒挂的能量占比（`P_G = 23.6%, P_E = 57.4%, P_R = 19.0%`），`GER-v6` 在完全不依赖事后缩放系数的前提下，仅凭恢复真实物理公差、四级减速器刚度与构型条件分布场，自然涌现出与工业机器人标定文献及本库实测数据（`UR5_all = 2.47 mm`、`KR240R3330 = 1.85~2.02 mm`）高度吻合的三源层级：

| 物理架构梯队 | 实例数量 | $P_G$ 能量占比 | $P_E$ 能量占比 | $P_R$ 能量占比 | $\mathrm{RMS}_G$ (mm) | $\mathrm{RMS}_E$ (mm) | $\mathrm{RMS}_R$ (mm) | 总误差 $\mathrm{RMS}_{\text{total}}$ (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1：轻量化全谐波协作臂**（17 款） | 3,400 | 58.10% | **37.89%** | 4.01% | 1.472 | 1.199 | 0.336 | **1.934** |
| **Tier 2：小型精密高速工业臂**（10 款） | 2,000 | **70.21%** | 22.81% | 6.98% | 1.141 | 0.620 | 0.325 | **1.334** |
| **Tier 3：中型混合传动工业臂**（21 款） | 4,200 | 62.40% | 32.25% | 5.35% | 1.610 | 1.194 | 0.426 | **2.050** |
| **Tier 4：重型全 RV 铸铁工业臂**（17 款） | 3,400 | 66.18% | 27.83% | 5.99% | 1.752 | 1.108 | 0.482 | **2.123** |
| **全库总计 / 宏均值（65 款）** | **13,000** | **63.47%** | **31.12%** | **5.42%** | **1.552** | **1.103** | **0.406** | **1.946** |

- 其中 $R$ 的位置均方根 `0.4064 mm` 由两部分正交合成：
  1. **确定性未建模系统残差均值场** $\boldsymbol{\mu}_{R,\mathcal{I}}(\mathbf{q})$：`0.4041 mm` RMS（模拟刚体几何与准静态弹性之外的减速器高阶传递波纹、线束微力矩等未知系统性机理）；
  2. **每次到达独立抽样的异方差随机波动** $L_{R,\mathcal{I}}(\mathbf{q})\boldsymbol{\varepsilon}_{i,l,k}$：`0.0433 mm` RMS（$3\sigma \approx \pm 0.13\text{ mm}$，严格锚定各机型官方 ISO 9283 重复定位精度手册指标 `±0.015 ~ ±0.14 mm` 与激光跟踪仪测量底噪）。

---

## 3. 四大模块核心物理升级摘要

### 3.1 $R$：构型条件异方差分布参数场（Option R-B，`src/ger_v6/r_field_v6.py`）
- **安装实例唯一场函数**：每台安装实例 $\mathcal{I} = (\text{signature}, \text{slot})$ 独立抽取专属超参数（幅值系数 $\kappa_{\mu,\mathcal{I}}$、ARD 长度尺度 $\boldsymbol{\ell}_{\mu,\mathcal{I}}, \boldsymbol{\ell}_{\sigma,\mathcal{I}}$、各轴磨损重复性倍率 $\boldsymbol{\kappa}_{q,\mathcal{I}}$、异方差调制深度 $\gamma_{\sigma,\mathcal{I}}$、测量底噪系数 $\kappa_{\text{amb},\mathcal{I}}$）以及基于 $M=256$ 个打乱 Sobol 诱导节点的连续 $C^1$ Matérn-3/2 核函数权重，确保**不同安装实例（即便同一型号机械臂的不同机台）拥有截然不同的场函数** $\mathcal{F}_{\mathcal{I}_1} \neq \mathcal{F}_{\mathcal{I}_2}$。
- **确定性映射与邻域平滑渐变**：对固定机台 $\mathcal{I}$，输入关节角 $\mathbf{q}$ 确定性输出分布参数 $\boldsymbol{\theta}_{\mathcal{I}}(\mathbf{q}) = \big(\boldsymbol{\mu}_{R,\mathcal{I}}(\mathbf{q}), \Sigma_{R,\mathcal{I}}(\mathbf{q})\big)$，相同 $\mathbf{q}$ 输出逐比特严格一致，相近 $\mathbf{q}_1 \approx \mathbf{q}_2$ 输出平滑渐变；协方差 $\Sigma_{R,\text{tcp}}(\mathbf{q}) = J_{\text{tcp}}(\mathbf{q})\,\mathrm{diag}(\boldsymbol{\sigma}_q^2(\mathbf{q}))\,J_{\text{tcp}}(\mathbf{q})^\top + e^{\gamma_0 g_0(\mathbf{q})}\Sigma_{\text{sensor}}$ 精确刻画伸展力臂各向异性放大效应，并经精确旋量算子 $M_{\text{chart}\leftarrow\text{tcp}}(\mathbf{q})$ 映射回 `SE(3)` 左对数图。
- **全独立到达抽样**：废除旧版跨负载共享同一随机数的 `r[:, None, :, :]`，对全部 `(400, 8, 3)` 每一次物理到达 $(i, l, k)$ 独立抽样 $\mathbf{r}_{i,l,k} \sim \mathcal{N}\big(\boldsymbol{\mu}_{R,\mathcal{I}}(\mathbf{q}_i), \Sigma_{R,\mathcal{I}}(\mathbf{q}_i)\big)$，并在 `truth.npz` 中同时保存实现值 `R` 与真实场参数 `R_mean, R_chol`。

### 3.2 $G$：完整 48 维刚体运动学与零位公差（`src/ger_v6/geometry_v6.py`）
- 补齐旧版被正交投影抹除的第一大几何误差源 **6 维关节零位标定偏置 $\Delta \mathbf{q}_0$**（按梯队装配基准与臂展阻尼分级），连同 **30 维完整连杆三维平移（含轴向长度误差 $\Delta d_i$）与两正交轴线倾角**、**6 维末端法兰偏置**与 **6 维基座坐标系注册残差**，构成物理完备的 48 维刚体几何公差体系。

### 3.3 $E$：四级传动架构刚度、`[0% - 80%]` 8 档负载与平滑换向空程（`src/ger_v6/elastic_v6.py`）
- 依据 Dumas et al. (2011)、Nubiola & Bonev (2013)、Nabtesco RV 与 Harmonic Drive 减速器样本，按四级物理架构与基座-腕部柔顺比差异化赋参，并将硬件扭矩包络固定锚定于 `1.0 × 额定负载`。
- 负载采样升级为覆盖 **`[0% - 80%]` 额定负载的 8 档工况**：`[0%, 15%, 30%, 50%, 65%, 80%, 40%(+X偏心), 70%(+YZ复合偏心)]`，质心偏心臂随臂展自适应缩放。
- 引入平滑双曲正切力矩换向空程（Lost Motion）本构方程 $d_j(\tau_j) = \tau_j / k_j + \delta_{\text{lm}, j}\tanh(\tau_j / \tau_{0,j})$，13,000 台实例准静态平衡残差全部 $\le 10^{-10}\text{ rad}$、切线刚度矩阵 100% 正定、四状态 `SE(3)` Shapley 闭合误差 $< 10^{-8}$。

### 3.4 统一任务协议（合并 `Task A / Task B`，`src/ger_v6/data_v6.py` & `metrics_v6.py`）
- 移除旧版为弥补 $R$ 场缺陷而拆分的 `Task A / Task B`，统一为单一的**多源误差分解与位姿误差分布场预测任务**：除评估 `G_t, G_r, E_t, E_r, R_mean_t, R_arrival_t, position_mm, rotation_deg, marginal_nll, joint_nll, cov95` 外，新增模型预测分布与真实物理场参数 $\mathcal{N}(\boldsymbol{\mu}_R(\mathbf{q}), \Sigma_R(\mathbf{q}))$ 之间的**精确解析高斯 KL 散度（`field_kl`）与 2-Wasserstein 距离（`field_w2`）**。
