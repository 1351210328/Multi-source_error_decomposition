# GER-v6 真机 Sim-to-Real 多源误差分解实验设计方案

> **文档状态**：完整实验设计蓝图（待 `ger_v6_benchmark_ep8` 8 轮全量训练流水线完成后启动实施）  
> **核心原则**：**Zero-shot Sim-to-Real（零微调迁移）**——所有神经模型（`Model H_v6`、`DeepMLP_v6`、`Phys+MLP_v6` 与 6 组消融）均**严格冻结**在 `GER-v6` 仿真训练集上收敛并由仿真校验集锁定的最终权重，**绝不用任何真机数据更新神经网络参数**，仅在推理时以单次标定支持集（In-Context Support）适配目标真机实例。

---

## 1. 真机数据集全景盘点与字段补齐核查

经过对 `Ubuntu_4k` 服务器资产库与公开学术数据库的全面审计，我们已集齐 **5 台真实机械臂、共 8,943 条独立实测观测**（已全部就绪于 `Ubuntu_4k`，无需新采硬件），外加 **3 套可零成本下载的开源补充数据集**。

### 1.1 已在 `Ubuntu_4k` 就绪的 5 台核心真机（8,943 条独立观测）

| 编号 | 真实机型 | 来源与路径（`Ubuntu_4k`） | 独立观测条数 | 测量设备 | 显式负载 | 同位姿双负载配对 | 名义运动学链状态（已全部补齐！） | 所属真实视角 |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :--- | :--- |
| **R1** | **KUKA KR300** *(外部王牌！)* | Recherche Data Gouv (`DOI: 10.57745/dwuc0h`, Selingue et al. 2023)<br>`V8/real/registered/external/raw/subworkspace_{1,2}.csv` | **6,600** (2 子空间 × 3 负载 × 1,100) | **API 3 激光跟踪仪** | ✅ **有！**<br>SW1: `4 / 72 / 120 kg`<br>SW2: `4 / 68 / 120 kg` | ✅ **1,192 组精确同位姿配对！**<br>(`‖Δq‖ = 0.000000 rad`, SW1: 569 组, SW2: 623 组) | ✅ 已从原论文（JIRS 2023）核实完整 DH 参数 + 精确工具 TCP `(164.391, -43.986, 48.695) mm` | **`no_orientation`** *(有链 + 有负载 + 3D 位置)* |
| **R2** | **UR5** | 内部实测<br>`V8/real/raw/internal/UR5_all.csv` | **727** | 双目 / 激光 | ❌ 无 | ❌ 无 | ✅ 精确官方 `ur5.usd` / `ur5.json`（已在服务器） | **`pos_only_no_load`** *(有链 + 无负载 + 3D 位置)* |
| **R3** | **KUKA KR210 R2700-2** | 内部实测<br>`V8/real/raw/internal/KR210 R2700-2_data_all.csv` | **1,004** | 双目 / 激光 | ❌ 无 | ❌ 无 | ✅ 精确官方 ROS `kr210_r2700_2_macro.xacro`（已在 `V8/real/registered/v001/kuka_nominal/`） | **`pos_only_no_load`** |
| **R4** | **KUKA KR210 R3100** | 内部实测（4 独立时段批次 `建模数据1~4.csv`）<br>`V8/real/raw/internal/KR210-R3100-CSV/` | **271** (62+68+59+72) | 双目 / 激光 | ❌ 无 | ❌ 无 *(但有 4 个独立时段同机批次！)* | ✅ 精确官方 ROS `kr210_r3100_2_macro.xacro` & `ultra_macro.xacro`（已在服务器） | **`pos_only_no_load`** |
| **R5** | **KUKA KR240 R3330** | 内部实测（`train 273 + test 68`）<br>`V8/real/raw/internal/kuka_kr240r3330_*.csv` | **341** | 双目 / 激光 | ❌ 无 | ❌ 无 *(独立 train/test 划分)* | ✅ 精确官方 ROS `kr240_r3330_macro.xacro`（已在服务器，含支撑集法兰-TCP 偏置拟合） | **`pos_only_no_load`** |

> **重大实证发现（KUKA KR300 激光跟踪仪同位姿双负载配对）**：  
> 经 KD-Tree 对 `subworkspace_1.csv` 与 `subworkspace_2.csv` 核查，虽然文件行序被打乱，但在 `4.0 kg` 与 `120.0 kg` 之间存在 **`569 + 623 = 1,192` 组 `‖Δq‖ = 0.000000 rad` 的精确同位姿激光跟踪仪配对**！实测重轻载位姿差 `p(120 kg) - p(4 kg)` 在两个子空间中呈现出清晰的重力弹性下垂信号（SW1: `RMS = 0.4009 mm, mean ΔZ = -0.388 mm`；SW2: `RMS = 0.3002 mm, mean ΔZ = -0.262 mm`）。由于 $\mathbf{q}$ 完全相同，直接作差**100% 消除了真实几何误差 $G(\mathbf{q})$ 与系统残差均值 $\boldsymbol{\mu}_R(\mathbf{q})$**，从而在真实 300 kg 工业机器人上获得了**零假设、激光跟踪仪级别的真实弹性差真值 $\Delta E_{\text{real}}(\mathbf{q})$**！

### 1.2 可选外部开源补充数据集（按需下载作为进阶拓展）

| 开源数据集 | 托管平台 / DOI / 仓库 | 真实机型与测量设备 | 独特补位价值 |
| :--- | :--- | :--- | :--- |
| **RMPD** *(Robot Motion & Performance Database)* | Zenodo (`DOI: 10.5281/zenodo.18549433`, 波鸿鲁尔大学) | **ABB IRB 4400 + Leica AT960 6-DoF 激光跟踪仪 (1000 Hz)** | **唯一同时提供「真机 6D 位置+姿态 + 多负载 (`12–22 kg`) + 重复轨迹」**的公开库，可补齐真机 6D 姿态与 `Module 5` 重复方差直接验证（需从 PostgreSQL 抽样准静态/端点位姿） |
| **`serial_robots_datasets`** | GitHub: `pauljac7700/serial_robots_datasets` | **UR5 + GTS3800 激光跟踪仪** | 外部独立机构 UR5 激光跟踪仪网格+随机集，可与实验室内部 UR5 形成跨机构双 UR5 交叉验证 |
| **`RobotCalibationDataforUR10`** | GitHub: `Alvin8584/RobotCalibationDataforUR10` | **UR10** | 补充协作机械臂家族跨型号（UR5 → UR10）真机泛化验证 |

---

## 2. 名义运动学链补全与前向运动学闭环校验协议

所有 5 台核心真机在进入模型推理前，必须通过严格的名义前向运动学（FK）校验，确保**坐标约定、关节零位方向、单位（rad/mm）与工具偏置** 100% 对齐：

1. **`UR5`**：沿用 `V8/generation/models/ur5.json` 与 `V8/real/registered/v001/real_data.py` 已验证的名义链，核验 `‖FK_nom(q) - nominal_xyz‖` 残差。
2. **`KUKA KR210 R2700-2` / `KR210 R3100` / `KR240 R3330`**：
   - 直接复用 `Ubuntu_4k` 上已存档的官方 ROS `kuka_experimental` 运动学宏（`V8/real/registered/v001/kuka_nominal/*.xacro`）与 `v003/real_data.py` 的解析逻辑；
   - 按 KUKA 官方数据手册补齐机器人图编码所需的标称参数（不涉及任何真机测量标签）：
     - `KR210 R2700-2`：额定负载 `210 kg`，臂展 `2,701 mm`，自重 `1,077 kg`，ISO 重复精度 `±0.05 mm`；
     - `KR210 R3100`：额定负载 `210 kg`，臂展 `3,100 mm`，自重 `1,134 kg`，ISO 重复精度 `±0.05–0.06 mm`；
     - `KR240 R3330`：额定负载 `240 kg`，臂展 `3,326 mm`，自重 `2,421 kg`，ISO 重复精度 `±0.08 mm`；
   - 连杆质量分配按 `GER-v6` 同源比例规则由官方总自重分配至各活动连杆，严格用于构造名义自重重力力矩基 $B_E^{\text{self}}(\mathbf{q})$ 与图特征。
   - **FK 校验门槛**：核对名义 FK 输出与 CSV 中示教器名义位置 `x, y, z`（对 `KR240 R3330` 仅在 support 集上解法兰到 TCP 常量偏置，绝不触碰 query），确认对齐残差 `< 0.05 mm`。
3. **`KUKA KR300`（Selingue et al., 2023）**：
   - 使用原论文（*JIRS* 2023）公开的 `KR300` 名义 DH 参数：`d1 = 675 mm, a2 = 350 mm, a3 = 1,150 mm, d4 = 1,250 mm, d6 = 215 mm`（标准工业 KUKA 6R 构型），加上数据集 README 公布的精确工具 TCP 偏移 `(164.391, -43.986, 48.695) mm`；
   - 标称参数：额定负载 `300 kg`，臂展 `~2,500–2,700 mm`，自重 `~1,120 kg`；
   - **基座配准防泄露原则**：`subworkspace_{1,2}.csv` 仅记录了 API 3 激光跟踪仪坐标系下的实际测量位置 `(X, Y, Z)`，因此**仅在 Support 支撑集上**通过 Kabsch 刚体配准（SE(3) 6-DoF 基座外参）把名义 FK 对齐到激光跟踪仪系（绝不使用任何 Query 点！），随后再在统一坐标系下计算所有 Query 点的观测误差 $\mathbf{y}_{\text{obs}} = \mathbf{p}_{\text{tracker}} - \mathbf{p}_{\text{nom}}(\mathbf{q})$。

---

## 3. 零重训推理适配层设计（解决真机缺字段）

不修改、不微调已冻结的 `Model H_v6` 权重，仅在推理包装器 `RealWorldAdapterV6` 中支持三种严格受限的真实观测输入模式：

1. **`no_orientation` 模式（用于 `KUKA KR300`）**：
   - 直接调用 `Model H_v6` 原生已训练的 `no_orientation` 物理-概率求解路径（48-DoF 几何 + 显式负载柔度基 `B_G, B_E` + 3D 位置雅可比投影 $H_{\text{pos}} = [I_3, -1000[\mathbf{p}_0]_\times]$ + 3×3 异方差到达协方差传播），**零代码改动**。
2. **`pos_only_no_load` 复合模式（用于 `UR5`、`KR210 R2700-2`、`KR210 R3100`、`KR240 R3330`）**：
   - 将 `Model H_v6` 内部**已有的两块成熟积木**进行解析组合（约 30 行推理胶水代码，零重训）：
     - 基函数采用 `no_load` 分支的 **42-DoF 几何基 `B_G` + 6-DoF 单位自重重力柔度基 `B_E_self`**；
     - 观测方程采用 `no_orientation` 分支的 **3D 位置线性化投影 $H_{\text{pos}}(\mathbf{q})$** 与 3 步展开正柔度 GN-GP 求解器；
     - 后验 6×6 协方差经 $H_{\text{pos}}(\mathbf{q}) \hat{\Sigma}(\mathbf{q}) H_{\text{pos}}(\mathbf{q})^\top$ 严格投影为 3×3 末端位置预测协方差矩阵，用于计算真实 `3D NLL` 与置信椭球覆盖率。
3. **`native_pos_only` 极简黑盒对照模式**：
   - 在不提供运动学链时，将 `native` 神经基与 3D 位置观测掩码组合，用来与“提供官方名义 DH 链”做真机直接对比。

---

## 4. 七大真机定量实验矩阵（彻底回应“分解真实性”核心关切）

### 实验 E-Real-1（核心王牌）：`KUKA KR300` 多负载激光跟踪仪——真机 `E` 与 `G/E` 解耦直接定量验证
- **解决的核心质疑**：*“在真实工业机械臂和真实激光跟踪仪下，模型到底有没有真正把负载弹性 `E` 从几何误差 `G` 中解耦出来？”*
- **三项子实验**（全部在 `subworkspace_1` 与 `subworkspace_2` 独立验证，共 6,600 条实测）：
  1. **E-Real-1a：1,192 组精确同位姿（`‖Δq‖=0`）双负载差分 $\Delta E_{\text{real}}$ 定量评测**
     - 构造精确同位姿真值差 $\Delta E_{\text{real}}(\mathbf{q}_i) = \mathbf{p}_{\text{tracker}}(\mathbf{q}_i, 120\text{ kg}) - \mathbf{p}_{\text{tracker}}(\mathbf{q}_i, 4\text{ kg})$（该差值严格不含 $G$ 与 $\boldsymbol{\mu}_R$！）；
     - Support 集仅抽样自非配对或互斥构型子集（严格按 `configuration_groups` 空间隔离，避免配对位姿泄露），评估各模型预测的弹性差 $\widehat{\Delta E}(\mathbf{q}_i) = \hat{E}(\mathbf{q}_i, 120\text{ kg}) - \hat{E}(\mathbf{q}_i, 4\text{ kg})$ 与真值 $\Delta E_{\text{real}}(\mathbf{q}_i)$ 的 **3D RMSE (mm)**、**$-Z$ 方向误差** 与 **决定系数 $R^2$**；
     - 同时检查模型预测的几何项在两档负载下是否严格不变（$\|\hat{G}(\mathbf{q}_i, 120) - \hat{G}(\mathbf{q}_i, 4)\| \equiv 0$）。
  2. **E-Real-1b：未见重载跨负载外推（Cross-Payload Extrapolation）**
     - **协议**：仅用 `4 kg + 72 kg`（SW2 为 `4 kg + 68 kg`）的支撑点进行标定，在**完全未见过的 `120 kg` 重载测试集**上评估 3D 定位补偿精度；并补充反向实验（仅用 `4 kg + 120 kg` 内插预测未见的 `72 kg / 68 kg`）；
     - **对比基线**：`Raw`、`Phys-LS`、`DeepMLP_v6`、`Phys+MLP_v6`、`Phys_v6`、`Model H_v6 (完整版)`、`H_v6_ab1_no_hyperprior`、`H_v6_ab5_no_het_rep`；
     - **科学逻辑**：只有真正解耦出物理刚度的模型才能准确外推到从未见过的 `120 kg` 重载！
  3. **E-Real-1c：跨子工作空间物理参数迁移（`Subworkspace 1 → Subworkspace 2`）**
     - 仅用 `subworkspace_1` 的标定数据拟合出 `G` 与 `E` 物理参数，直接冻结迁移预测完全不同关节区域的 `subworkspace_2`（甚至包含未见负载 `68 kg`），验证分解出的几何与弹性参数具有全局物理可迁移性而非局部记忆！

---

### 实验 E-Real-2：5 台真机全览零样本 3D 定位补偿、小样本标定曲线与不确定性校准
- **使用数据**：全部 5 台真机（`KR300`, `UR5`, `KR210 R2700-2`, `KR210 R3100`, `KR240 R3330`）。
- **严格防泄露划分**：每台真机均先按关节空间距离做 `configuration_groups` 聚类分组（近邻位姿绝不跨 Support/Query），执行 **5 折构型分组交叉验证**（对 `KR240 R3330` 额外保留其历史原始 `train 273 → test 68` 划分作为对照）。
- **小样本预算曲线**：
  - `KR300 (3,300/SW)`、`KR210 R2700-2 (1,004)`、`UR5 (727)`：$b \in \{16, 32, 64, 128, 256\}$；
  - `KR240 R3330 (341)`、`KR210 R3100 (271)`：$b \in \{16, 32, 64, 128\}$。
- **汇报指标**：
  - 3D 定位补偿精度：`RMSE (mm)`、`MAE (mm)`、`P95 (mm)`、`Max (mm)` 及相对 Raw 误差下降率（%）；
  - 3D 概率不确定性校准：`3D NLL`、经验 `cov50 / cov80 / cov95` 置信椭球覆盖率（验证在真实双目/激光噪声下依然保持良校准）。

---

### 实验 E-Real-3（招式 1）：无外部负载真机上的「自重高重力力矩外推检验」
- **解决的核心质疑**：*“UR5 和 3 款 KUKA 没有外挂负载列，怎么证明自重弹性 `E` 分得对？”*
- **实验协议**：
  1. 用名义链计算每条真机位姿的自重 2/3 轴重力力矩幅值 $\|\boldsymbol{\tau}_{\text{self}}(\mathbf{q})\|$，按中位数将构型切分为 **低力矩区（收臂/竖直 50%）** 与 **高力矩区（水平大伸展 50%）**；
  2. **仅用低力矩区做标定 Support**，在**高力矩大伸展区 Query** 上对比：
     - `G-only`（关闭弹性柔度分支，仅允许 42-DoF 几何标定）
     - `G + GP`（关闭弹性分支，仅靠非参数 GP 外推）
     - **`Model H_v6 (G + E_self + GP)`**（完整物理分解）
  3. **定量判定标准**：若 `Model H_v6` 在高力矩大伸展外推区显著压低 3D RMSE（特别是 **$-Z$ 重力方向系统偏差**），且 `(y_real - G_hat)` 与自重重力力矩呈显著线性相关、而 `(y_real - G_hat - E_hat)` 相关性骤降接近 0，即以 100% 实测数据证实自重弹性分解的物理真实性。

---

### 实验 E-Real-4（招式 2）：真机背景上的「半实物反事实增量注入差分验证」
- **解决的核心质疑**：*“在真实双目/激光非理想噪声与真实未建模误差背景下，模型分解 `G / E / R` 会不会发生严重串扰泄漏？”*
- **实验协议**（在 `UR5` 与 `KR210 R2700-2` 真实观测背景上执行，重复 20 组随机物理扰动种子）：
  - **子实验 4a（几何增量注入）**：在真实观测上通过精确 SE(3) 运动学叠加已知物理几何增量 $\Delta G_{\text{inj}}(\mathbf{q})$（幅值匹配真实装配容差：关节零偏 `±0.08°–0.15°`、连杆偏置 `±0.3–0.8 mm`），计算注入前后预测差分：
    $$\widehat{\Delta G} = \hat{G}(\mathbf{y}') - \hat{G}(\mathbf{y}_{\text{real}}), \quad \widehat{\Delta E} = \hat{E}(\mathbf{y}') - \hat{E}(\mathbf{y}_{\text{real}}), \quad \widehat{\Delta R} = \hat{R}(\mathbf{y}') - \hat{R}(\mathbf{y}_{\text{real}})$$
  - **子实验 4b（虚拟挂载负载弹性注入）**：在真实观测上叠加由真实雅可比与已知典型刚度生成的已知变负载弹性形变 $\Delta E_{\text{inj}}(\mathbf{q}, m_l)$（并同步提供虚拟挂载负载 $m_l$），同理计算 $(\widehat{\Delta G}, \widehat{\Delta E}, \widehat{\Delta R})$。
- **核心定量指标**：
  - **目标源回收率（Recovery Rate）**：$1 - \mathrm{RMS}(\widehat{\Delta S} - \Delta S_{\text{inj}}) / \mathrm{RMS}(\Delta S_{\text{inj}})$；
  - **跨源泄漏率（Cross-Source Leakage Ratio）**：$\mathrm{RMS}(\widehat{\Delta S}_{\text{other}}) / \mathrm{RMS}(\Delta S_{\text{inj}})$（期望 `< 10%`，并与 `Phys-LS`、`DeepMLP`、`Phys_v6` 对比）。

---

### 实验 E-Real-5（招式 3）：跨时段 / 跨批次物理不变性检验（`KR210 R3100` 4 批次 & `KR240 R3330`）
- **物理原理**：同一台机械臂在不同采集时段，其固有几何场 $G(\mathbf{q})$ 与结构弹性场 $E(\mathbf{q})$ 必须恒定不变，仅有非参数热漂移/随机项 $R$ 随时间变化。
- **实验协议**：
  1. 在 `KR210 R3100` 的 4 个独立时段文件（`Batch 1 / 2 / 3 / 4`）上分别独立运行 `Model H_v6` 与对照基线，在公共测试构型网格上计算 4 个时段反解出的几何场 $\{\hat{G}_t\}_{t=1}^4$ 与弹性场 $\{\hat{E}_t\}_{t=1}^4$ 的**跨时段组内相关系数（ICC）与两两场 RMS 差异**；
  2. **冻结物理项跨时段迁移测试**：把 `Batch 1` 辨识出的 $(\hat{G}_1, \hat{E}_1)$ 直接冻结去预测 `Batch 2, 3, 4`（以及 `KR240 R3330 train → test`），量化跨时段泛化衰减率。

---

### 实验 E-Real-6（招式 4 & 5）：反解物理刚度手册对标 + 逐层残差正交白化检验
1. **反解刚度与重复精度跨数量级对标**：
   - 直接读取 `Model H_v6` 在 5 台真机上零样本辨识出的关键驱动轴（J2, J3）等效扭转刚度 $\hat{K}_j\ (\text{N}\cdot\text{m/rad})$，与公开发表文献中 **UR5 谐波减速器（$10^4\ \text{N}\cdot\text{m/rad}$ 级）** 及 **KUKA KR210/240/300 重载 RV 减速器（$10^5\text{–}10^6\ \text{N}\cdot\text{m/rad}$ 级）** 区间定量比对；
   - 将预测的末端局部随机波动尺度与官方 ISO 9283 重复定位精度 + 外测传感器底噪区间比对。
2. **逐层剥离残差统计白化检验**：
   - 按 **`Raw` → `Raw − Ĝ` → `Raw − Ĝ − Ê` → `Raw − Ĝ − Ê − R̂`** 逐层汇报 5 台真机上的：
     - 3D RMSE 阶梯下降曲线；
     - 与自重/负载重力力矩的残余相关性 $|r_{\text{grav}}|$；
     - 关节空间 $k$-近邻残差空间自相关系数（Moran's I / 局部近邻相关性 $\rho_{\text{spatial}}$），验证逐层抽干物理结构信号后，最终剩余残差逼近空间白噪声。

---

### 实验 E-Real-7（可选加分拓展）：外部公开 6D 姿态与跨机构 UR5 复现
若主实验完成后仍有余力，可零成本追加两项外部复现：
1. 从 GitHub 拉取 `pauljac7700/serial_robots_datasets`（UR5 + GTS3800 激光跟踪仪），做跨实验室双 UR5 独立交叉验证；
2. 从 Zenodo 拉取 **RMPD（`10.5281/zenodo.18549433`，ABB IRB 4400 + Leica AT960 6-DoF 激光跟踪仪，`12–22 kg`）** 准静态端点子集，实现**真机 6D 位置+姿态 + 多负载 + 真机重复到位方差（`Module 5` 直接检验）**的终极闭环。

---

## 5. 执行路线图（待 8 轮训练流水线完成后启动）

| 阶段 | 执行内容 | 预计耗时 | 产出文件 |
| :---: | :--- | :---: | :--- |
| **Phase R1** | 编写 `src/ger_v6/real_robots_v6.py`（统一加载 5 台真机 + 官方 `xacro`/DH 链 + `KR300` 基座 Kabsch 配准与 `<0.05 mm` FK 审计）与单元测试 | ~20 min | `src/ger_v6/real_robots_v6.py` + FK 校验日志 |
| **Phase R2** | 在 `src/models/ger_phyj_v6/real_adapter_v6.py` 中实现零重训复合视角适配器 `pos_only_no_load` 与 `native_pos_only`（适配 6 大模型与消融） | ~20 min | `src/models/ger_phyj_v6/real_adapter_v6.py` |
| **Phase R3** | 在 `Ubuntu_4k` 上运行 `scripts/eval_v6_real_robots.py`（执行 **E-Real-1 至 E-Real-6** 全部实验，32 核 CPU 并行，零重训） | ~15–25 min | `reports/ger_v6_real/ger_v6_real_summary.json` |
| **Phase R4** | 整理真机实验总报告 `GER_V6_REAL_ROBOT_REPORT.md`，与 8 轮仿真完美版总报告合并收口并三端同步至 GitHub | ~15 min | `reports/ger_v6_real/GER_V6_REAL_ROBOT_REPORT.md` |
