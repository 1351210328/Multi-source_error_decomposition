# `src/ger_v9`：`GER-v9-Realistic` 纯物理因果数据集生成、任务适配与评测指标模块

本模块实现了 `GER-v9-Realistic`（13,000 台机械臂安装实例，覆盖 65 款六轴工业/协作机械臂）的数据生成协议、混合重载标定任务构造以及聚焦核心物理矛盾的评测指标体系。

## 模块文件职责

- [protocol_and_generator.py](protocol_and_generator.py)：
  - 纯物理因果多源误差生成器（`CausalRFieldV9` 与 `perturb_chain_with_gravity_mastering_v9`）。
  - 彻底废除了将系统残差场 $R_{\text{sys}}^*$ 人工投影到模型线性基补空间的循环真值做法，真实建模地球重力场下的出厂/现场调零耦合（Gravity Zero-Mastering）以及 `[0.35x, 4.20x]` 对数均匀基座/法兰外参配准扰动。
  - 读取配置文件 [generation_parameter_protocol.v9.json](../../configs/generation_parameter_protocol.v9.json)，支持多进程确定性生成与 13,000 分片完整性审计。
- [data_v9.py](data_v9.py)：
  - 标准多视角标定任务加载器（聚焦三类真实工业可观测视角：`full` 六自由度带负载、`no_orientation` 三维激光跟踪仪带负载、`no_load` 未知负载）。
  - 实现符合工业现场规律的**混合重载标定任务构造器**（`build_hybrid_heavy_calibration_episode`）：以快速空载/轻载扫掠点作为几何与残差底座，结合少量 `K = 4, 8, 16, 32` 个目标重载实测点预测全工作空间目标重载位姿误差。
- [metrics_v9.py](metrics_v9.py)：
  - 核心实用评测指标（`score_episode_v9`）：总位姿补偿误差（`pos_rmse_mm`、`rot_rmse_deg`、`pos_p95_mm`）、分量分解误差与实例内方差解释率（`G_pos_mm / G_r2_inst`、`E_pos_mm / E_r2_inst`、`R_pos_mm / R_r2_inst`）、预测分布校准度（`joint6d_nll`、`cov95_pose6d`、`cov95_pos3d`）及内禀到位重复性分离指标（`rep_std_ratio`、`het_spearman_rho`）。
  - 三类真实链路视角等权验证集选模准则（`compute_validation_selection_score_v9`）。

配套物理融合神经网络实现详见 [../models/phynet_v9/README.md](../models/phynet_v9/README.md)，完整实验结果见 [PHYNET_V9_REALISTIC_FINAL_REPORT.md](../../reports/phynet_v9/PHYNET_V9_REALISTIC_FINAL_REPORT.md)。
