# 多源机器人位姿误差分解 — V10 独立完整版本（`GER-v10` + `EC-NREML v4-Het`）

本仓库主分支（`main`）为完全剥离历史版本依赖的 **V10 独立完整交付版本**。历史版本（`V0`、`V5.0`、`V5.1`、`V5.2`、`V5.3.2`、`V6`、`V7`、`V8`、`V9`）已全部独立归档至 GitHub 的 `history/<version>` 分支。

---

## 一、项目目录结构（四区清晰分离）

```text
Multi-source_error_decomposition/
├── README.md                               # 本文件（V10 独立总说明）
├── code/                                   # 【代码区】零旧版依赖的 V10 全部源码、配置、脚本与单元测试（含数据集生成代码）
│   ├── configs/
│   │   ├── generation_parameter_protocol.v10.json   # GER-v10 物理参数单一真实来源协议
│   │   ├── split_manifest.v10.json                  # 65 款机械臂 / 13,000 安装实例冻结划分清单
│   │   ├── sync_policy.json                         # V10 载荷与密钥提交门禁策略
│   │   └── assets/                                  # 静态冻结机器人标称运动学与质量元数据（SHA-256 锁定）
│   ├── src/
│   │   ├── core/                           # 底层核心库：数据契约、SE(3) 运动学、18-DoF 柔顺力学、冻结资产目录、9 台真机加载器
│   │   ├── dataset/                        # GER-v10 虚拟数据集生成器、协议校验与严格角色隔离读取器
│   │   ├── io/                             # 三层物理信息隔离架构、解析物理引擎、无量纲诊断量与 5 维架构门禁
│   │   ├── metrics/                        # V10 冻结 10 项虚拟/真机核心指标与 95% 置信度配对显著性检验
│   │   ├── models/                         # 商空间基类、5 条平行神经路线（EC-NREML/SE-PDDEQ/PO-ICNP/PFG-VNP/JS-PNO）与训练器
│   │   ├── baselines/                      # 8 个全球顶刊跨范式 SOTA 基线（4 经典标定 + 4 跨机械臂元学习）
│   │   └── eval/                           # 虚拟集评测与 9 台真机 12 序列评测（含规范化 Plan 1 自然真机 R 评测）
│   ├── scripts/                            # 命令行入口：生成、训练、验证、全量测试、SOTA 对比、提交门禁
│   └── tests/                              # 4 套全链路单元测试（隔离可独立运行）
├── docs/                                   # 【文档区】全部设计规范、实验总报告与过程规划文档
│   ├── 01_实验设计与测评指标体系规划.md
│   ├── 02_虚拟数据集生成方案与参数理论依据.md
│   ├── 03_模型输入输出与物理信息隔离设计规范.md
│   ├── 04_方法总体设计与多路线平行候选模型方案.md
│   ├── reports/
│   │   ├── V10_五路线验证选模与迭代消融报告.md
│   │   ├── V10_全量测试集与真机评测总报告.md
│   │   ├── V10_空间混杂与正交化权衡专题取证报告.md
│   │   ├── V10_全球顶刊SOTA跨路线全流程对比与统计显著性报告.md
│   │   ├── V10_剔除UR10_80点与90置信度显著性补充分析报告.md
│   │   ├── V10_全实验论文级汇总表与逐样本显著性检验总报告.md
│   │   ├── V10_A3_A4靶向消融补充验证报告.md
│   │   └── V10_冠军锚点7模型靶向消融补充验证报告.md
│   └── process/                            # 阶段性实验规划与审计记录
├── results/                                # 【结果区】实验汇总、过程脚本（本地与服务器另含完整权重 .pt、明细 JSON 与运行日志）
│   ├── summaries/                          # GitHub 轻量化追踪的权威实验汇总 JSON
│   ├── process_scripts/                    # 脱敏整理后的实验调度与汇总辅助脚本
│   ├── champion/                           # [服务器 & 本地] 冻结冠军权重（EC-NREML v4-Het M=160）
│   ├── validation_and_ablation/            # [服务器 & 本地] 五路线验证、肘部法、消融与多种子产物
│   ├── formal_test/                        # [服务器 & 本地] Test-ID / Test-OOD 与 9 台真机评测产物
│   ├── forensic_r_study/                   # [服务器 & 本地] 空间混杂取证与三方案验证产物
│   ├── sota_benchmarks/                    # [服务器 & 本地] 8 个顶刊 SOTA 基线权重与评测产物
│   └── logs/                               # [服务器 & 本地] V10 生成、训练与评测运行日志
└── datasets/                               # 【数据集区 — 仅存放在服务器端，本地与 GitHub 不存放】
    ├── virtual/
    │   ├── ger_v10_formal_b4605a65/        # GER-v10 正式虚拟数据集（65 款机械臂 × 200 实例 = 13,000 分片，34 GB）
    │   └── audit/                          # 加密指纹与分片 SHA-256 审计清单（17 MB）
    └── real/
        ├── internal/                       # 4 台内部实测机械臂（UR5、KR210 R2700-2、KR210 R3100、KR240 R3330）
        ├── open_source/                    # 5 台公开实测机械臂（KR300、IPA UR10、Romano KR210、Tsinghua UR5、Alvin UR10、ABB IRB120）
        └── nominal/                        # 标称运动学参数文件（ur5.json、KUKA 官方 ROS .xacro）
```

---

## 二、核心科学成果速览

1. **冠军模型**：`EC-NREML v4-Het (M=160)`（误差对照神经 REML 混合效应反演网络，含异方差偶然不确定性头与 160 组关节谱特征，**302,031** 参数），以物理信息隔离商空间架构实现跨构型、跨负载、跨机械臂的零迁移真机分解与预测。
2. **五路线验证选模与消融**：见 [V10_五路线验证选模与迭代消融报告.md](docs/reports/V10_五路线验证选模与迭代消融报告.md)（`Val-2120` 综合选模得分 `-0.0068`，三视图 `0.2323 / 0.2406 / 0.2522 mm`，稳居五条路线第一）。
3. **全量测试集与 9 台真机 12 序列评测**：见 [V10_全量测试集与真机评测总报告.md](docs/reports/V10_全量测试集与真机评测总报告.md) 与 [V10_空间混杂与正交化权衡专题取证报告.md](docs/reports/V10_空间混杂与正交化权衡专题取证报告.md)。
4. **全球顶刊 8 大 SOTA 跨范式对比（95% 置信度检验）**：见 [V10_全球顶刊SOTA跨路线全流程对比与统计显著性报告.md](docs/reports/V10_全球顶刊SOTA跨路线全流程对比与统计显著性报告.md)（`Test-ID` `full/mq/3d` 位置 RMSE `0.2315 / 0.2398 / 0.2514 mm`、`Test-OOD` `0.2591 / 0.2779 / 0.2967 mm`，`G/E/R` 全维度与 9 台真机总误差全面领先 8 大 SOTA 基线，经配对 t 检验、Wilcoxon 检验、分层 Bootstrap 95% CI 与 Holm-Bonferroni 多重校正均达高度统计显著）。
5. **9 机 / 8 机（剔除 `Ext_UR10_TMAC`）双方案重算与全量逐样本（95% & 90%）显著性检验**：见 [V10_剔除UR10_80点与90置信度显著性补充分析报告.md](docs/reports/V10_剔除UR10_80点与90置信度显著性补充分析报告.md) 与 [V10_全实验论文级汇总表与逐样本显著性检验总报告.md](docs/reports/V10_全实验论文级汇总表与逐样本显著性检验总报告.md)（含全部 19 模型真机 Out-of-Fold 逐样本误差导出与论文级全指标汇总表）。
6. **正式冠军锚点（`M=160 Het`）纯减法消融与 7 模型只读靶向验证**：见 [V10_A3_A4靶向消融补充验证报告.md](docs/reports/V10_A3_A4靶向消融补充验证报告.md) 与 [V10_冠军锚点7模型靶向消融补充验证报告.md](docs/reports/V10_冠军锚点7模型靶向消融补充验证报告.md)（涵盖 8 机四频带正交探针、8 机原生实验一/二与 240 实例未见拓扑 `C0/C1/C2` 压力测试）。

---

## 三、快速复现与自检命令

所有命令均以仓库根目录为工作目录，将 `code/` 设为 `PYTHONPATH`：

```bash
# 1. 运行全部 4 套零旧版依赖单元测试（无需数据集）
PYTHONPATH=code python code/tests/test_v10_io_isolation.py
PYTHONPATH=code python code/tests/test_v10_models_contracts.py
PYTHONPATH=code python code/tests/test_v10_sota_baselines.py
PYTHONPATH=code python code/tests/test_v10_pipeline.py

# 2. 重新生成 GER-v10 虚拟数据集（服务器端示例，先激活 genshin 环境）
PYTHONPATH=code python code/scripts/run_generate_v10.py \
    --output datasets/virtual/ger_v10_formal_b4605a65 \
    --report-dir datasets/virtual/audit \
    --workers 16 --require-gate-pass

# 3. 启用本地 Git 提交门禁钩子
git config core.hooksPath .githooks
```

---

## 四、GitHub 分支规范

- **`main`**：当前零旧版依赖、全量通过验收的 **V10 独立正式稳定版本**。
- **`history/v0`、`history/v5.0`、`history/v5.1`、`history/v5.2`、`history/v5.3.2`、`history/v6`、`history/v7`、`history/v8`、`history/v9`、`history/v10`**：按里程碑完整封存的历史版本只读归档分支（永不删除）。
- **`develop`**：下一代独立开发分支（`V11`）。
