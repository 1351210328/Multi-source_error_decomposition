# 多源误差分解（Multi-source Error Decomposition）— V12 独立开发版

本目录为项目当前最新活跃开发版本 **`V12`**（面向真机分布重构、双真机视图自适应软门控、零损全栈 GPU 并行重构与多种子完备实验），与历史封存版本 `V10`/`V11`（见 GitHub `main` 及 `history/v0`–`history/v11` 只读归档分支）保持 100% 代码与数据零依赖隔离。

## 一、V12 核心架构与实验设计总览

1. **双真机视图瘦身与自适应软门控（`EC-NREML-V12`）**：
   - 彻底移除无真机场景的 `full` 双编码器分支，聚焦工业激光跟踪仪双视图 **`pose6d` (50%) + `pos3d` (50%)**；
   - 升级 **12 维严格 0-齐次 + Zone-1 平移不变真机痛点听诊器 (`steth_12`)** + **6D/3D 视图解耦超参头** + **逐轴逐频带显式 Sigmoid 门控** + **宽底限低 SNR 软退化**。
2. **零断层零浪费 `GER-v12` 异构仿真基准（13,000 台独立安装）**：
   - 全参数连续无缝覆盖（跨度 `[0.12, 0.90]`、5 档负载上限、连续 SNR 与底噪 `≤ 0.35 mm` 硬约束、精确零点+连续 1×–4× 齿形谐波）；
   - **精准 `512` 唯一支撑构型零浪费**（原生兼容 `512` 互不相同构型与 `2–3` 次重复到达）+ 同工作空间分层交错切分查询集（`128 / 256 / 384`），通过 **41/41 项 Gate 1 强审计门禁**。
3. **五支柱零数值妥协 GPU 并行重构**：
   - `10×pose6d + 10×pos3d` 双微批均衡优化步 + 严格零贡献掩码填充 (`w_obs = 0`)；
   - 纯 PyTorch FP64 批量 `24×24` 活跃集牛顿 NNLS-QP（`< 1e-10` vs SciPy，零 CPU 同步）；
   - 稳健混合精度 H2（前端 IEEE-754 FP32 关闭 TF32 + 模块 4 求解器全 FP64）+ 纯 FP64 评测审计模式（5 契约 `< 1e-11`）；
   - 无压缩 FP64 静态物理 `tensor_cache` + 多卡多路弹性调度器 (`v12_gpu_scheduler.py`)。
4. **双仓物理隔离多种子实验矩阵（全局显式 `721`, `721*2`, `721*3` 种子契约）**：
   - 主模型 `EC-NREML-V12` × 3 种子；
   - 发表主消融 `results/ablation_system/`：五大模块全景 **`B1`–`B9`** × 3 种子；
   - 内部研究专用 `results/internal_ablation_research/`：老版模块 3 细粒度 **`I1`–`I3`** + 数据分布对照 **`D1`** × 3 种子；
   - 8 大外部 SOTA `results/sota_comparison/`：**`S1`–`S8`** 多种子对比 + 10,000 次配对 Bootstrap (`721*10`) Holm–Bonferroni 90%/95%/99% 显著性检验。

## 二、目录结构

- `code/configs/`：`generation_parameter_protocol.v12.json`、`split_manifest.v12.json`、`sync_policy.json` 与资产快照；
- `code/src/core/`：运动学、几何、18-DoF 非线性 VJM、非圆周齿形/迟滞/样条残差引擎与 9 台真机加载器；
- `code/src/dataset/`：`GER-v12` 协议、41 项门禁生成器、角色隔离读取器与无压缩 FP64 静态物理张量缓存器；
- `code/src/io/`：双视图强校验契约、解析物理引擎、12D 听诊器诊断与 5 项对称契约验收套件；
- `code/src/metrics/`：V12 指标、50/50 双视图选模评分与 10,000 次配对 Bootstrap Holm–Bonferroni 显著性检验；
- `code/src/models/`：纯 GPU QP、批维商空间底座、`EC-NREML-V12`、双仓注册表与双微批 GPU 训练器；
- `code/src/baselines/`：单机 S1–S4 与原生批维 GPU S5–S8 八大外部 SOTA 基线；
- `code/src/eval/`：纯 FP64 虚拟三维分层评估与 8/9 真机 Exp1/Exp2（协议 A 天然 R）评估引擎；
- `code/scripts/`：数据生成、缓存编译、训练、评估、经典 SOTA、客观排名汇总与弹性 GPU 调度脚本；
- `code/tests/`：Gate 0 零旧版依赖、非循环物理、5 项对称契约与 GPU 数值一致性/加速比门禁套件；
- `docs/`：完整中文设计蓝图与各阶段实验报告。
