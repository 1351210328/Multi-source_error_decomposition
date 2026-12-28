# 多源误差分解（Multi-source Error Decomposition）—— V11 独立开发版本

本分支（`develop`）为 **V11 独立开发版本**，完全独立于已封存的历史稳定版本 `V10`（封存于 `main` 与 `history/v10`），零跨版本代码引用。

## 1. V11 核心重构要点

1. **彻底消除虚拟集与模型的核同源嫌疑（防循环论证）**：
   - `GER-v11` 虚拟数据集生成器彻底移除全部 Matérn 族核函数与纯平稳 1x/2x 正弦波；
   - 采用 **模式 A（4×4 = 16 类物理异构非刚体残差族）**：4 类纯非 Matérn 空间族（非均匀三次 B 样条 `S1`、紧支 Wendland $C^2$ 径向基 `S2`、Chebyshev 臂展扭曲多项式 `S3`、低正则 $C^1$ 二次 B 样条 + 折页摩擦 `S4`，均叠加 12% 笛卡尔 3D 三次 B 样条微畸变）× 4 类 1x–4x 非正弦/非平稳周期波族（包络谐波 `W1`、不对称齿形波 `W2`、削顶齿隙波 `W3`、邻轴 AM-FM 波 `W4`）；
   - 新增 **保方差静态多向逼近背隙迟滞**（Rademacher 逼近方向 + 低力矩死区增强，与 `obs_q_rad` 同源共享）与 **70% 全工作空间 / 30% 受限车间作业单元子空间采样**；
   - 严格保持 65 款代表机型全部 **21 项真实机器人同口径尺度对齐门禁** + **7 项 V11 非循环与异构性新门禁**。
2. **精简纯净化模型层**：
   - 仅保留核心主模型 `EC-NREML` 与 8 个外部对比基准（`S1–S8`），移除四条历史已淘汰平行路线。
3. **消融体系保留并显式标注存疑项**：
   - 保留 `A1–A6` 单因素消融开关与启动脚本，并将 **`A3`（多粗糙度核 + 3x/4x 谐波）与 `A4`（DKL 非线性形变分支）显式标注为 `【存疑】`**，待在 `GER-v11` 上重训验证后再做最终取舍。

## 2. 目录结构

- `code/`：V11 零旧版依赖源码、配置、静态资产、命令行脚本与 6 套自动化单元测试；
- `docs/`：V11 全中文设计规范文档与 `GER-v11` 生产审计报告；
- `results/summaries/`：轻量级 JSON 统计与生产审计摘要；
- `results/process_scripts/`：V11 消融与实验启动脚本（不含重体积权重与分片数据）。

## 3. 快速验证命令（服务器端 `genshin` 环境）

```bash
conda activate genshin
export TMPDIR=/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/process_files/tmp
cd /mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/v11

python code/tests/test_v11_zero_v10_reference.py
python code/tests/test_v11_noncircular_physics.py
python code/tests/test_v11_io_isolation.py
python code/tests/test_v11_models_contracts.py
python code/tests/test_v11_sota_baselines.py
python code/tests/test_v11_pipeline.py
```
