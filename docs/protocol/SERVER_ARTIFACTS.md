# 服务器完整数据与历史产物导航

本地和 GitHub 保留源码、配置、说明与关键统计；完整原始数据、NPZ 分片、仿真输出和训练检查点留在服务器。本文保留旧 README 所引用的相对路径，避免将数据文件重新加入 Git。

## 统一目录映射

> **2026-12-16 统一存储迁移更新**：为彻底释放服务器主存储磁盘空间，本项目的全部内容（代码发布 `code/`、配置 `configs/`、日志 `logs/`、清单 `manifests/`、报告 `reports/`、备份 `backups/`、数据集 `datasets/` 与实验产物 `experiments/`）已完整无损迁移并统一归口至 **`/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition`**。严禁再向 `/home/ubuntu/` 主存储磁盘写入任何项目内容；原路径 `/home/ubuntu/robot_research/Multi-source_error_decomposition` 与 `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition` 仅保留指向新统一根目录的兼容软链接。

| 内容 | 统一服务器入口 | 原始来源与保留方式 |
|---|---|---|
| 项目唯一统一根 | `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition` | 统一承载全部代码发布、运行管理、数据集与实验产物（原 `/home/ubuntu/robot_research/Multi-source_error_decomposition` 保留兼容软链接） |
| 历史 Git 完整快照 | `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/backups/github_f2c830ca6b564647d61bcfa539b00f1f8ccd0a29` | 基准 `f2c830ca6b564647d61bcfa539b00f1f8ccd0a29` 的整树备份；下方相对路径均解析至此统一根下对应备份目录 |
| 原始真实数据 | `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/raw/legacy` | 链接至 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/V8/real/raw` |
| V8 剩余历史材料 | `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/experiments/legacy_V8` | 链接至 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/V8`。独立仿真数据、训练目录及运行日志已清理；共享实测输入仍通过上方入口提供。 |
| V9 独立运行副本 | 原 `experiments/legacy_V9` | 原运行目录和该链接已清理。下方 V9 记录描述整理时的路径，供核对历史快照。 |
| 早期历史兼容入口 | `/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition` | 已完整迁移至 `/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition`，原路径保留兼容软链接 |

这些是服务器路径，不是本地下载入口。通过本机 OpenSSH 的 `Ubuntu_4k` 别名访问；不要把服务器数据目录加入 Git，不使用删除型同步。完整快照清单与迁移核验见 [三端文件清单目录](../../manifests/20261202_sync/)。

## 历史引用缺口的处理

部分 README 在本轮整理前已引用不存在于最新 Git 基准的文件，尤其是先前清理的旧版技术路线。对这类引用，下表明确标为“基准中缺失，已盘点服务器根目录无精确路径匹配”。导航链接有效并不代表缺失产物已恢复。服务器逐路径复核见 [来源差异记录](../../manifests/20261202_sync/server_source_differences.json)；本轮不会重新加入旧版神经网络架构，也不会虚构文件存在性。

<a id="artifact-bda5ac9c950f"></a>

### `V8/real/registered/v001/kuka_nominal/kuka_kl_support`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`V8/real/registered/v001/kuka_nominal/README.md` → `./kuka_kl_support/`。

<a id="artifact-b9d5181de96d"></a>

### `V8/real/registered/v001/kuka_nominal/kuka_kl_support/urdf/kl_ros2_control_macro.xacro`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`V8/real/registered/v001/kuka_nominal/README.md` → `./kuka_kl_support/urdf/kl_ros2_control_macro.xacro`。

<a id="artifact-19f37e112641"></a>

### `V9/analysis/interventions.json`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`V9/README.md` → `analysis/interventions.json`。

<a id="artifact-91b0bb9f684d"></a>

### `V9/analysis/joint_attitude.json`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`V9/README.md` → `analysis/joint_attitude.json`。

<a id="artifact-7ee3239378bb"></a>

### `V9/analysis/joint_attitude_coverage.json`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`V9/README.md` → `analysis/joint_attitude_coverage.json`。

<a id="artifact-15bc1f3e97b6"></a>

### `docs/本地研究资料/01_调研内容/README.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/README.md` → `01_调研内容/README.md`。

<a id="artifact-da95ce56c3bf"></a>

### `docs/本地研究资料/01_调研内容/技术路线的文献依据.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/README.md` → `01_调研内容/技术路线的文献依据.md`。

<a id="artifact-fa2399e97d95"></a>

### `docs/本地研究资料/02_技术路线设计/01_任务输入输出定义.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/任务数据适配/README.md` → `../../02_技术路线设计/01_任务输入输出定义.md`、`docs/本地研究资料/README.md` → `02_技术路线设计/01_任务输入输出定义.md`、`docs/本地研究资料/README.md` → `02_技术路线设计/01_任务输入输出定义.md`。

<a id="artifact-12f4ce63d545"></a>

### `docs/本地研究资料/02_技术路线设计/03_训练与模型选择.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/README.md` → `02_技术路线设计/03_训练与模型选择.md`。

<a id="artifact-19868f1f1832"></a>

### `docs/本地研究资料/02_技术路线设计/04_测试方法与实测结果.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/README.md` → `02_技术路线设计/04_测试方法与实测结果.md`。

<a id="artifact-20e457c878bc"></a>

### `docs/本地研究资料/02_技术路线设计/README.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/README.md` → `02_技术路线设计/README.md`、`docs/本地研究资料/README.md` → `02_技术路线设计/README.md`、`docs/本地研究资料/README.md` → `02_技术路线设计/README.md`、`docs/本地研究资料/README.md` → `02_技术路线设计/README.md`。

<a id="artifact-52aeb1f4be32"></a>

### `docs/本地研究资料/02_技术路线设计/数学定义与验证边界.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/README.md` → `02_技术路线设计/数学定义与验证边界.md`。

<a id="artifact-efa98ed8af32"></a>

### `docs/本地研究资料/03_数据与实验/机械臂资产扩展/native_probe.log`

基准 Git 中存在，属于服务器保留的历史文件。归档路径：`/home/ubuntu/robot_research/Multi-source_error_decomposition/backups/github_f2c830ca6b564647d61bcfa539b00f1f8ccd0a29/docs/本地研究资料/03_数据与实验/机械臂资产扩展/native_probe.log`。

SHA-256：`c68ae0c1d40a27829e238dfcf1b7a628b954af8c04489d83fa06edfb0d2dcec9`；大小：39890 字节。服务器实际保留状态以本轮迁移核验记录为准。

原引用：`docs/本地研究资料/03_数据与实验/机械臂资产扩展/README.md` → `native_probe.log`。

<a id="artifact-c6517dcd40c8"></a>

### `docs/本地研究资料/03_数据与实验/模型任务样例_v1/calibration.jsonl`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/模型任务样例_v1/README.md` → `calibration.jsonl`。

<a id="artifact-115564350ac7"></a>

### `docs/本地研究资料/03_数据与实验/模型任务样例_v1/development.jsonl`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/模型任务样例_v1/README.md` → `development.jsonl`。

<a id="artifact-2f572f688a9a"></a>

### `docs/本地研究资料/03_数据与实验/模型任务样例_v1/example_position_only.json`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/模型任务样例_v1/README.md` → `example_position_only.json`。

<a id="artifact-e4fd7b616c66"></a>

### `docs/本地研究资料/03_数据与实验/模型任务样例_v1/test.jsonl`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/模型任务样例_v1/README.md` → `test.jsonl`。

<a id="artifact-4760fe1b0815"></a>

### `docs/本地研究资料/03_数据与实验/模型任务样例_v1/train.jsonl`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/模型任务样例_v1/README.md` → `train.jsonl`。

<a id="artifact-35387deed3ca"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/`。

<a id="artifact-e1822d152aac"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_001_ur5.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_001_ur5.csv`。

<a id="artifact-8cdebac40ebf"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_002_ur20.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_002_ur20.csv`。

<a id="artifact-76c3e89ad3ea"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_003_fanuc_crx10ia.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_003_fanuc_crx10ia.csv`。

<a id="artifact-65a7ad7fac0d"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_004_fanuc_m710ic50.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_004_fanuc_m710ic50.csv`。

<a id="artifact-be4fe3014d6a"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_005_denso_cobotta_pro1300.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_005_denso_cobotta_pro1300.csv`。

<a id="artifact-976e308204a2"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_006_kawasaki_rs080n.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_006_kawasaki_rs080n.csv`。

<a id="artifact-78b268b73268"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_007_kuka_kr210_l150.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_007_kuka_kr210_l150.csv`。

<a id="artifact-850f38c42b1c"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_008_fanuc_m900ib280.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_008_fanuc_m900ib280.csv`。

<a id="artifact-231b7c3d091f"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_009_ur5.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_009_ur5.csv`。

<a id="artifact-3f1129209e33"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/data/scene_010_kuka_kr210_l150.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `data/scene_010_kuka_kr210_l150.csv`。

<a id="artifact-b997b4e5da5c"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/scenes`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v2/README.md` → `scenes/`。

<a id="artifact-9d8df69c5a32"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_001_ur5.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_001_ur5.csv`。

<a id="artifact-2e6dacd23aed"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_002_ur20.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_002_ur20.csv`。

<a id="artifact-c4479214d8d2"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_003_fanuc_crx10ia.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_003_fanuc_crx10ia.csv`。

<a id="artifact-f1ff82ad9625"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_004_fanuc_m710ic50.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_004_fanuc_m710ic50.csv`。

<a id="artifact-01e5a39b6cc2"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_005_denso_cobotta_pro1300.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_005_denso_cobotta_pro1300.csv`。

<a id="artifact-a23e4b5e9940"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_006_kawasaki_rs080n.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_006_kawasaki_rs080n.csv`。

<a id="artifact-4f26691f5806"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_007_kuka_kr210_l150.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_007_kuka_kr210_l150.csv`。

<a id="artifact-4414ffcb8b72"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_008_fanuc_m900ib280.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_008_fanuc_m900ib280.csv`。

<a id="artifact-58cdba599965"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_009_ur5.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_009_ur5.csv`。

<a id="artifact-44ad7c432fa7"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/data/scene_010_kuka_kr210_l150.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `data/scene_010_kuka_kr210_l150.csv`。

<a id="artifact-db58d9978980"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/scenes`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v3/README.md` → `scenes/`。

<a id="artifact-8ac7fb96e3ff"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/`。

<a id="artifact-9b048b1fbff2"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_001_ur5.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_001_ur5.csv`。

<a id="artifact-22ba76878aaf"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_002_ur20.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_002_ur20.csv`。

<a id="artifact-5d095ac63456"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_003_fanuc_crx10ia.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_003_fanuc_crx10ia.csv`。

<a id="artifact-0c4c41fb9e1a"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_004_fanuc_m710ic50.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_004_fanuc_m710ic50.csv`。

<a id="artifact-667293b9b2b0"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_005_denso_cobotta_pro1300.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_005_denso_cobotta_pro1300.csv`。

<a id="artifact-e830daa6fdd3"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_006_kawasaki_rs080n.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_006_kawasaki_rs080n.csv`。

<a id="artifact-6cb034e1ad51"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_007_kuka_kr210_l150.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_007_kuka_kr210_l150.csv`。

<a id="artifact-0ce5b63a0c1b"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_008_fanuc_m900ib280.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_008_fanuc_m900ib280.csv`。

<a id="artifact-49d6f96fbbc4"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_009_ur5.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_009_ur5.csv`。

<a id="artifact-8c5ecb81c20e"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/data/scene_010_kuka_kr210_l150.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_010_kuka_kr210_l150.csv`。

<a id="artifact-69da71556274"></a>

### `docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/scenes`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/03_数据与实验/虚拟数据集样例_v4/README.md` → `scenes/`。

<a id="artifact-57738e27041f"></a>

### `docs/本地研究资料/04_第一篇论文资料`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`docs/本地研究资料/README.md` → `04_第一篇论文资料/`。

<a id="artifact-8ec47ee42c48"></a>

### `sources/01_调研内容/README.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/README.md` → `01_调研内容/README.md`。

<a id="artifact-c1dee82326ad"></a>

### `sources/01_调研内容/技术路线的文献依据.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/README.md` → `01_调研内容/技术路线的文献依据.md`。

<a id="artifact-5dcbf164956b"></a>

### `sources/02_技术路线设计`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/README.md` → `02_技术路线设计/`。

<a id="artifact-f11754bcaf76"></a>

### `sources/02_技术路线设计/00_总体研究计划.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/README.md` → `02_技术路线设计/00_总体研究计划.md`。

<a id="artifact-63fba260c6d7"></a>

### `sources/02_技术路线设计/01_任务输入输出定义.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/任务数据适配/README.md` → `../../02_技术路线设计/01_任务输入输出定义.md`、`sources/README.md` → `02_技术路线设计/01_任务输入输出定义.md`、`sources/README.md` → `02_技术路线设计/01_任务输入输出定义.md`。

<a id="artifact-3fbd4cb9b028"></a>

### `sources/02_技术路线设计/架构速览.html`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/README.md` → `02_技术路线设计/架构速览.html`。

<a id="artifact-1e057767d87d"></a>

### `sources/02_技术路线设计/模型设计与训练方法.md`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/README.md` → `02_技术路线设计/模型设计与训练方法.md`。

<a id="artifact-19ac5a40cdd4"></a>

### `sources/03_数据与实验/机械臂资产扩展/native_probe.log`

基准 Git 中存在，属于服务器保留的历史文件。归档路径：`/home/ubuntu/robot_research/Multi-source_error_decomposition/backups/github_f2c830ca6b564647d61bcfa539b00f1f8ccd0a29/sources/03_数据与实验/机械臂资产扩展/native_probe.log`。

SHA-256：`c68ae0c1d40a27829e238dfcf1b7a628b954af8c04489d83fa06edfb0d2dcec9`；大小：39890 字节。服务器实际保留状态以本轮迁移核验记录为准。

原引用：`sources/03_数据与实验/机械臂资产扩展/README.md` → `native_probe.log`。

<a id="artifact-c00a3113b344"></a>

### `sources/03_数据与实验/模型任务样例_v1/calibration.jsonl`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/模型任务样例_v1/README.md` → `calibration.jsonl`。

<a id="artifact-49b643efdd1d"></a>

### `sources/03_数据与实验/模型任务样例_v1/development.jsonl`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/模型任务样例_v1/README.md` → `development.jsonl`。

<a id="artifact-02115d534fa1"></a>

### `sources/03_数据与实验/模型任务样例_v1/example_position_only.json`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/模型任务样例_v1/README.md` → `example_position_only.json`。

<a id="artifact-e12fabc8c21b"></a>

### `sources/03_数据与实验/模型任务样例_v1/test.jsonl`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/模型任务样例_v1/README.md` → `test.jsonl`。

<a id="artifact-761f4ee66a94"></a>

### `sources/03_数据与实验/模型任务样例_v1/train.jsonl`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/模型任务样例_v1/README.md` → `train.jsonl`。

<a id="artifact-c1cd181884ad"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/`。

<a id="artifact-d3cc1cce38cf"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_001_ur5.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_001_ur5.csv`。

<a id="artifact-cc734b48e908"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_002_ur20.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_002_ur20.csv`。

<a id="artifact-cd12f2f0e357"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_003_fanuc_crx10ia.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_003_fanuc_crx10ia.csv`。

<a id="artifact-10972219dbe2"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_004_fanuc_m710ic50.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_004_fanuc_m710ic50.csv`。

<a id="artifact-1ff977a202bf"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_005_denso_cobotta_pro1300.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_005_denso_cobotta_pro1300.csv`。

<a id="artifact-25e88dcd607e"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_006_kawasaki_rs080n.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_006_kawasaki_rs080n.csv`。

<a id="artifact-e0c04e7f9faa"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_007_kuka_kr210_l150.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_007_kuka_kr210_l150.csv`。

<a id="artifact-c86e8e0ecac2"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_008_fanuc_m900ib280.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_008_fanuc_m900ib280.csv`。

<a id="artifact-d214defe59f4"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_009_ur5.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_009_ur5.csv`。

<a id="artifact-9381a5c66f09"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/data/scene_010_kuka_kr210_l150.csv`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `data/scene_010_kuka_kr210_l150.csv`。

<a id="artifact-0b31b3b13c50"></a>

### `sources/03_数据与实验/虚拟数据集样例_v4/scenes`

**基准中缺失，已盘点服务器根目录无精确路径匹配。** 本轮已按原相对路径检查 legacy_project、isaac_assets、preflight_initial、preflight_final 四份清单，未找到同路径文件。此为原有引用缺口，不是本次删除；未进行模糊别名匹配，也未恢复旧架构或杜撰替代产物。此结果不证明文件在所有其他历史位置都不存在。

原引用：`sources/03_数据与实验/虚拟数据集样例_v4/README.md` → `scenes/`。

