# 虚拟数据样例 v4

生成日期：2026-11-11。**当前版本**：10个固定安装场景、8种机器人、19,960行、119个英文字段。数据见[data](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-c1cd181884ad)，原始实测文件保持原样；v2、v3保留为历史样例。

2026-11-17接口更新：本目录继续作为完整场景真值层。当前模型的支持／查询、缺失占位及补全标签由独立[任务适配工具](../任务数据适配/README.md)生成，策略见[模型任务数据生成与缺失策略](../04_模型任务数据生成与缺失策略.md)。已有CSV、场景参数及原生生成与验证脚本保留原版本。

本版先连续抽取场景目标均值，再调整固定系统参数，通过Isaac Sim重新计算状态和来源标签。以下均值均为“每行三维总位置误差长度，再对CSV全部行取平均”，包含该文件的五种负载。目标是合成数据设计，不是厂家精度指标。

| CSV | 机型 | 行数 | 随机目标/mm | 实际均值/mm |
|---|---|---:|---:|---:|
| [scene_001_ur5.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-d3cc1cce38cf) | UR5，实例1 | 1,990 | 2.132 | 2.132 |
| [scene_002_ur20.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-cc734b48e908) | UR20 | 2,090 | 3.270 | 3.257 |
| [scene_003_fanuc_crx10ia.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-cd12f2f0e357) | FANUC CRX-10iA | 2,000 | 3.597 | 3.596 |
| [scene_004_fanuc_m710ic50.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-10972219dbe2) | FANUC M-710iC/50 | 2,000 | 5.410 | 5.410 |
| [scene_005_denso_cobotta_pro1300.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-1ff977a202bf) | DENSO COBOTTA PRO 1300 | 2,000 | 2.830 | 2.825 |
| [scene_006_kawasaki_rs080n.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-25e88dcd607e) | Kawasaki RS080N | 2,000 | 6.618 | 6.622 |
| [scene_007_kuka_kr210_l150.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-e0c04e7f9faa) | KUKA KR210 L150，实例1 | 1,870 | 7.732 | 7.731 |
| [scene_008_fanuc_m900ib280.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-c86e8e0ecac2) | FANUC M-900iB/280 | 1,960 | 7.040 | 7.038 |
| [scene_009_ur5.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-d214defe59f4) | UR5，实例2 | 2,005 | 2.190 | 2.190 |
| [scene_010_kuka_kr210_l150.csv](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-9381a5c66f09) | KUKA KR210 L150，实例2 | 2,045 | 7.145 | 7.108 |

各机型目标中心随模型参考尺寸递增：UR5为2 mm，CRX为3 mm，DENSO为3.5 mm，UR20为4 mm，M710为6 mm，Kawasaki为6.5 mm，M900为7 mm，KUKA为7.5 mm。不同安装场景在机型中心的80%—120%内独立均匀抽取目标，单个场景的实际均值允许跨机型交叉。当前全部场景相对各自随机目标的偏差小于0.52%，要求为不超过1%。

每个CSV固定机型、安装偏移、关节零偏、六轴柔顺系数和未知误差场；只改变目标姿态、负载质量及重复观测。每场景在完整关节范围随机采200个位姿，每姿态使用5种质量，等概率随机重复1—3次。负载质心固定为法兰安装面系`(0,0,50)` mm；TCP与误差统一用场景坐标系。

调整倍率作用于整份CSV的安装平移、安装旋转、关节零偏、柔顺系数和未知场均值幅度。调整后重新计算原生状态，不逐行放大最终误差。重复噪声保持原设定：UR5主方向1σ为0.002—0.008 mm，中型为0.003—0.012 mm，大型为0.005—0.020 mm；相同位姿与质量下的协方差由同一个固定场决定。

理论候选和全部最终姿态—质量条件均经过原生凸包重叠及地面阈值筛选。本次5个目标位姿在加入误差后需要重采：UR20的1个、DENSO的2个、KUKA实例2的2个；具体原因与前后角度保存在场景JSON。重采后再次检查总均值。与v3相同的其余位姿保持理论关节角、理论位置和局部噪声协方差不变；重采位姿使用新位置对应的同一个未知场。

Isaac Sim 6.0.1-rc.7通过无窗口Python运行。关节限位、正运动学、雅可比、负载刚体、重力矩及碰撞查询使用原生API。负载采用刚性连杆与合成等效关节柔顺：PhysX计算力矩，脚本按固定柔顺系数换算关节偏转，不单独模拟臂杆弯曲或真实伺服跟踪。自定义部分包括场景采样、均值控制、未知场、静态迭代、来源分摊和保存。

DENSO、Kawasaki夹爪冻结；M900辅助平衡闭环的P2_01在会话层断开，只保留六轴模型。碰撞筛选排除同刚体及直接相邻刚体，使用模型碰撞几何的凸包近似；地面筛选为TCP与刚体原点高度阈值。这些检查不认证运动路径或真实环境，原USD资产不改写。

方案见[数据生成方案](../01_数据集与IsaacSim执行规格.md)，逐字段含义见[字段说明](../02_虚拟数据字段与标注规范.md)。[robot_models.json](robot_models.json)保存结构信息，[scenes](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-0b31b3b13c50)保存固定场景和均值调整记录，[generation_summary.json](generation_summary.json)保存生成统计，[validation_summary.json](validation_summary.json)保存校核结果。

校核已通过：10,000个位姿—质量条件全部原生回放，保存位置与回放位置最大差约`8.51e-9 mm`；来源贡献独立重算最大位置差约`0.000779 mm`，最终碰撞重叠条件为0，地面阈值检查通过。各场景均值达标，未重采位姿的理论状态和局部噪声协方差与v3相同，原始11个实测文件哈希不变。这是数据生成校核，不是论文模型或实机性能结果。

在本目录执行以下PowerShell命令，可生成到独立新目录并做原生校核：

```powershell
& 'E:\IsaacSim\IsaacSim\python.bat' .\generate_scenes.py --output .\regenerated
& 'E:\IsaacSim\IsaacSim\python.bat' .\validate_samples.py --folder .\regenerated --native --original-hashes .\original_file_hashes.json
```

实现见[生成脚本](generate_scenes.py)、[原生API适配](isaac_robot.py)和[校核脚本](validate_samples.py)。

正式扩量提示：当前生成入口只列举10个实例，`--scenes`截取该列表。扩充独立安装实例需先增加场景计划与全局种子入口；当前适配层对10场景的任务导出用于接口检查。
