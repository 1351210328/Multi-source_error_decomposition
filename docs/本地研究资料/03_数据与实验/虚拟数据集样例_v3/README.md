# 虚拟数据样例 v3

生成日期：2026-11-10。**历史版本**：10个固定安装场景、8种机器人、19,960行、119个英文字段。原始实测数据不修改。当前使用[控制总误差均值的v4版本](../虚拟数据集样例_v4/README.md)；本目录保留调整前样例供对照。

| CSV | 机型 | 行数 |
|---|---|---:|
| [scene_001_ur5.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-9d8df69c5a32) | UR5，实例1 | 1,990 |
| [scene_002_ur20.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-2e6dacd23aed) | UR20 | 2,090 |
| [scene_003_fanuc_crx10ia.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-c4479214d8d2) | FANUC CRX-10iA | 2,000 |
| [scene_004_fanuc_m710ic50.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-f1ff82ad9625) | FANUC M-710iC/50 | 2,000 |
| [scene_005_denso_cobotta_pro1300.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-01e5a39b6cc2) | DENSO COBOTTA PRO 1300 | 2,000 |
| [scene_006_kawasaki_rs080n.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-a23e4b5e9940) | Kawasaki RS080N | 2,000 |
| [scene_007_kuka_kr210_l150.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-4f26691f5806) | KUKA KR210 L150，实例1 | 1,870 |
| [scene_008_fanuc_m900ib280.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-4414ffcb8b72) | FANUC M-900iB/280 | 1,960 |
| [scene_009_ur5.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-58cdba599965) | UR5，实例2 | 2,005 |
| [scene_010_kuka_kr210_l150.csv](../../../protocol/SERVER_ARTIFACTS.md#artifact-44ad7c432fa7) | KUKA KR210 L150，实例2 | 2,045 |

每个CSV固定机型、安装偏移、关节零偏、柔顺系数和未知误差场。每场景200个目标姿态，在完整关节允许范围随机采样并经原生自碰撞与净空筛选，不划分姿态类别；每姿态采5种负载，随机重复1—3次。质心固定为法兰安装面系`(0,0,50)` mm，TCP与误差统一在场景系表达。

未知场的系统均值随姿态和负载变化；同条件重复只抽取较小随机波动。局部主方向1σ设定：UR5为0.002—0.008 mm，中型为0.003—0.012 mm，大型为0.005—0.020 mm。这些是合成设定，不是厂家精度标定。相比v2，删除`pose_group`、增加`repeat_count`及六轴`payload_joint_torque_*_nm`。

Isaac Sim 6.0.1-rc.7无窗口Python运行。关节限位、正运动学、雅可比、固定负载刚体、质量设置、重力矩及碰撞查询使用原生API，不自行编写FK/IK或动力学递推。负载体质心固定，运行中只改变它的质量，不反复改动机器人连杆质心。关节随机采样直接给出可达位姿，无需逆解；自写部分是采样调度、未知场、合成柔顺及其静态迭代、来源归因和文件输出。负载响应采用刚性连杆与等效关节柔顺模型：PhysX计算重力矩，脚本按给定柔顺系数换算关节偏转；没有单独模拟臂杆弯曲，参数尚未用实测刚度标定。

DENSO、Kawasaki夹爪冻结；M900辅助平衡机构不纳入六轴状态标签，P2_01在会话层断开。碰撞筛选只针对资产几何的凸包近似，排除同刚体和直接相邻刚体，不认证运动路径或实际安装环境。原USD资产不改写。

静态迭代以原生float32关节读回精度为限，停止阈值为最大角度平衡残差`3e-7 rad`，各场景实际残差另存JSON；不将浮点精度内的细微差别解释为重复定位误差。

字段中文解释见[字段说明](../02_虚拟数据字段与标注规范.md)，质量与参数范围见[生成方案](../01_数据集与IsaacSim执行规格.md)。结构信息在[robot_models.json](robot_models.json)，固定场景及重复次数在[scenes](../../../protocol/SERVER_ARTIFACTS.md#artifact-db58d9978980)，统计在[generation_summary.json](generation_summary.json)，校核在[validation_summary.json](validation_summary.json)。

校核已通过：10,000个姿态—质量条件全部原生回放，保存位置与回放位置最大差小于`1e-8 mm`，来源反事实独立重算最大位置差约`0.000754 mm`，全部最终条件通过当前凸包重叠筛选。重复次数、局部协方差、小噪声抽样与字段一致性均符合设定，原始11个实测文件指纹不变。这是生成器校核，不是模型性能或实机实验结果。

在本目录执行以下PowerShell命令可生成到新目录并校核：

```powershell
& 'E:\IsaacSim\IsaacSim\python.bat' .\generate_scenes.py --output .\regenerated
& 'E:\IsaacSim\IsaacSim\python.bat' .\validate_samples.py --folder .\regenerated --native
```

实现见[生成脚本](generate_scenes.py)、[原生API适配](isaac_robot.py)和[校核脚本](validate_samples.py)。接口依据：[NVIDIA PhysX Tensor API](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/110.1/extensions/runtime/source/omni.physics.tensors/docs/api/python.html)、[NVIDIA场景查询](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/110.1/extensions/runtime/source/omni.physx/docs/dev_guide/scene_queries.html)。
