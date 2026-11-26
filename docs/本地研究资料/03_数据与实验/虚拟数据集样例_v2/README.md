# 固定安装场景数据样例 v2

**历史版本，当前使用[v4样例](../虚拟数据集样例_v4/README.md)。** 本页的5次重复及旧字段仅说明已保存的v2文件，不再作为当前生成方案；当前字段规范对应v4。

2026-11-09。10个CSV，8种机器人，共50,000行，每行113个英文字段。数据见[data](data/)，每个文件200姿态×5质量×5次重复＝5,000行。

| 文件 | 机器人 |
|---|---|
| [scene_001_ur5.csv](data/scene_001_ur5.csv) | UR5，安装实例1 |
| [scene_002_ur20.csv](data/scene_002_ur20.csv) | UR20 |
| [scene_003_fanuc_crx10ia.csv](data/scene_003_fanuc_crx10ia.csv) | FANUC CRX-10iA |
| [scene_004_fanuc_m710ic50.csv](data/scene_004_fanuc_m710ic50.csv) | FANUC M-710iC/50 |
| [scene_005_denso_cobotta_pro1300.csv](data/scene_005_denso_cobotta_pro1300.csv) | DENSO COBOTTA PRO 1300 |
| [scene_006_kawasaki_rs080n.csv](data/scene_006_kawasaki_rs080n.csv) | Kawasaki RS080N |
| [scene_007_kuka_kr210_l150.csv](data/scene_007_kuka_kr210_l150.csv) | KUKA KR210 L150，安装实例1 |
| [scene_008_fanuc_m900ib280.csv](data/scene_008_fanuc_m900ib280.csv) | FANUC M-900iB/280 |
| [scene_009_ur5.csv](data/scene_009_ur5.csv) | UR5，安装实例2 |
| [scene_010_kuka_kr210_l150.csv](data/scene_010_kuka_kr210_l150.csv) | KUKA KR210 L150，安装实例2 |

一个CSV的安装偏移、关节零偏、柔顺系数和未知误差场固定；负载质心固定为法兰/TCP安装面系`(0,0,50)` mm。末端状态及误差均在场景系中表达。同姿态同负载的5行只有未知位置抽样变化。

v2字段以本目录CSV表头及当时[生成脚本](generate_scenes.py)为准。共享机器人结构见[robot_models.json](robot_models.json)，每个CSV的固定参数和完整场函数见[scenes](scenes/)。历史生成统计见[generation_summary.json](generation_summary.json)，历史验证结果见[validation_summary.json](validation_summary.json)。

Isaac Sim 6.0.1-rc.7通过Python无窗口运行；以官方资产运动学和PhysX状态读回生成位置/姿态，负载偏转采用显式合成静态柔顺模型，未知误差在末端XYZ相加。没有进行动态弹性仿真或网格碰撞认证。DENSO、Kawasaki附带夹爪冻结；M900辅助平衡闭环在会话覆盖层断开，六轴运动学保留，不将其平衡机构作为动力学真值。原始USD文件不修改。

完整校核已通过：四类位置贡献求和的最大残差小于`1e-8 mm`，未知场参数可复算，全部协方差正定，原始11个实测文件指纹不变。详细数值见验证结果。

以下仅为历史生成命令；新任务使用v4入口：

```powershell
& 'E:\IsaacSim\IsaacSim\python.bat' .\generate_scenes.py --output .\regenerated
```

v2默认生成10文件，每文件5,000行。运动学解析见[robot_kinematics.py](robot_kinematics.py)；[历史校核脚本](validate_samples.py)依赖当时113列的字段文档，不适用于当前119列规范。
