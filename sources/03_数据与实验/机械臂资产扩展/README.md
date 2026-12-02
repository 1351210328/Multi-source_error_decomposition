# 机械臂资产扩展与分批计划

更新：2026-11-17。主策略见[多型号扩展与规模化生成](../05_多型号机械臂扩展与规模化生成策略.md)。这里保存资产盘点、首批型号注册、原生基础检查和生成排期。

## 结果与入口

| 产物 | 内容 |
|---|---|
| [首批型号清单](首批型号清单.md) | 43个型号的可读表格、载荷、家族和接入状态 |
| [model_registry.json](model_registry.json) | 8品牌、17家族、40静态关节组；六轴链、TCP、载荷来源与验证状态 |
| [asset_inventory.json](asset_inventory.json) | 15相关品牌的130个顶层资产条目，101个工业六轴静态候选 |
| [官方来源与筛选依据](官方来源与筛选依据.md) | NVIDIA与厂商依据、型号命名与载荷模式、排除及归组规则 |
| [native_probe_report.json](native_probe_report.json) | 43型号×8个位姿的基础原生查询结果，43通过 |
| [native_probe.log](../../../docs/protocol/SERVER_ARTIFACTS.md#artifact-19ac5a40cdd4) | 本次原生运行日志及物理属性警告 |
| [先导计划](plans/pilot_430/plan_summary.json) | 43型号各10场景，共430，预计86万行 |
| [标准计划](plans/standard_4300/plan_summary.json) | 4,300场景，按品牌→家族→关节组→型号分配，预计860万行 |
| [扩展校验](expansion_validation.json) | 清单、原生结果、计划复现、划分与指纹校验 |

原8型号保留v4完整生成与回放状态；新增35型号的完整生成准入仍待完成。基础检查覆盖固定基座、六轴读回、末连杆位姿、雅可比和重力查询，不替代TCP、负载差、碰撞、柔顺和反事实标签验证。原生日志中观察到质量／惯量回退警告，完整接入时需逐连杆核查仿真属性。

Comau缺命名TCP；UR10e按10 kg保守参考，新增型号的合成误差量级与重复噪声策略在先导核查后配置。现有误差生成框架、固定场景及模型任务接口继续沿用。

## 工具使用

在项目根目录执行。下面的输出路径使用新的目录或文件，避免覆盖已有报告。

静态盘点：

```powershell
& 'E:\IsaacSim\IsaacSim\kit\python\python.exe' `
  '.\03_数据与实验\机械臂资产扩展\inventory_assets.py' `
  --output '.\03_数据与实验\机械臂资产扩展\asset_inventory_new.json'
```

基础原生检查需Isaac Sim环境：

```powershell
& 'E:\IsaacSim\IsaacSim\python.bat' `
  '.\03_数据与实验\机械臂资产扩展\probe_assets.py' `
  --registry '.\03_数据与实验\机械臂资产扩展\model_registry.json' `
  --output '.\03_数据与实验\机械臂资产扩展\native_probe_new.json' --poses 8
```

分批排期只依赖Python标准库，不启动仿真：

```powershell
& 'E:\IsaacSim\IsaacSim\kit\python\python.exe' `
  '.\03_数据与实验\机械臂资产扩展\plan_generation.py' `
  --output '.\03_数据与实验\机械臂资产扩展\plans\pilot_new' `
  --allocation per_model --scenes-per-model 10

& 'E:\IsaacSim\IsaacSim\kit\python\python.exe' `
  '.\03_数据与实验\机械臂资产扩展\plan_generation.py' `
  --output '.\03_数据与实验\机械臂资产扩展\plans\standard_new' `
  --total-scenes 4300 `
  --reuse-plan '.\03_数据与实验\机械臂资产扩展\plans\pilot_new'
```

常用参数：

- `--models`：按型号键选择子集；`--list`查看注册状态。
- `--allocation per_model --scenes-per-model N`：每型号等额。
- `--total-scenes N`：按品牌、家族、静态关节组和型号层次分配总预算。
- `--batch-size`：每批排期数量，默认50；`--start-instance`指定实例起号。
- `--seed`：场景物理随机身份的基础种子；`--split-seed`独立控制评价划分。
- `--reuse-plan`：识别已有计划中的同物理实例，检查复用及跨划分冲突。
- `--require-native`：只允许完整生成资格、TCP、六轴映射、负载和误差策略齐备的生产计划。

## 计划与物理身份

每计划输出scenes.jsonl和plan_summary.json。编号含配置命名空间，物理实例另用physical_instance_id识别：相同资产、物理契约、随机身份和实例序号对应同一实例，跨计划复用时只计一次。

本次先导430与标准4,300共享425个物理身份；标准计划新增3,875个，两个计划联合去重后为4,305个。家族／关节组和场景划分分别记录，复用时保存全局划分清单。待定TCP或物理策略确定后，需重新出计划并核对物理身份。

这两份产物均标记admission_plan、planned_only_not_generated。它们供逐型号接入与后续生成执行器使用；原v4入口仍是固定8型号／10场景基线，本次没有启动百万行场景生成。
