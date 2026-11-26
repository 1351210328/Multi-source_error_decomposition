# 四来源指标验收程序

`component_gate.py` 读取两套在相同输入上实际导出的预测，所有数据使用 `allow_pickle=False`。程序按固定面板覆盖情况出具统计凭据。先从已冻结的原评测清单导出基线并登记，清单及基线文件哈希应在候选评分前保存。不同分区、型号、支持规模、信息条件及它们的交叉分组均单独核验；`--per-scene` 额外逐安装执行同一标准。脚本报告其收到的清单范围，完整范围需与训练 release、测试清单、既有来源干预面板分别比对。

## 两种验收

- `frozen` 逐查询逐元素核验四来源的完整六维输出和总量位级相同，同时计算有真值处的各项指标。缺少实机来源真值时，一致的输出能证明对相同真值的误差保持一致。严格闭合下，此模式也锁定总量。
- `nonregression` 将性能保持解释为每个已登记有标签组的每个来源、每个轴的命中率不下降，MAE 和 RMS 不上升，允许各项改善。比较使用整数命中数、绝对误差和、平方误差和，非劣界为零。仿真来源真值可验。实机仅有总量真值时，脚本记录来源缺标签；改变实机分量输出后，直接核实其实机分量精度仍需来源真值。此模式与位级冻结是两个不同承诺。
- 两种模式都逐行核验六维总量与四分量之和闭合。浮点闭合界限为原输出精度的 8 个机器精度单位乘以四来源绝对值之和，用扩展双精度重新加和。该界限只用于四项求和的数值舍入。

## 文件约定

每个安装、支持预算、信息条件、支持抽样种子各一个 NPZ。将两个互补查询折的预测按相同的真实查询编号排序后合并，每条记录在该文件出现一次。四个来源顺序为安装平移、等效关节偏置、负载响应、未知场。六个轴按 XYZ 毫米和世界旋转向量 XYZ 度排列。

| 字段 | dtype 和形状 | 含义 |
|---|---|---|
| `parts` | float32 或 float64，(N,4,6) | 四个来源的位置与姿态贡献 |
| `total` | 与 parts 同 dtype，(N,6) | 公开预测器实际输出的总量 |
| `row_id` | 整型，(N,) | 安装内固定的真实查询编号。字符串编号可按冻结映射转换 |
| `context_sha256` | Unicode 标量 | 对公开输入的规范序列化摘要。覆盖各折的支持及查询编号、排序、指令及名义位姿、允许提供的观测、载荷、掩码、参考系和机器人几何。由调用真正推理入口的适配器计算 |
| `truth` | 浮点，(N,4,6) | 基线文件提供已冻结的来源真值。无来源标签时可省略 |
| `truth_mask` | bool，(N,4,6) | 部分来源可观测时必填；未观测项从分子分母均剔除 |

清单格式如下，路径相对于分别存放基线与候选结果的目录。实际使用时替换摘要并登记完整受保护的测试面板。`source_truth` 取 `full`、`partial` 或 `none`。`support_draw` 可省略，默认 0。以配对干预作为独立端点时，先对同一输入的干预前后做差，模型的四项响应和总响应作为相应字段，使用独立预登记的评价分区覆盖各干预来源；若还要验收串扰或投影增益，应保留原配对评测器并单列。

```json
{
  "source_order": ["installation_translation", "effective_joint_offsets", "payload", "unknown_field"],
  "axes": ["x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"],
  "position_tolerance_mm": 0.158004,
  "orientation_tolerance_deg": 0.0035938768489664867,
  "cases": [
    {"path":"robotX/install1/s64_s17.npz", "split":"test","model":"robotX","scene":"install1","budget":64,"profile":"position_only","support_draw":17,"n":2000,"source_truth":"full","context_sha256":"<64 hex>","base_sha256":"<64 hex>"}
  ]
}
```

使用服务器项目的 genshin 解释器。输出目录应为新目录，程序将保留旧结果。

```bash
scripts/network_python /path/to/fixture_gate.py
scripts/network_python /path/to/component_gate.py --manifest /path/to/panel.json --baseline /path/to/baseline --candidate /path/to/candidate --out /path/to/new_result --mode nonregression --per-scene
```

`summary.json` 记录清单摘要、已完成案例数、各分区真值覆盖情况、闭合残差、位级相等计数及各组指标退步数。`source_axis_metrics.csv` 列出各来源、轴、分组的两版统计。退出码 0 表示所选模式在清单内通过，正值表示不通过或输入损坏。总位置的历史最佳比较仍需使用原来的同工位实机评分器、相同预算和同一组支持与查询记录。
