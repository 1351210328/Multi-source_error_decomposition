# 公开输入边界复验

对相同的公开开发支持记录和查询条件进行 59 项单字段变动。两次均用真实导出器建立独立临时推理包，使用相同权重 `strict_growth_1200_v012_s17`。唯一干预是公开入口的校验函数。预期规则、输入值和调用者对象不变性逐案交叉核对。

| 入口版本 | 满足预期 | 非法物理数据或重复号误收 | 单元素标签缺失掩码误拒 |
|---|---:|---:|---:|
| 修复前，存档入口 4c3b9ff3 | 44/59 | 12 | 3 |
| 修复后，导出入口 dd10fcaf | 59/59 | 0 | 0 |

修复前支持集的重复编号 −3 在前向传播中触发非有限矩阵的 SVD 错误；字符串四元数通过输入检查后在张量构造时报错。新入口在读取公开记录时即给出相应字段错误。数值零、质量与批次的合法类别、其他仪器名、带已知零的部分质心、合法单位四元数均保留。类别与数值标量的 `[0]` 缺失掩码均能规范化；若缺失标记搭配实际数值则拒绝输入。

复现使用 genshin，从服务器项目根目录执行下列命令。首次通过进程内的临时导出器使用修复前校验快照，仅影响临时导出目录。第二次读取当前入口。

    scripts/network_python experiments/public_metadata_v1/entrypoint_cases.py --archived-before --output experiments/public_metadata_v1/entrypoint_cases_before.json
    scripts/network_python experiments/public_metadata_v1/entrypoint_cases.py --output experiments/public_metadata_v1/entrypoint_cases.json

两份 JSON 逐案给出输入、预期、接受状态、标准化输出或拒绝信息以及入口、权重、开发数据指纹。结论限于所列输入格式及字段校验；真实仪器精度和模型预测性能由独立证据评价。
