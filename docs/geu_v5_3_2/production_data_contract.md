# v5.3.2 正式数据分片和实验 A

## 安装分片

目录名为 `<完整 FK 签名>.<安装槽>`。冻结清单决定正式安装角色，诊断安装使用 200 以上的槽号并标记为 `diagnostic`。每个安装有 400 构型、六负载及三次重复，共 7,200 条可展开的观测。采样复用冻结配额。全局 200、局部 100、边界 25、高力矩 25、逆解 50（25 对）。静力筛选使用六负载的四态，观测生成前复核静力残差、切线刚度、最大偏转及关节限位。具备历史工况筛选表的型号沿用该筛选，其他型号使用冻结的合成负载定义，工程验收适用于虚拟数据生成。

| 文件 | 内容 |
|---|---|
| `observations.npz` | float64 的 `q_rad[400,6]`、`nominal_m[400,6,4,4]`、`pose_m[400,6,3,4,4]`，以及六个负载的质量（kg）和法兰质心（m）。 |
| `truth.npz` | 离线监督用的 `G/E[400,6,6]`、`R[400,3,6]`、`total[400,6,3,6]`。SE(3) 左切空间平移分量单位为 mm，旋转向量单位为 rad。 |
| `episodes.npz` | 两折及 R1/R2/R3 各自的支持顺序前 512 条、固定查询和全部 13 档预算。行键为零起点的 `(构型, 负载, 重复)`。 |
| `receipt.json` | 来源能量、采样配额、协议及清单 SHA-256、实际 G 扰动和刚度、GP 协方差、独立种子和分片哈希。供离线审计。 |

同一构型和重复下的 R 按索引共享给六种负载。先在完整构型集一次采样三张场，再建立任务索引。支持集和查询集的等价构型、近邻和预登记逆解对都留在同一个折中。各预算从固定的 512 条支持顺序取前缀，查询不随预算改变。训练或推理适配应使用 `model_input()` 的可见字段，查询侧只返回指令构型、名义位姿和任务内重复编号。

## 写入和恢复

单安装的三个 NPZ 和回执先写入独立暂存目录，核对后原子重命名。用 `--resume` 跳过内容和运行指纹匹配的已提交安装。失败安装重新计算，已提交分片损坏或输入哈希不匹配时显式报错。不同安装可由多个进程并行处理。建议为诊断、正式运行和不同参数配置分别指定输出目录。

同一服务器和软件环境内，重新生成同一安装应保持 NPZ 字节哈希一致。跨环境比较应使用输入文件哈希、诊断种子及数值容差。来源比例以实际四态 TCP 位移分摊能量计算，六维监督标签仍使用原始 SE(3) 计算。

## 服务器独立验收

在项目仓库根目录安装 NumPy 与 SciPy。服务器运行前通过 `sha256sum -c INPUTS.sha256` 核对本地上传包。以下以 Bash 为例。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python docs/geu_v5_3_2/production_acceptance.py \
  --source-root . \
  --protocol docs/geu_v5_3_2/generation_parameter_protocol.json \
  --manifest docs/geu_v5_3_1/split_manifest_v531.json \
  --raw-ur5 V8/real/raw/internal/UR5_all.csv \
  --output ger_diagnostics --start 24000 --slots 8 --extra-slots 8 \
  --ur5-start 25000 --ur5-slots 20 --workers 24
```

分别记录数值门禁和负责人审批状态。只有正式批准后的协议将 `full_generation_authorized` 设为 `true` 后，以下命令才接受 `--production` 并枚举冻结清单中的 13,000 个安装。首次运行和恢复使用相同的输入及输出目录。

```bash
python docs/geu_v5_3_2/production_generator.py \
  --source-root . \
  --protocol approved_generation_parameter_protocol.json \
  --manifest docs/geu_v5_3_1/split_manifest_v531.json \
  --output ger_production --workers 16 --production --resume
```

复算 R 映射时，从审查基准 `02499790b728653b6134a0941ce167d268a02d46` 取原参数协议，使用默认诊断槽运行一次独立验收，保存分片和 `diagnostic_receipts.json`。用 `refit_preflight_r.py --design-output <该次诊断输出> --candidate <新配置>`，并传入相同的源目录、原协议和清单。验收候选必须使用上面新的诊断槽。对初步验收中 R 区间上端跨过 27.5% 的型号，使用 `production_additional.py --input ger_diagnostics --output ger_supplemental`，并传入相同的源目录、候选协议及清单，追加 16 次独立安装。
