# G/E/R v5.3.2 跨重复共享场

本次诊断使用生产分支 d551db9 的资产、构型、G/E 和各型号的 R 边际协方差。新版配置是 `configs/generation_parameter_protocol.repeat_shared.json`，参数位于 `R.repeat_shared_fraction`。0.3 是仿真假设，尚未用实机重复到位数据定标。每安装读取这一固定值。旧配置缺省为 0，新版配置的正式生成授权为 false。

对同一安装的完整构型网格一次建立原 Matérn 3/2 空间核及协方差分解。三张 U 场仍使用原有整数 sweep 0、1、2。共享场 F 使用独立的种子命名空间，SHA-256 输入为紧凑 ASCII JSON 数组 `["ger-repeat-shared-v1", global_seed, representative, slot]`，前 16 字节按大端取整数。每张场使用各自的 NumPy RNG。

`R_k = sqrt(rho) F + sqrt(1-rho) U_k`。边际协方差仍为 K⊗Σ，同安装不同重复的交叉协方差为 ρK⊗Σ。ρ=0 返回原三张场，ρ=1 直接复制共享场。三次重复的组内样本方差在切空间按 1−ρ 缩放。经 SE(3) 指数映射后的 TCP 位置组内方差应近似满足该比例。真实 UR5 定标继续统计单次到位位置误差。

生产入口为 `docs/geu_v5_3_2/production_generator.py`。实验 A 的 Installation 和直接物理计算路径通过 `docs/geu_v5_2_1/field_sampling.py` 共用 `docs/geu_v5_2/random_field.py`。R 真值形状为 [q, repeat, 6]，对负载广播。每次仍先计算 Y=G+E+R，再由世界左扰动得到位姿。请求回执记录 ρ、共享种子和采样器哈希，输出目录在写入首个分片前绑定生成器、采样器、配置及清单指纹。原正式目录按其原发布 SHA 管理。

配对验证使用 `production_receipts.json.gz` 的全部 608 个安装和旧分片，读取原 400 个构型及种子。显式 ρ=0 和新版走实际生产物理入口，旧值取已保存分片。沿用 `production_acceptance.py` 的型号能量先汇总再算比例以及 UR5 的 727 条指令、20 个历史安装、固定基座变换和负载口径。邻点选自第 0 折、预算 512 的 R1 支持集，对 R3 查询集中每个不同构型取空间核最大或最小的支持构型。六个切空间分量按型号已知边际标准差标准化，以零总体均值计算二阶矩，每安装等权，区间按完整安装重采样。这里的相关性使用仿真 R 真值。

在发布目录运行以下诊断，结果写入独立的新目录。参数 ARCHIVE 指向保留原诊断分片的服务器目录。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/validate_repeat_shared.py \
  --archive "$ARCHIVE/validation/diagnostic_shards" "$ARCHIVE/supplemental" \
  --raw-ur5 "$BASE/datasets/raw/legacy/internal/UR5_all.csv" \
  --output "$BASE/reports/repeat_shared_paired" --workers 16
```
