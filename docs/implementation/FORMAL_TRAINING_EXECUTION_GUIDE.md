# 正式训练启动手册 · ARD 与尺寸条件幅值 v3

## 版本和授权

在服务器独立目录使用 Train 结构留出选出的 K1+A2。拟合、独立目标复算和重放工具均绑定 76607dddcbff8dc741384989661f35582e10f7dd。运行时代码及模型身份取该执行版，归档提交另行绑定实际产物。历史 v2 保留在原目录。[模型与单位](GP_ARD_AND_SIZE_CONDITIONED_AMPLITUDE_REPORT.md) · [留簇实测](../../reports/deep_learning_pretraining_readiness/final/GP_CROSS_VALIDATION_REPORT.md)

- [正式输入](../../configs/deep_learning_competition/formal/launch_prepare_v3.json)和[签核计划](../../configs/deep_learning_competition/formal/plan_prepare_v3.json)使用 ger_frozen_20261206_v3_ard。B/E/G 配置与 protocol.json 的原始摘要保持锁定。旧版仅供追溯。
- [启动验收记录](../../reports/deep_learning_pretraining_readiness/final/gp_v3/FINAL_TRAINING_READINESS.json)固定执行版、输入清单和实际 complete.json；[公共产物签封](../../reports/deep_learning_pretraining_readiness/final/gp_v3/PREPARE_HASH_MANIFEST.json)绑定各折文件。签核前将配置和签封的摘要与归档比对。每次审批取对应架构的新审核摘要，签署文件含 owner、rationale、approval_sha256，存放在控制目录。训练和 Test 分开授权。
- 共享拟合已执行。禁止再次调度旧 prepare 或空目录预检。复核使用已生成产物。以下启动命令仅在负责人签核后执行。未授权阶段不执行 run。

## 只读复核

```bash
P=/home/ubuntu/robot_research/Multi-source_error_decomposition
# PUBLICATION 取含 gp_v3 签封与最终验收 JSON 的已核验归档发布目录。
: "${PUBLICATION:?Set verified publication release directory}"
RELEASE=$P/code/releases/76607dddcbff8dc741384989661f35582e10f7dd
AUD=$RELEASE/scripts/audit_train_only.py
cd "$RELEASE" || exit 1
export PYTHONPATH="$RELEASE" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
W=/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_formal/ger_frozen_20261206_v3_ard
CTRL="${W}_control"
SEAL="$PUBLICATION/reports/deep_learning_pretraining_readiness/final/gp_v3/PREPARE_HASH_MANIFEST.json"
F=configs/deep_learning_competition/formal
PLAN="$F/plan_prepare_v3.json"
python -B "$AUD" --seal "$SEAL" --output "$CTRL/recheck_$(date +%s%N).json" || exit 1
```

复核入口按拟合版本重新载入名义资产、核、物理先验与折分组，校验哈希链和签封一致性。初次签发重放筛选回执。作业期间各模型输出位于 W 下，控制记录在其外。仅当输出未占用时签发新作业；恢复沿用原签名清单和运行身份。已发布的独立公共拟合入口是 `python -B -m src.model_competition.train_only`，四个范围使用 CPU。既有公共结果使用只读复核即可。

## 逐架构签核

先 B、E，资源允许时并行。G 等待 B 的 V1_COMPLETE 及所有命中权重。每次切换 KIND 后重设变量，GPU 取现场有余量的卡。至少留 8 GiB 显存、64 GiB RAM、24 CPU、96 GiB 磁盘，优先避开正在计算的任务。每张卡单独指定 CUDA_VISIBLE_DEVICES，防止 CUDA 初始化其他满载卡。

```bash
KIND=B
GPU=1
export CUDA_VISIBLE_DEVICES="$GPU"
REVIEW="$CTRL/$KIND/review.json"
APPROVAL="$CTRL/$KIND/approval.json"
MANIFEST="$CTRL/$KIND/manifest.json"
python -B -m scripts.build_full_training_manifest --plan "$PLAN" --model "$KIND" --output "$REVIEW"
```

未签发时预期退出码 2，只接受 Owner attestation required 且有审批摘要。G 还须核对 B 的最早共同保留轮、同种子同折权重、补集物理中心。批准后生成不可覆盖的单任务文件。

```bash
python -B -m scripts.build_full_training_manifest --plan "$PLAN" --model "$KIND" --approval "$APPROVAL" --output "$MANIFEST" || exit 1
```

## 授权后启动或恢复

```bash
# PUBLICATION 指向含 FINAL_TRAINING_READINESS.json 的已核验归档发布目录。
python -B "$PUBLICATION/scripts/launch_prepared.py" verify --manifest "$MANIFEST" || exit 1
python -B "$PUBLICATION/scripts/launch_prepared.py" run --manifest "$MANIFEST"
```

单一写入者。恢复前检查同一目录无在跑任务。训练程序加载 complete.json 并在运行身份中锁定其哈希，重新验证全部折输入。每轮按 17、29、43 顺序独立更新主网络和影子，用三个安装外补集对 7,419 个安装生成 X6a，按预算拟合方案 C，保留预测摘要、矩和 stats.json。评分只读取当轮锁定参数。每轮监控 424，每五轮及触发时完整 2,120，至少 15 轮、连续 3 次定期无改进早停，复核邻居。使用 14 坐标、182 保护格和 2,000 次配对 Bootstrap。

## 正式权重产生后的配对验收

在 V1_COMPLETE 后，对每个保留轮及每个种子单独传入 EPOCH、SEED。目标使用新的、已有父目录的服务器归档路径，至少留 64 GiB 可用空间给单次重放。九个任务及多保留轮需要另行核算总容量。未授予 Test 权限。

```bash
python -B "$AUD" --seal "$SEAL" --manifest "$MANIFEST" --seed "$SEED" --epoch "$EPOCH" \
  --output "$CTRL/$KIND/paired_${SEED}_${EPOCH}"
```

该命令只加载已签名的同轮影子，逐安装归档两臂真值、支持预测、创新、键和分组；查询预测共用 X6a 全支持中心。X6a 回放须匹配训练记录。X6b 按构型最多五折独立拟合。审核两臂安装与真值一致、分组隔离、正方差和有符号反馈，输出配对中心方差与 R 交叉矩。失败时阻断配对验收。该入口需未来真实权重进行端到端验证。正式 Validation 的 NLL、覆盖、跨点协方差配对评分和 V2/V4 另行执行。
