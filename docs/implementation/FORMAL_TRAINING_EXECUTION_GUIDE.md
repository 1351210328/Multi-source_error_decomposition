# B/E/G 正式训练执行手册

当前唯一正式入口为 `python -B scripts/auto_train_phase1.py start`。在已验收的 Linux 发布目录执行。20 轮运行的 B/E 固定在物理索引 2/3，运行 ID 为 `ger_phase1_auto17_512_v4_ep20_gpu34_20261207_01`。首次由负责人确认本次运行授权；后台进程写入 PID 和 ACTIVE 状态后即可断开 SSH。日常操作分别使用 `dry-run`、`status`、`stop` 和 `resume`。[自动调度操作手册](AUTO_TRAINING_ORCHESTRATOR.md) · [单种子 512 训练计划](PHASE1_TRAINING_PLAN.md)

执行顺序为 v4 前置指纹核验、B/E 并行、B-17 完整 V1 选权、G 绑定对应权重、三模型完整 Validation 比较、权重冻结或负责人审阅。Test 保持封存。

## 历史手动与三种子操作（superseded / not_for_launch）

<details>
<summary>展开旧不可变版本的历史复现命令</summary>


从最终发布清单的 `execution_commit` 进入服务器 `code/releases/<execution_commit>`，设置 `PYTHONPATH=$PWD` 和 `PYTHONDONTWRITEBYTECODE=1`。部署清单、发布目录名以及独立的执行回执必须指向同一提交。GP 生成提交为 `913b440a44f9ab95e5330049724e17061c1f8606`。归档提交发布实际服务器验收记录。[最终发布清单](../../reports/deep_learning_pretraining_readiness/final/FINAL_RELEASE_MANIFEST.json)

## 授权前复核

```bash
cfg=configs/deep_learning_competition/formal/launch_manifest.json
python -B -m src.model_competition.full_training preflight --config "$cfg"
python -B -m src.model_competition.full_training dry-run --config "$cfg"
```

两条命令均核验执行版本、环境、资源、数据和全部 32 个签封文件。每次复算 Train 和 Validation 分片内容摘要，只读取两种 Test 的审计目录。输出队列按架构组织，三个种子的正式选择在同一架构作业内同步。资源紧张时延迟派发。[正式训练清单](../../configs/deep_learning_competition/formal/launch_manifest.json) · [GP v4 签封](../../reports/deep_learning_pretraining_readiness/final/a2_v4/PREPARE_HASH_MANIFEST.json)

## 负责人批准后的签发与恢复

负责人在独立控制目录保存一次书面批准回执，包含 `action=authorize_formal_training`、姓名 `owner`、理由 `rationale`、当前预检输出的 `cohort_sha256` 和 `test_authorized=false`。静态清单内两个授权布尔值均保持 false。本次发布没有签发批准回执。

以下命令用于未来授权后的单架构调度。设置 `CONTROL` 为新控制目录，`MODEL` 为 B、E 或 G。B/E 可分批。G 等 B 的 V1_COMPLETE。选择一张满足门槛的 GPU 并用 CUDA_VISIBLE_DEVICES 映射为本进程的 cuda:0。

```bash
python -B -m scripts.build_full_training_manifest --plan "$cfg" --model "$MODEL" \
  --approval "$CONTROL/owner.json" --output "$CONTROL/$MODEL.signed.json"
python -B -m scripts.launch_prepared verify --config "$cfg" --manifest "$CONTROL/$MODEL.signed.json"
python -B -m scripts.launch_prepared run --config "$cfg" --manifest "$CONTROL/$MODEL.signed.json"
```

签发阶段要求目标目录为空缺。恢复时使用原批准回执和原签发任务，跳过签发步骤；启动器核对原身份、事件和权重摘要。每个架构只调度一个作业，异常退出后由负责人核查失败日志再恢复。发布、配置或执行命名空间变更须重新签封。历史 v1/v2 及 v3 prepare 的清单均为 historical / superseded / not_for_launch。

## 依赖、评分与冻结顺序

1. 复算四个范围的输入、C 物理中心和图统计。检查公开尺度、六维 ARD、A2 和固定的 0.3。方案 C 使用请求的六轴标准差归一化。
2. 在 7,419 个 Train 安装上独立训练 B/E 的 17、29、43。每个 Epoch 用对应折外权重估计 X6a，记录权重、种子、折、配置、GP 签封、轮次和统计文件。
3. 每轮监控 424 个 Validation 安装，每五轮完整 V1 覆盖 2,120 个。最少 15 轮，连续三次完整 V1 无有效改进后早停。复核候选和相邻轮次；14 个比较坐标、182 个保护格、安装级配对 Bootstrap 2,000 次。
4. B 完成 V1 后选最早共同保留 Epoch。G 使用相同种子与折的四套 B 权重，签发时核对完整 V1 记录、权重及配置 SHA、C 图统计和 GP 签封。执行 G 的三个种子。F 退出，A/C/D 保留历史结果。
5. 在保留检查点上独立运行 X6b 构型分组五折配对诊断及必要消融。配对重放入口为 `python -B -m scripts.audit_train_only --manifest <signed> --seal reports/deep_learning_pretraining_readiness/final/a2_v4/PREPARE_HASH_MANIFEST.json --seed <seed> --epoch <epoch> --output <new-directory>`。
6. 入围模型执行完整 V2/V4，按冻结的 Validation 规则选模并冻结权重、概率参数及评价版本。Test-ID/Test-OOD 另行申请授权。

</details>
