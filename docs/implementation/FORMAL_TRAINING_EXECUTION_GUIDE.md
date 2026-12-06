# 全量训练执行手册

## 版本、输入和签核

[封版协议](../experiments/DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md)对应 `215a2207640f4ee18c26ccd6722dc08c94e4924d`。本批诊断执行版为 `90c0c126864346339fdcdd3fa15f28f8d058edd5`，正式执行版取[最终预检回执](../../reports/deep_learning_pretraining_readiness/final/FINAL_PREFLIGHT_REPORT.json)的 `commit`，与诊断权重来源分别记录。发布后用项目三端核对工具确认部署目录和配置摘要。下列命令供服务器 Linux 环境使用，正式 prepare 和 run 均等待负责人验收。Test 需要另行授权。

- `RELEASE` 指向通过核对的 `/home/ubuntu/robot_research/Multi-source_error_decomposition/code/releases/<commit>`，命令在该目录执行。训练、恢复和签核均绑定同一正式执行版。只归档报告的提交无需切换执行版。
- `RUN=/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_pretraining_readiness/phase3_short_20261205_2320`。重新拟合 212 安装主范围和三个影子补集的核与物理前置。旧目录 `dl_20261205_9da68dc` 已因调度问题停用。`dl_20261205_02f6a7b` 的长程试验保留独立回执，退出新一轮配置比较。
- [核查计划](../../configs/deep_learning_competition/formal/plan.json)给出数据、四族筛选、测量、F 门槛、留一敏感性和工作区路径。本次使用 2026-12-05 23:17 经负责人要求缩短的 Phase 3 协议。每型取原 16 个诊断安装的前 4 个，共 212。初筛 3 轮，精搜 6 轮，每轮监控 424，两个阶段各配置终点完整 2,120。LOO 取 Train 和 Validation 每型各 1 个。短轨迹不足以判断 15 轮平台，正式上限统一沿用默认 60 轮。正式 Train 7,419、探针 848、三种子和正式早停按封版执行。所有入选架构复用同一 plan，`--model` 显式指定目标，审批摘要绑定实际模型和完整配置。为每次签署指定全新的审查输出名。所有服务器侧计划、批准文件和依赖按原路径保存。

## 本批次验收入口

在发布目录用下列命令做初次预检。使用 -B 防止字节码污染只读发布树。预检输出 JSON 到终端，失败时以非零状态退出。签核和日志放到运行根以外，首次预检要求运行根不存在。正式恢复走签名入口，重新核验环境、文件、可见 GPU 0 和原运行身份。仅在另行批准后签发，下面的历史诊断命令仅供追溯。

```bash
python -B -m src.model_competition.full_training preflight --config configs/deep_learning_competition/formal/launch_manifest.json
```


[核验后的调度清单](../../configs/deep_learning_competition/formal/launch_manifest.json)列出 B、E、G 的正式配置与输出目录。F 已退出。下列环境变量用于验收后签发。先选择 B 或 E 和实际可用的 GPU。负责人须将签核 JSON 放在对应 APPROVAL 路径，保持每份文件独立。G 在 B 的三种子 V1 就绪后生成新的 REVIEW，再对其摘要签署。复用同一执行版和签署文件恢复时沿用已有 MANIFEST，只更新日志目录。

```bash
RELEASE=/home/ubuntu/robot_research/Multi-source_error_decomposition/code/releases/7476c37b7943ff20af6f97f3c6044ed489cd52b2
cd "$RELEASE" || exit 1
PLAN=configs/deep_learning_competition/formal/plan.json
KIND=B
GPU=0
CONTROL=/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_formal/ger_frozen_20261206_v1_control
APPROVAL="$CONTROL/$KIND/approval.json"
REVIEW="$CONTROL/$KIND/review.json"
MANIFEST="$CONTROL/$KIND/manifest.json"
LOG="$CONTROL/$KIND/logs"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

既有诊断和准入快照已完成。验收后直接使用下文“审查与授权后启动”的签发、核验和启动命令。每个模型各执行一次签发和核验，共享 prepare 仅由 B 执行，E 等待其完成后直接 run，G 还需等待 B/v1.json。诊断命令供追溯，原运行目录和报告目录均已占用。

## 历史诊断命令（封版后跳过）

诊断使用发布版的 `scripts/run_neural_pilot_stage.py`。相同试验保持 trials、训练 SHA、补集、评分参考、回退和种子一致，重试使用全新 output。读取已闭合轮次并核验文件，未闭合轮次从上个完整轮重做。每个 GPU 仅分派一个持锁任务，启动前核对显存、磁盘与其他计算任务。每一阶段保留外层 run_recorded 日志和内层各配置回执。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
RUN=/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_pretraining_readiness/phase3_short_20261205_2320
DATA=/home/ubuntu/robot_research/Multi-source_error_decomposition/datasets/generated/ger_v5_3_2_formal_repeat_shared_cb0c5719
HISTORY=/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/model_competition/ger_20261204_48dafda
common=(--dataset "$DATA" --inputs "$RUN/prerequisites" --prepared "$RUN/prep1")
stage=(--history "$HISTORY" --trials "$RUN/trials" --workers 24)
python -B scripts/run_neural_pilot_stage.py "${common[@]}" "${stage[@]}" \
  --kind B --gpu 1 --output "$RUN/refineB1" --selection "$RUN/screenB1/choice/result.json"
```

初筛省略 `--selection`。E、F 改架构标识、GPU、目录和选择文件。G 两阶段及留一均追加 `--fallback` 指向精搜 B 选定的 checkpoint 目录。每次先查 choice/result.json 的 decision.review。超过名额的真实取舍由负责人提供 `owner`、`rationale`、`choice_sha256` 和包含已保留项的完整 `selected` 配置 SHA 数组，初筛两个、精搜一个。解析在清单工具发布版执行，生成新的 selection 文件并同步 plan。原 decision 和授权都留档。

```bash
python -B -m scripts.build_full_training_manifest --resolve "$CHOICE" \
  --trials "$RUN/trials" --approval "$OWNER_CHOICE" --output "$RESOLVED"
```

门槛及留一探针回到诊断执行版。F 必须有匹配 E 和必要 F7 的实际结果。若匹配试验正在其他队列执行，等其闭合再补缺。只有 promote 进入正式候选，exit 保留证据，owner_review_F7 暂停待审。每个晋级架构都要执行留一，示例如下。

```bash
CUDA_VISIBLE_DEVICES=2 python -B -m src.model_competition.anp_gate "${common[@]}" \
  --history "$HISTORY" --run-missing --trials "$RUN/trials" --workers 24 \
  --selection "$RUN/manual_refineF1/result.json" --output "$RUN/gateF"
python -B -m src.model_competition.loo_probe "${common[@]}" --workers 24 \
  --selection "$RUN/refineB1/choice/result.json" --output "$RUN/looB"
```

## 审查与授权后启动

在准入工具发布版，从已有文件生成轻量快照。下列 `REPORTS` 使用新的绝对目录，`TEST_SHA` 对应已通过 Linux 全套复测的提交。正式 plan 已绑定有效快照，禁止改写。清单构建会复核阶段端点、权重摘要、诊断曲线、固定 GP、三折和 LOO 配对。缺件或未签核时写 BLOCKED 并退出 2。只有证据完整才有可签的 approval_sha256。负责人记录 owner、rationale 及该摘要。签核记录按摘要绑定，身份由项目审批流程确认。

```bash
PLAN=configs/deep_learning_competition/formal/plan.json
python -B scripts/summarize_neural_readiness.py --run "$RUN" --output "$REPORTS" --test-sha "$TEST_SHA" --plan "$PLAN"
python -B scripts/export_pilot_choices.py --plan "$PLAN" --output "$CHOICES"
python -B -m scripts.build_full_training_manifest --preflight "$PLAN" --output "$SCHEDULE"
python -B -m scripts.build_full_training_manifest --plan "$PLAN" --model "$KIND" --output "$REVIEW"
```

快照 CSV 的 decision 记录原始自动选择，resolved_decision 对应含授权取舍的最终选择。预检会重放所有配置比较、核验完整证据并输出任务依赖、参数与 SHA。预检结果不能传给训练入口。B、E 均按新发布版重新生成 REVIEW 并读取审批摘要。G 在正式 B 完成后再运行单模型审查命令，绑定实际权重。单模型审查缺签名时按预期返回 2，须核对 reason 为 Owner attestation required 及对应摘要。每次签名为保存在发布目录外的新 JSON 文件，字段为 owner、rationale、approval_sha256，保留原件供每次恢复验证。

以下为**验收通过后**的操作。每个架构单独签发，先 B，共享前置就绪后 E 可与 B 并行。B 的 v1.json 和保留共同轮相应三种子主权重及影子必须就位，才能签发 G。清单、日志均放在运行输出目录外。prepare 对同一版本共享前置只执行一次。每个作业使用独立记录目录。切换模型时同步更换 APPROVAL、MANIFEST、GPU、LOG 和 KIND。

```bash
python -B -m scripts.build_full_training_manifest --plan "$PLAN" --model "$KIND" --approval "$APPROVAL" --output "$MANIFEST" || exit 1
python -B -m scripts.build_full_training_manifest --verify "$MANIFEST" || exit 1
export CUDA_VISIBLE_DEVICES="$GPU" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
wrapper=(python -B scripts/run_recorded.py --release "$RELEASE"
  --config configs/deep_learning_competition/formal/protocol.json
  --config "configs/deep_learning_competition/formal/$KIND.json" --config configs/split_manifest_v531.json)
if [ "$KIND" = B ]; then
  "${wrapper[@]}" --record-directory "$LOG/prepare" -- python -B -m src.model_competition.full_training prepare --manifest "$MANIFEST" || exit 1
fi
"${wrapper[@]}" --record-directory "$LOG/run" -- python -B -m src.model_competition.full_training run --manifest "$MANIFEST"
```

恢复时使用原已签 MANIFEST，确认没有同一输出的活跃写进程，换新 LOG 再执行 run。逐个复验 monitor、full 事件和三个种子。缺失、失败或哈希不符均停在对应事件。最终 v1.json 仅闭合三种子 V1，后续 Phase 5/6 仍须执行必要消融、V2/V4 和独立冻结。
