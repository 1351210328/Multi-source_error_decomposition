# 全量训练执行手册

## 版本、输入和签核

[封版协议](../experiments/DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md)对应 `215a2207640f4ee18c26ccd6722dc08c94e4924d`。本批诊断执行版为 `02f6a7bb5da6a815d5a618aa756dd7b733fba252`，清单构建与准入检查版为 `a5134dcc8c13b2bda274ec4fcd77cf9280ba6f82`。发布后用项目三端核对工具确认部署目录和配置摘要。下列命令供服务器 Linux 环境使用，正式 prepare 和 run 均等待负责人验收。Test 需要另行授权。

- `RELEASE` 指向通过核对的 `/home/ubuntu/robot_research/Multi-source_error_decomposition/code/releases/<commit>`，命令在该目录执行。训练、恢复和签核均绑定同一正式执行版。只归档报告的提交无需切换执行版。
- `RUN=/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_pretraining_readiness/dl_20261205_02f6a7b`。保留最早两个提交的只读前置和参考，按字节核对副本。旧目录 `dl_20261205_9da68dc` 下的初筛已中断，训练结果全数排除。
- [核查计划](../../configs/deep_learning_competition/launch_review.json)给出数据、四族筛选、测量、F 门槛、留一敏感性和工作区路径。初次快照用于核对阻断原因。筛选完成后用新快照路径和实际回执生成各族独立 plan，配置由 GitHub 发布。为每次签署指定全新的审查输出名。所有服务器侧计划、批准文件和依赖按原路径保存。

## 诊断续跑和取舍

诊断使用发布版的 `scripts/run_neural_pilot_stage.py`。相同试验保持 trials、训练 SHA、补集、评分参考、回退和种子一致，重试使用全新 output。读取已闭合轮次并核验文件，未闭合轮次从上个完整轮重做。每个 GPU 仅分派一个持锁任务，启动前核对显存、磁盘与其他计算任务。每一阶段保留外层 run_recorded 日志和内层各配置回执。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
RUN=/mnt/sda/ubuntu/isaac-sim-development/Multi-source_error_decomposition/deep_learning_pretraining_readiness/dl_20261205_02f6a7b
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
  --selection "$RUN/refineF1/choice/result.json" --output "$RUN/gateF"
python -B -m src.model_competition.loo_probe "${common[@]}" --workers 24 \
  --selection "$RUN/refineB1/choice/result.json" --output "$RUN/looB"
```

## 审查与授权后启动

在准入工具发布版，从已有文件生成轻量快照。下列 `REPORTS` 使用新的绝对目录，`TEST_SHA` 对应已通过 Linux 全套复测的提交。将 plan 中 reports 指向该快照。清单构建会复核阶段端点、权重摘要、诊断曲线、固定 GP、三折和 LOO 配对。缺件或未签核时写 BLOCKED 并退出 2。只有证据完整才有可签的 approval_sha256。负责人记录 owner、rationale 及该摘要。签核记录按摘要绑定，身份由项目审批流程确认。

```bash
python -B scripts/summarize_neural_readiness.py --run "$RUN" --output "$REPORTS" --test-sha "$TEST_SHA"
python -B -m scripts.build_full_training_manifest --plan "$PLAN" --output "$REVIEW"
```

以下为**验收通过后**的操作。每个架构单独签发，先 B，E 和晋级 F 可在资源允许时并行。B 的 v1.json 和保留共同轮相应三种子主权重及影子必须就位，才能签发 G。清单、日志均放在运行输出目录外。prepare 对同一版本共享前置只执行一次。每个作业使用独立记录目录。切换模型时同步更换 PLAN、APPROVAL、MANIFEST、GPU、LOG 和 KIND。

```bash
python -B -m scripts.build_full_training_manifest --plan "$PLAN" --approval "$APPROVAL" --output "$MANIFEST"
python -B -m scripts.build_full_training_manifest --verify "$MANIFEST"
export CUDA_VISIBLE_DEVICES="$GPU"
wrapper=(python -B scripts/run_recorded.py --release "$RELEASE"
  --config configs/deep_learning_competition/protocol.json
  --config "configs/deep_learning_competition/$KIND.json" --config configs/split_manifest_v531.json)
"${wrapper[@]}" --record-directory "$LOG/prepare" -- python -B -m src.model_competition.full_training prepare --manifest "$MANIFEST"
"${wrapper[@]}" --record-directory "$LOG/run" -- python -B -m src.model_competition.full_training run --manifest "$MANIFEST"
```

恢复时使用原已签 MANIFEST，确认没有同一输出的活跃写进程，换新 LOG 再执行 run。逐个复验 monitor、full 事件和三个种子。缺失、失败或哈希不符均停在对应事件。最终 v1.json 仅闭合三种子 V1，后续 Phase 5/6 仍须执行必要消融、V2/V4 和独立冻结。
