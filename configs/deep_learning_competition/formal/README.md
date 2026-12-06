**2026-12-06 Train-only v2**  当前使用 [launch_prepare_v2.json](launch_prepare_v2.json) 和 [plan_prepare_v2.json](plan_prepare_v2.json)，配合[最终权重前置签封](../../../reports/deep_learning_pretraining_readiness/final/FINAL_TRAINING_READINESS.json)。下文为 v1 历史配置说明。

# 正式配置 v1

唯一入口为 launch_manifest.json。上级 B/E/G/F.json 为 screening，旧 launch_review.json 与 phase3_short_final 调度快照为 historical。旧 protocol.json 只供证据重放及兼容读取，正式副本逐字节锁定。plan.json 重放负责人回执，签发派生任务须与正式参数逐项相等。AdamW 固定在 Trainer。每次改动须更换发布 SHA、运行 ID 和空输出根。

commit 引用部署清单的完整 Git SHA，预检核对发布目录名、清单和每个 Git 文件的 SHA-256。归档回执另存解析后的 SHA，避免在提交内容中自引用提交哈希。负责人签名在独立控制目录，签发与恢复均绑定该版本。仅接受外部签名后的单模型清单。Test 禁止。
