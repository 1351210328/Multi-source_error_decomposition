# 第一阶段自动训练调度器

当前宽网络配置处于暂停状态，尚未部署或启动。[本次修改](PHASE1_WIDE512.md)。以下操作示例及目录来自此前已暂停的窄网络，历史服务器执行版本为 `9e846b948c967944eccacfe7948006f473ef47b8`。进入该不可变发布目录，使用发布验收所用的 Python 环境。首次正式启动需要负责人对本次运行的明确授权。交互式 `start` 会显示运行 ID 与提交前缀，只有输入完整授权文字才生成独立回执。无终端的作业要求负责人事先签发等价回执。静态清单的两个授权布尔值始终为 false。[启动脚本](../../scripts/auto_train_phase1.py) · [权威清单](../../configs/deep_learning_competition/formal/launch_manifest.json)

```bash
cd /home/ubuntu/robot_research/Multi-source_error_decomposition/code/releases/9e846b948c967944eccacfe7948006f473ef47b8
python -B scripts/auto_train_phase1.py dry-run
python -B scripts/auto_train_phase1.py start
python -B scripts/auto_train_phase1.py status
python -B scripts/auto_train_phase1.py stop
python -B scripts/auto_train_phase1.py resume
```

每条是独立的操作命令。通常只执行一次 `start`。父进程等待后台守护进程获得独占锁、落盘运行身份和 PID、写出 ACTIVE 状态，然后检查子进程仍然存活才返回。关闭终端后，守护进程和各模型包装进程均在独立的 Linux session 中运行，标准输入接 /dev/null，日志写入文件。单模型进程直接调用 `src.model_competition.phase1 run`。它会重新校验发布清单、32 个 GP/物理前置文件、数据指纹和批准回执。

## 资源准入

每 30 秒通过 nvidia-smi 查询卡的物理 UUID、型号、空闲显存、利用率和计算进程，遵守已有 CUDA 可见设备限制。本轮只允许物理索引 2、3（第 3、4 张卡）。本队列每个 UUID 同时只运行一个模型，CPU 评分时保留租约。B/E 首次派发要求各自指定卡同时采样为 0% 且各有至少 8192 MiB 可用显存。按照本次授权，驻留计算进程列入记录；只要采样利用率为 0%，它们本身不阻止派发。短程 Torch 峰值约 B 126、E 210、G 328 MiB，8 GiB 门槛继承发布下限，覆盖驱动、工作区和波动。调度器只启动本项目子进程，不操作外部进程。

按进程亲和性对 /proc/stat 采样计算空闲核当量，结合 /proc/meminfo 和运行盘剩余空间。为适应共享机，每个模型使用 8 个 CPU 评分工作进程，预算 8 核、64 GiB RAM、16 GiB 输出增量，并另留 96 GiB 磁盘余量。在相同采样周期扣除运行中任务和新分配额度。启动训练子进程前通过同一门槛再检查一次，资源变化则退回排队。共享服务器上的其他用户仍可在检查后占用设备，此调度器不抢占外部进程。[资源检测和分配](../../src/model_competition/scheduler_resources.py)

## 依赖、状态与恢复

初始 B/E 均可派发。G 等待本次 B 的 V1_COMPLETE，在最早保留 Epoch 核验 seed 17、主及三个同折检查点、实际权重字节、B 配置、GP v4 和 C 图回执。G 启动前再复核一次。B 失败时记录 G 的依赖取消原因，E 独立继续。三张卡时第三张没有独立模型可运行。

训练输出根目录在 `deep_learning_formal/ger_phase1_auto17_512_v4_ep20_gpu34_20261207_01/`。相邻的 `_scheduler/` 目录含 `orchestrator_state.json`、调度日志、事件、进程身份和每模型每次尝试的日志、资源快照、训练 PID 及结束回执。模型目录保存原训练器的每轮检查点、评分、概率统计和 SHA-256。人工查看现场用 `status`。状态记录区分 PENDING、WAITING_FOR_GPU、WAITING_FOR_DEPENDENCY、RUNNING、COMPLETED、FAILED、CANCELLED。

- `stop` 关闭后续派发，将等待任务标为 CANCELLED；已运行的模型继续到自身 V1 结束并保存结果。暂停期间由工作进程写结束回执，`status` 可读取，`resume` 将回执并入统一状态。
- 调度器中断或主机重启后，在同一不可变发布目录执行 `resume`。持久身份包括运行 ID、发布提交和协议哈希。两级 flock 和由训练子进程继承的租约防止重复运行。PID 与启动时钟、系统 boot ID 联合识别。
- 异常中断的轮次从上一完整事件重放，保留旧尝试文件夹。已经报告 FAILED 的应用错误需要先检查 `error.log`，确认后才可执行 `resume --retry-failed`。已完成的模型不会因此重训。
- 三份 V1 回执齐全后，在 `comparison/` 原子发布结果 CSV、检查点哈希、配对统计 JSON 和 Markdown 报告。若调度器在结果发布后退出，恢复时复核回执和文件摘要。多模型仍处于经验 Pareto 前沿或受配对统计保护时，结果标为 OWNER_REVIEW，队列至此结束。[最终评分器](../../src/model_competition/phase1_report.py)

无人值守环境下的批准回执路径由 `dry-run` 给出。其五个字段为 `action=authorize_phase1_training`、`execution_commit`、`protocol_sha256`、`run_id` 和 `test_authorized=false`。前三项身份值中的执行提交和协议哈希、以及运行 ID 均可在 dry-run 的 identity 中核对。旧发布的回执不能授权新运行。
