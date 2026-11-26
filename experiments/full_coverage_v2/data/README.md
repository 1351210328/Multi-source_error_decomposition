# 全量观测行任务和消费凭据

固定数据入口为 production/strict_v1。原始观测行主键由物理安装 ID 和 CSV 零基行号组成。冻结清单 standard4300.jsonl 的 SHA-256 为 de7e2b38b5f3bcb4617636d420fb793d7d922e0b653f1d752d2191e8445d8762。帧转换沿用带 16 个原生反事实状态的基座视图。正式数据按原始安装划分。

| 分区 | 独立安装 | 原始观测行 |
|---|---:|---:|
| train | 3,013 | 6,024,995 |
| development | 433 | 865,685 |
| calibration | 427 | 853,060 |
| test | 427 | 855,965 |
| 合计 | 4,300 | 8,599,705 |

## 模型读取

在服务器使用 genshin，先把 experiments/full_coverage_v2 加入模块搜索路径。

    from data.full_coverage import open_scene, scene_ids
    from data.coverage import CoverageRecorder

    fid = scene_ids("development")[0]
    scene = open_scene(fid, frame="scene", expected_split="development")
    episode_a, episode_b = scene.episodes(
        n_support=32, seed=41, profile="mixed", missing_rate=0.5, support_poses=16
    )
    for ep in (episode_a, episode_b):
        for task in ep.iter_tasks(chunk_size=128):
            predictions = model(task["inputs"])
            evaluate(predictions, task["targets"])

- 近邻组采用六轴周期角差逐轴均不超过 0.5° 的连通分量。同姿态或相邻连通姿态的全部质量和重复观测组成同一组。每折的查询只抽取整组。支持预算为 8、16、32、64 条记录，可以指定支持来自多少个不同姿态组。选中组可提供的独特记录数必须足够。查询在分成小块前打乱。
- 第一折从 A 组抽指定条数的支持，其余姿态组 B 全部作查询。第二折从 B 组选支持，A 内全部记录作查询。两折合起来每一行恰好获得一次查询监督，每一支持行也在另一折得到查询监督。每折给支持的只是预算内的行，处于同姿态的其余兄弟行与支持共同留出。
- 两种帧名为 scene 和 actual_base，同一物理安装、种子和姿态预算产生相同的行角色。两帧保留各自的目标位姿、实际观测和逐来源标签。基座视图的参数补全真值继续采用原始安装参数定义。
- 同一任务维护五个共享负载组，匿名标记仅表达等组关系。场景掩码、支持掩码和负载组值在全部查询块之间固定，改变查询子集与顺序时均可复用。不向模型暴露原始档序、行号、场景标识或来源字段。
- ep.context() 是跨查询块复用的支持、名义结构、共享负载和补全标注。请将返回对象作为只读数据。ep.task(row_ids) 返回独立的完整官方兼容字典。ep.numeric(row_ids) 返回分开的公开查询数组、监督数组和行号，适合批处理。模型独占 inputs；targets 用于损失和评分；metadata 提供来源。
- 位置监督可按 total_position_mean_mm 或 total_position_observed_mm 选择，分别对应条件均值和带噪单次观测。每个来源的位置使用条件均值。姿态采用旋转向量（度）。逐来源次序为安装、关节、负载、未知。协方差压成 xx, yy, zz, xy, xz, yz（平方毫米）。基座系分别给出未知贡献的归因协方差和观测噪声协方差。可补全字段及其观测、真值和监督掩码归入 targets.completion。
- 代码按进程缓存冻结后的二进制表。在热路径中，按需构建一个安装的数值数组，按块按行抽取。原生数据文件维持冻结版本。

## 实际运行登记

同一组模型权重、一次遍历、一个分区和一个评价协议使用一个独立账本目录。每个并行写进程使用唯一 worker 名。梯度训练在优化成功后登记；评分在前向与本块指标累积成功后登记。每个实际成功的优化步/安装/折/块，要有全局唯一、重试时稳定的 event_id。

    with CoverageRecorder(ledger_directory, worker="rank_0") as recorder:
        # 在本块模型运算 / 优化成功后，传入实际使用的零基原始行号。
        recorder.record(ep, consumed_query_rows, event_id)

从进程池取得字典时也可用 recorder.record_task(task, event_id)。它对照原始映射重新生成这批输入、监督和来源信息，逐字段核查。高速路径 record 要求调用方把实际已经消费的行交给记录器；核查模型调用与登记顺序应同时审阅训练入口。相同事件的相同记录可幂等重交，不同事件重复消费的行会使相应遍历失败。进程正常退出会关闭 SQLite 写入回执。

## 核验已完成的遍历

在项目根目录运行，使用 genshin 的 Python。审计只读取已完成账本、冻结指纹和压缩行/姿态组结构。核算单一训练遍历的示例为

    python experiments/full_coverage_v2/data/coverage.py <运行账本目录> --split train --frames either --workers 8 --output <覆盖报告.json>

缺省要求该分区的全部安装。子集技术检验需显式传入 --ids-file，其报告会标成 explicit_subset。--frames either 允许单次遍历的不同安装使用不同参考系；both 要求每个安装在两个参考系各完成整套角色互换，且角色计划对齐。scene 或 actual_base 强制指定该次遍历的参考系。多预算、多随机抽样或多缺失条件的多次评分使用独立账本。诊断进行中的账本用 --allow-open --workers 1；最终证据要求所有写入已关闭。

按多个运行、轮次和分区批量编制报告使用 audit_passes.py。输入 JSON 的 passes 是对象列表，每项指定 name、相对项目根的 directory、split、frames。例如一个条目可命名为 candidate_epoch1 并指向该候选的 coverage/epoch_1。此命令仅核验已经产生的收据。

    python experiments/full_coverage_v2/data/audit_passes.py <遍历列表.json> <报告目录> --workers 8 --require-all-splits

每个遍历独立复现跨折安排、核对已投入模型的行、检查支持/查询姿态隔离。报告给出各参考系行曝光、唯一物理行数、跨帧重叠、遗漏、重复、跨折遗漏支持行和事件级内容指纹。多个模型、轮次或参考系共享的原始观测，在整体分区分母中只计一次。批量命令默认允许输入部分分区，--require-all-splits 要求四个分区都有完整收据。

## 可复核的证据

- check_structure.py 仅读取全体安装的冻结结构索引，核验不同预算和支持姿态设置下原始行角色互换。输出 selfcheck/structural_population.json，表示数据准备和分区覆盖能力。
- check_equivalence.py 在三个开发安装对比独立解析的原始 CSV、官方任务适配器和本模块的全部公开及监督字段；原始 CSV、基座侧 16 个反事实对应的文件指纹均经过验证。结果见 selfcheck/equivalence.json。
- check_receipts.py 对两个开发安装运行已冻结 839 安装模型实际前向，检查两种参考系、原始行数、事件重投和各类失败例。结果见 selfcheck/receipt_tests.json。这些前向仅服务于接口验收。
- selfcheck/pilot_control_audit.json 和 selfcheck/pilot_simplex_audit.json 来自两个真实优化先导作业，每个作业有 4 个训练安装、7,795 条原始行。正式训练及评价另以其自身已关闭的优化/评分收据验收。

## 训练权重和最终评分的对应

watch_products.py 从 runs/coverage_* 自动发现已完成的训练轮次，从 virtual 中发现开发、校准和测试的完整评分成品。它核查注册的实际权重 SHA、模型代码文件指纹、评分适配器快照、每个安装的评分文件指纹及实际账本。支持种子、输入缺失配置、预算和姿态数逐安装与该次冻结协议重放比较。先导评分使用独立目录，仅用于技术核对。

    python experiments/full_coverage_v2/data/watch_products.py --workers 6

追加 --watch --interval 45 可持续监听新成品，--run-pattern 用于选择训练目录。运行登记汇总写入 data/runtime_audit/products_status.json。被选中的权重和某个 preset 具备全部四个分区的凭据后，生成 selected_four_splits_<preset>.json。该报告给出原始行总数、四份独立账本的指纹、训练和评分的代码关系以及选模记录的指纹。训练侧的记录表明这批查询行参与产生指定权重的梯度更新；另外三个分区的记录表明同一个冻结权重实际执行了逐行预测。单个父安装在跨分区总数中只出现一次。
