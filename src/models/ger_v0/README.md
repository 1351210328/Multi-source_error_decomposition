# G/E/R 完整基线 V0

冻结任务与字段见[正式实验设计](../../../docs/experiments/EXPERIMENTAL_DESIGN.md)，后续阶段见[方法研究方案](../../../docs/design/MODEL_METHOD_RESEARCH_PLAN.md)。本实现只读正式数据，支持 A/B 的首轮混合总观测条件化。V0 主模型的 G/E 来自各自监督回归，支持集不会改变 G/E 预测或把未解释的安装偏移分配给来源。V8/V9 无运行依赖。

## 模型和观测

对同一套公开特征 $x$，独立拟合岭回归 $g=x^\top W_G$、$e=x^\top W_E$，各六轴。特征包括关节正余弦、名义 TCP/法兰、可见链变换及轴、名义段长、关节行程、质量属性、负载及其与构型的交叉项。占位值为 Train 标准化中心，对应掩码仍为假；空载与未知负载分别编码。无可见度版本共享同一特征顺序和系数。输入白名单拒绝外加的型号、安装和真值字段。后续阶段的物理参数应分成 $z_G,z_E$，其四态响应允许 G/E 各自含跨块贡献。本模块没有潜在物理参数估计。

GP 采用
$K_{kk'}(q,p)=k_{3/2}(\|u(q)-u(p)\|_2;\ell) B[(1-\eta)I+\eta\mathbf1\mathbf1^\top]_{kk'}$。
$B$ 为对角矩阵，平移三轴共享一个方差、旋转三轴共享另一个。针对行程可见与缺失，$u$ 分别用行程宽度或 Train 的关节标准差缩放。两个视图各用 Train 的安装级 $\mathrm{R}[q,\text{repeat},6]$ 估计 $\ell,\eta,B$；生产参数不参与模型初始化或预测。训练跨安装汇总，每安装使用唯一构型、三次相关重复和无负载副本的源标签。默认从 128 个 Train 安装等模型轮转抽取，每安装取 64 个构型，把三轮共同与对比方向分解后以 profile likelihood 拟合。拟合目标对每个安装按构型数归一化，记录收敛状态和估计值。

支持行 $i$ 在构型 $q_i$，令 $m_i=g_i+e_i$。支持创新
$d_i=o_i-h_i(m_i)\simeq H_i(r_1(q_i)+b(q_i)+\epsilon_i)$。
$b(q)$ 为同构型跨负载共享的系统错差，$\epsilon_i$ 为行级错差，均用在 Train 内以整安装留出预测得到的 G/E 系统残差估计对角尺度。它们是模型误差近似，不是合成测量噪声，也不是重新估计的物理来源。全位姿通过 $\operatorname{chartLog}(T_{\rm obs}T_{00}^{-1})$ 使用六维观测；仅旋转用相对旋转向量；仅位置用 $1000(\operatorname{chartExp}(\xi)T_{00}-T_{00})_{1:3,4}$ 的真实世界系 TCP 平移差，并在 $m_i$ 处用中心差分求 $H_i$。局部高斯近似适用于小的支持创新及姿态误差，远离旋转主值切面。合成测试对带力臂的非零姿态检查了微扰精度。正式库各姿态与预算的偏差仍需 Train/Validation 试跑审计。

实现按构型对白化观测累积 $H^\top\Omega^{-1}H$ 和 $H^\top\Omega^{-1}d$，其中行级 $\Omega$ 为投影后的 $\epsilon_i$ 协方差。保留相对特征值大于 $10^{-12}$ 的观测方向，将每个支持构型压缩为最多 6 个方向。给定压缩观测 $s$ 与其协方差 $V$，R 的条件矩为
$\mu=K_{Ps}V^{-1}s,\ C=K_{PP}-K_{Ps}V^{-1}K_{sP}$。
A/B 复用首轮支持因子，B 的交叉项乘学习得到的 $\eta$。同构型各负载只共享一个 R 向量。实现缓存协方差的低秩减项，按同一模型联合矩阵计算边际、任意有序子块、联合密度和联合采样。完整公有响应包含 `g_hat`、`e_hat`、`r_mean`、`r_cov_marginal`、`r_cov_joint`、`r_distribution` 和 `y_hat`，其中 `y_hat = g_hat + e_hat + r_mean[config_index]`。R 方差针对 R，未包括 Y 的系统预测不确定性。

## 代码与本地验证

| 文件 | 职责 |
|---|---|
| `public.py` | 公有字段验证、特征字典、观测映射与掩码 |
| `data.py` | 核对冻结清单和审计记录，关联 65 个名义资产，读取分片并构造首轮支持与 A/B 查询 |
| `model.py` | 特征标准化、独立 G/E 岭回归、公共推理、模型工件 |
| `probability.py` | 跨轮 Matérn 拟合、按构型压缩条件化、相关高斯密度与采样 |
| `train.py`、`validation.py` | Train 拟合和错差估计，合并 Validation 选型、空间评分及运行记录 |
| `predict.py` | 从模型工件及公有 JSON 读取请求并输出 JSON |
| [配置](../../../configs/ger_v0_baseline.json) | 初始岭系数候选、GP 面板规模、验证预算及视图 |
| [测试](../../../tests/test_ger_v0.py) | 合成训练、合并验证、密集 GP 参照、闭合、广播、顺序、掩码和泄漏检验 |

本地依赖 Python 3.12、NumPy、SciPy；无需 Torch。程序使用的 SciPy API 已在仓库本地研究环境验证。以下在仓库根目录运行，Windows 用 `../.research_venv/Scripts/python.exe` 替换 `python`。

~~~sh
python -B -m unittest discover -s tests -p test_ger_v0.py -v
python -B -m src.models.ger_v0.train --help
python -B -m src.models.ger_v0.predict --help
~~~

正式数据的命令入口为 `python -B -m src.models.ger_v0.train --dataset <已审计正式数据根> --config configs/ger_v0_baseline.json --output <新的服务器运行目录>`。本交付未执行该命令。该入口会核对冻结指纹和分片哈希，只读 7,419 个有效 Train 安装与合并后的 2,120 个 Validation 安装。训练配置和开始时间写入 `started.json`，选中的参数写入 `model.npz`，结论与候选指标写入 `summary.json`，失败记录写入 `failure.json`。模型和完整运行产物不进入 Git。多候选共享同一预先生成的评分块及抽样种子。Validation 记录 NLL、ES、VS、经验协方差误差、覆盖和宽度，结合 G/E/Y 误差选岭系数；无 Validation 拟合步骤。默认用主视图、13 档预算和两折。其他已定义信息视图可用于验证或公有推理，不改变数据切分。按 V2 自定义支持构成的完整实验执行器与最终 Test 汇总脚本留在后续评测工作。

推理命令为 `python -B -m src.models.ger_v0.predict --model <model.npz> --request <公开请求.json> --output <新响应.json>`。该入口不接受数据目录或标签文件。Python 调用 `Model.predict(request).covariance_block(config_indices)` 可取一致的协方差子块，`.field` 可计算密度、分位数与联合样本。

## 本地验收记录

8 项 V0 测试和 14 项同步规范测试通过。V0 检查包括全 13 档预算、与稠密公式一致的 A/B 条件矩、负载广播、查询子块重排、仅位置近似、隐私字段拒绝及小规模合成拟合到命令行推理。只读目录核对确认 65 组名义资产和冻结角色计数。正式数据分片、训练和 Test 得分尚未在此工作中验证。

## 正式训练前的核查

- 以已发布提交在服务器做受控 Train/Validation 小规模试跑，确认各资产的名义字段映射、分片实际读取、数值稳定性和 A/B 条件分布。
- 核对仅 XYZ 时的线性化精度、GP 优化收敛、全查询联合协方差和 512 条支持下的时间与内存。默认多候选和全预算 Validation 尚未做服务器耗时基准。
- 确认主验证视图、算力和候选网格，再安排全量训练。V0 的共享系统错差是简化的统计模型，源与场的联合歧义留待阶段四处理。
