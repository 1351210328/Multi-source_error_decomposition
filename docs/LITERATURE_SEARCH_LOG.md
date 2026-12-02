# 文献检索、筛选与核验日志

日期：2026-12-02（Asia/Shanghai）。先完成实际项目审计后开展方法适配分析；本轮不是对所有索引库的穷尽式PRISMA检索。

| 汇总项 | 结果 |
| --- | --- |
| 项目与保护边界 | HEAD 6e7526268e8bbd66d3fe866e5992174bf4c67db6；代码/数据/旧成果均只读；只新增四份文档；辅助脚本与下载在系统TEMP，不污染代码工作区。 |
| 旧库核验 | 54条manifest记录/53份本地PDF；核查路径、文件大小及哈希，缺原文条目不伪称全文；新库使用独立D/X编号。 |
| 最终纳入 | 83条：直接27、跨领域56；跨领域含经典专著/技术报告，与研究论文类型分列。 |
| 阅读证据 | {"F 全文关键章节/定向核验": 68, "A 仅摘要/官方公开信息": 6, "P 部分正文/索引/摘要": 9} |
| 严格主类统计 | {"P4": 5, "P2": 9, "P1": 11, "P3": 2} |
| 日期分布 | {"1978": 1, "1994": 2, "2006": 1, "2007": 2, "2009": 2, "2012": 1, "2013": 1, "2015": 1, "2016": 1, "2017": 2, "2018": 3, "2019": 5, "2020": 4, "2021": 4, "2022": 5, "2023": 7, "2024": 15, "2025": 9, "2026": 17} |
| 元数据独立复核 | 35个正式DOI Crossref题名匹配；5个arXiv/DataCite DOI不当作期刊DOI；43条无已核实DOI但有正式会议/作者/机构原始链接。题名匹配阈值用于发现问题，不代替人工核对实际内容。 |
| 检索总分母 | 搜索引擎未返回可去重的全量命中清单，未记录可重复的数据库总命中数；不能编造初检总量/排除总量。各实际查询、纳入线索和排除理由分支如下。 |
| 纳入标准 | 原始方法/理论与任务有明确映射、题录可追溯、结果能定位；经典奠基文献允许早于2021；近期条目不因2026自动优先。 |
| 排除标准 | 只有关键词无数学关联；把多个输入当多源分解；综述不作原创证据；同论文重复版本合并；元数据/结果不可核实则不作为确认结论；低质凑数不纳入。 |
| 不可访问处理 | 全文缺失、扫描难提取、403/429访问限制均记录；可用作者稿替代并说明版本；未访问的内容不写实验数字。X27官方PDF403后通过arXiv2203.09168成功取得全文，旧下载receipt失败状态不代表最终失败。 |


## 机器人直接研究检索与数字核验

### 机器人直接相关文献检索与核验记录

检索日期：2026-12-02（Asia/Shanghai）。本记录只覆盖本次直接机器人分支；跨领域分支另有记录。检索不是数据库全量系统评价，不能用本集数量估计领域比例。

### 来源、范围与筛选规则

|项|实际执行|
|---|---|
|起始本地库|`E:\1\MyPaper\第二项工作\01_调研内容\literature_manifest.json`，54条记录；53份PDF全部存在且SHA256匹配；R02缺PDF；非空DOI无精确重复。审计见 `existing_literature.md`。|
|项目理解|依照实际V8/V9与当前GER资料的父任务审计：历史unknown均值场与当前重复重抽R不同；当前R同重复空间相关、跨重复独立的生成语义作为筛选锚点；未修改定义。|
|网络工具|通过Web搜索与页面打开访问一手来源，并用Crossref REST核对部分题录；未直接登录/运行Google Scholar、Semantic Scholar、OpenAlex、Web of Science，不把网页搜索冒充这些数据库检索。|
|一手来源|IEEE Xplore、ScienceDirect、Springer、J-STAGE、CMES期刊站、NIST、arXiv，以及作者/机构存储库ETH、Fraunhofer、TU Delft、UNIMORE。|
|时间|重点覆盖2024—2026；补充2012/2013实验设计、2019贝叶斯标定及2022/2023方法先例。|
|纳入|原创机器人误差/标定/物理来源识别/位姿概率建模；必须可核实完整标题与正式链接或arXiv；至少官方摘要支持具体任务。明确保留D08为邻接响应UQ，单独提示不属于误差残差任务。|
|排除|仅分割/检测隐变量、一般故障诊断、无法核实题录、非原创综述、同论文重复版本、关键词命中而无机器人位姿/标定决策价值。可复用综述仅用于追溯。|
|证据分级|E1=全文关键方法/实验/局限核验；E2=部分正文/作者原文页面可核；E3=官方摘要/正式题录。没有全文时不把“未核实”写成“未研究”。|
|数据提取|实验数值附PDF页/表或明确标记“官方摘要”；来源差异/单位/实验切分保留；不跨实验排名。未逐格读清的表格不抄数值。|
|产物与保护|新PDF、提取文本、脚本和中间JSON全在TEMP；旧PDF与项目代码/数据未写入；不提交Git。|

### 查询留痕

下面按实际检索批次合并同义查询；可见网页总命中数不可可靠获取，统一记为“未取得”，没有杜撰PRISMA初筛规模。

|批次|关键词/实际查询表达|检索途径与一手落点|筛选/后续动作|可核数量|
|---|---|---|---|---|
|Q01|`robot geometric compliance calibration error separation 2024 2025 Gaussian process`；`industrial robot pose error uncertainty prediction calibration 2025 2026`；`robot geometric elastostatic calibration observability optimal experiment design Klimchik Pashkevich`|Web→IEEE/ScienceDirect/arXiv|建立G/E、总残差、UQ、DoE四类；定位D02/D09/D13/D14及2026系列|总命中未取得|
|Q02|`"robot" "Gaussian process" "calibration" "2019" "2021"`；`robot positioning error prediction Gaussian process regression 2022 2023 2024 calibration repeatability uncertainty`；`"robot" "repeatability" "random field"`；`"Evidence-based Bayesian neural network"`|Web→IEEE、Measurement、NIST/arXiv、AEI|区分潜在确定误差函数的GP后验与每次重抽R；定位D08/D10/D11/D12|总命中未取得|
|Q03|D08、D09、D10、D11完整标题；`robot calibration geometric non geometric errors thermal 2021 2022 2023 neural network`；`"robot calibration" "2024" "product of exponentials" "ETH"`|ScienceDirect、ETH、arXiv|找到几何/背隙/热模型D24及随后D25；不把多执行器补偿分配视为来源分解|总命中未取得|
|Q04|`"Efficiently Improving and Quantifying Robot Accuracy In Situ"`；`"Simultaneous compensation" "103228"`；`"Efficiently Improving and Quantifying" doi`；`"Efficiently Improving" "Robot Accuracy" site:nist.gov`|NIST正式机构记录、arXiv、Crossref|D12题录与内容确认；Crossref标题搜索首条错配被拒绝，不填猜测DOI|总命中未取得|
|Q05|`"Modeling and compensation of measurement errors in hand-eye system for heavy-load industrial robots with line laser sensor"`；`"High-order joint-dependent kinematic error modeling and compensation considering joint flexibility in industrial robots"`；各标题追加`Abstract`|ScienceDirect与Crossref|D17/D18正式2026卷期、方法摘要；分别区分传感系统测量精度与TCP误差|总命中未取得|
|Q06|`"A machine learning–based tool for enhancing position accuracy in industrial robots with a reduced dataset"`；标题简化与`TabPFN`|UNIMORE作者存储库、ScienceDirect、Mendeley Data|D21作者PDF页面被搜索索引；下载403，记E2；确认64网格点不是64条测量|总命中未取得|
|Q07|`"Visual-Based Joint Compliance Calibration Using Measurement Pose Optimization"`；`"A method for calibrating robotic kinematic parameters based on a multi-error source model and an optimized measurement pose set"`|J-STAGE、Industrial Robot、Crossref|D15/D16；D15下载PDF加密提取需cryptography，本轮以官方正文索引与摘要核验，记E2|总命中未取得|
|Q08|`"An online prediction and compensation method" "114866" "accuracy"`；`"Experimental Analysis of Robot Hybrid Calibration" authors`|Measurement、IEEE与Crossref|D20/D23；无全文数值不补写；D23与D26同研究线，不当独立实验室复制|总命中未取得|
|Q09|`"A Robot Positional Error Compensation Method Based on Improved Kriging Interpolation and Kronecker Products"`；`"3273277" ieee Kriging`；标题加`site:ieeexplore.ieee.org`|IEEE候选；搜索有大量无关数字命中|DOI候选10.1109/TIE.2023.3273277未取得足够正文，本轮不纳入，不采用ResearchGate碎片作为强证据|总命中未取得|
|Q10|`"robot" "repeatability" "Gaussian process" "random"`；`"robot error" "cross-robot" prediction generalization`；`"robot positioning" "domain generalization"`|Web→机器人校准/不确定性源|不少结果为故障诊断或一般控制；排除非位姿任务；未由检索不足推导“不存在跨结构研究”|总命中未取得|
|Q11|`"Bayesian optimal experimental design for robot kinematic calibration"`；标题加`site:ieeexplore.ieee.org/document/11127428`|arXiv与IEEE/Crossref|D27由D26参考文献前后向链发现；核对2025正式会议与2024初稿日期差别|总命中未取得|
|Q12|`"A Comprehensive On-Load" "3374291" pdf`|IEEE与作者候选记录|D02未获得全文，明确E3；不能将摘要的统一物理模型提升为源真值验证|总命中未取得|
|Q13|D01/D04/D05/D06完整标题与DOI核对|出版社、IEEE、Crossref、本地PDF|修正年份/卷期；2026 D06/D08为正式出版；D25仍仅确认预印本|总命中未取得|

### 元数据核验与阅读边界

|对象|方法|结果/限制|
|---|---|---|
|Crossref精确题录|DOI查询与部分标题匹配，结果保存`direct_crossref.json`/`direct_crossref_exact.json`|遇429的条目随后精确复核或改用正式期刊；标题搜索错配不使用。|
|新全文PDF|arXiv/ETH/Springer官方允许访问文件，用pypdf逐页提取|D11/D12/D13/D14/D24/D25/D26可检查；全文15篇包含旧库关键论文；使用`=== PDF PAGE n ===`页标。|
|D27全文|arXiv HTML主要方法/实验章节；正式会议元数据单独核|已核2025v3标题与时间；HTML章节依据以所读版本为准；会议版差异未逐字比对。|
|E1深读15篇|D01、D03、D04、D05、D06、D07、D08、D11、D12、D13、D14、D24、D25、D26、D27|详见JSON `reading_sections`、`evidence_locator`；不是宣称每篇所有补充文件已精读。|
|E2部分正文6篇|D09、D15、D17、D18、D20、D21|官方摘要+可访问引言/方法/正文索引的范围各异；正文缺页不猜实验消融。|
|E3官方摘要6篇|D02、D10、D16、D19、D22、D23|需要全文后才能升级结论，指标只用摘要明确报告者。|
|最终本分支数量|27条原创研究（含邻接响应UQ的D08）；严格主标签P1=11、P2=9、P3=2、P4=5、P5=0；另4篇P3候选计入主P2|主标签互斥计数，辅标签另存；严格残差/标定集可将D08单列为26+1。P5=0只限本纳入集。|
|2026状态|正式D06、D07、D08、D17、D18、D21、D22、D26；预印本D25|D17/D22 DOI含2025但正式卷期2026；D24在线2023、正式卷期2024；年份不简单从DOI推断。|

### 引文扩展与排除记录

|线索|前向/后向检查|决定与理由|
|---|---|---|
|本地R07综述|用于标题和研究线导航|综述不计原创方法数量；不借综述为被引论文的实验数字作最终证据。|
|D03参考文献|几何+GP/ANN早期混合补偿研究|保留为回溯候选，主表选有可核方法/比较价值者，不把相似混合残差论文堆满数量。|
|D26参考文献|D02统一静力模型、D11主动GP、D13弹性标定、D27贝叶斯实验设计|D27进一步找到arXiv全文和IEEE DOI；可核后纳入。|
|D11→D27|同作者2023独立7GP到2025流形核|保留两篇以暴露表示/正定性假设的改进；不算同稿重复版本。|
|D24→D25|作者/统一机器人模型后续|全文核查发现D25明确指出柔顺与关节模型归因非唯一，是本项目核心反例；2026预印本与2024正式论文区分。|
|D23→D26|同实验室2022ANN到2026主动GPR|两篇方法不同，独立列出；不当跨机构复现证据。|
|旧库Slot Attention/DETR等|目标/特征槽位分解|属于跨领域表示候选，不纳入机器人直接来源识别。|
|2026 Sensors Transformer/UR5纯预测候选|仅名称/摘要能确认总量预测|对本集已有P1决策增益有限，未深入则不列“精读论文”。|
|2025 traceable digital twin候选|DOI10.1007/s10696-025-09632-7|计量学邻接方向保留后续候选，本轮不纳入27条以免扩张成泛机器人综述。|
|泛故障诊断/控制域泛化|关键词robot/domain generalization命中|任务与位姿误差/物理源分解不等价，排除。|

### 可复用数据与优先补读

|优先级|对象|下一步目的|
|---|---|---|
|S|D25作者代码/补材、D24参数规范|检验等价归因与冗余模型；Fisher数值良好不能自动证明物理来源唯一。|
|S|D02全文、D09全文|核实G/E识别是否有独立干预/组件误差指标，避免只从合成总量精度推断分解正确。|
|A|D10全文及重复测量设计|确定GP随机变量是系统误差函数后验还是每次重复重抽R；检查区间和KL评价。|
|A|D26公开数据 DOI10.57745/DWUC0H|严格拆分几何标定预算和GP追加预算，复查姿态/空间域外退化。|
|A|D21公开数据 DOI10.17632/6k37n6v5k5.1|小表格TabPFN基线；确认网格、方向、负载与查询总数。|
|A|D27代码/核依赖|核正定性、姿态几何与本项目关节输入/小误差切空间的适配边界。|

### 最终元数据与数值复核（2026-12-02追加）

|项|复核结果|依据与处理|
|---|---|---|
|D12发表状态|不能确认IEEE正式卷期/DOI；2019作者稿可核|[PMC作者稿](https://pmc.ncbi.nlm.nih.gov/articles/PMC10190160/)页首列TASE但DOI为10.48550/arXiv.1908.07273；[NIST](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ)为2019-08-20。新增完整标题+`10.1109`、完整标题+`2020`查询未找到独立IEEE正式DOI。JSON已从“正式发表”改为作者稿/正式卷期未核实。|
|D14期刊出处|Journal of Mechanics Engineering and Automation 2 (2012):531–542|[arXiv journal-ref](https://arxiv.org/abs/1211.6101)和[作者HAL履历](https://cv.hal.science/anatol-pashkevich)交叉支持；仅期刊DOI未核实，全文仍为作者稿。新增标题+`journal DOI`/`531 542`查询。|
|D01位置/姿态|表2与表3明确LINE eP(mm)、eO(deg)，0.012/0.006与0.997/0.999分别对应；表4显示为含ANFIS最后阶段|PDF p12—13逐项检查；校准前ensemble RMSE0.023/0.015。Appendix B p18—19姿态定义为Euler角差，不是SO(3)测地角。输入p4为q/qdot，负载任务追加法兰广义力，20步序列。|
|D08 152.07 mm|确为原始XYZ位置任务，非位姿残差；正文明确所有方法RMSE>150 mm|PDF p11—13及表4；50样本、8:1:1、40训练样本；99%预测区间的经验PICP88.67%。未将152.07当微米或加工精度。|
|D24几何/背隙/热|摘要报告两机平均位置误差；参考位姿热漂移0.38→0.10 mm见p11正文|表V—VII是图像，未逐格转录；不把摘要均值写成各物理分量真值；两机单独标定、未知热激励只验证本机热模型。|
|D25 26.8 μm|表I完整模型**验证**均值26.8、95分位51.0、最大97.4；几何基线验证均值102.3|p9；训练均值24.5，不能混入验证结果。重复性平均离差6.26是另行去除rolling-mean热漂移后的测量，RP=14.52 μm，不当原始R真值。|
|D25可辨识性|§III-D明确compliance与joint模型不保证唯一；λJ=10^-5抑制联合零空间|p6；每个子模型避免过参数化不能推出不同子模型联合唯一；后续局部梯度谱/Fisher类分析也不能替代跨源全局可辨识证明。|
|P3严格分类复核|仅D24/D25主P3；D02/D09/D17/D18主P2、辅P3候选；D13主P2|独立来源恢复证据不足不计入确证P3；候选单列4篇。D13几何主要指重力补偿器，不是完整机器人G/E分解。|


### 合并前严格分类复核（2026-12-02）

|项|最终判定|依据|
|---|---|---|
|主分类统计|P1=11，P2=9，P3=2，P4=5，P5=0，共27|主标签互斥；D08为邻接响应UQ，严格直接集可写26+1。|
|P3候选|D02/D09/D17/D18共4篇，仅作候选；已计入主P2|物理参数联合标定及总量改善有据，独立来源贡献预测与恢复正确性的完整证据未核。|
|D13范围修正|P3→P2；补偿器几何+关节/补偿器弹性辨识|全文§IV—V，表II/IV；主链几何视为可另行标定，不能由标题推断整体机器人G/E联合预测。|
|D24/D25保留P3边界|显式物理子模型与总量验证；并非所有物理分量真值恢复获证|D24有热激励/方向干预，D25有物理子模型消融；D25另明确跨子模型非唯一。|
|结果复核|27条结果未新增未经核实数值；确认已分预测/补偿/测量系统精度|D01Euler角和ANFIS阶段、D08原始XYZ及统计集边界、D24局部热漂移、D25时间CV和去漂移重复性、D21/D26预算边界均保留。|


## 可辨识性、因果与结构学习检索

### 可辨识性/因果/多任务/结构泛化检索日志

| 项目 | 记录 |
|---|---|
| 执行日期/截止 | 2026-12-02，Asia/Shanghai |
| 先验任务理解 | 已先阅读AGENTS与实际V8/V9 Python、配置、说明，形成v8_v9_audit.md；未在此分工重新定义输入输出 |
| 使用入口 | 联网检索工具定向查PMLR、NeurIPS、ICLR/OpenReview、arXiv、出版社、作者/机构库；非直接登录Scholar/WoS，不伪称使用不可访问数据库 |
| 检索总体命中数 | 工具未提供可靠可重现总命中数，记“未获得”；不填估算总数 |
| 纳入数量 | 19篇原始研究；其中2篇仅原始摘要/索引片段，17篇取得全文（X19为已有v2），正式17篇+预印本2篇 |
| 选择逻辑 | 对观测可辨识性、干预充分性、梯度冲突或物理结构迁移有明确方法/理论/实验；经典基础与2021–2026进展并存 |
| 证据提取 | 原始元数据核验→全文方法与假设→实验设置/消融/局限→对项目推断；作者事实与项目建议分开 |
| 辅助脚本 | fetch_cross_identifiability.py、fetch_cross_backups.py、fetch_cross_latest.py；requests+pypdf，仅写TEMP，不安装包/不执行论文代码 |
| 文档读法 | 读取完整PDF文本的关键节、表与附录；不是宣称逐行证明审稿。重点X05/X06/X07/X08/X09/X14/X17/X18核对定理边界 |

### 检索组（同义词、精确题名和引用链交叉）

| 组 | 使用的关键词或精确题名表达 | 来源/结果 | 筛选说明 |
|---|---|---|---|
| Q1 | `Variational Autoencoders and Nonlinear ICA A Unifying Framework`；`site:proceedings.mlr.press identifiable nonlinear ICA 2020` | PMLR X05 | 必须读定理1–4而非只用iVAE方法名称 |
| Q2 | `Nonlinear ICA Using Auxiliary Variables and Generalized Contrastive Learning`；`site:proceedings.mlr.press hyvarinen 2019 auxiliary` | PMLR X04 | 辅助条件变化与条件独立，支撑源分离前提 |
| Q3 | `Challenging Common Assumptions Unsupervised Learning Disentangled Representations` | PMLR X03 | 不可辨识反例，避免无监督解耦等同物理分解 |
| Q4 | `Weakly supervised causal representation learning Brehmer 2022`；`site:proceedings.neurips.cc` | NeurIPS X06 | 配对干预和外生噪声保持条件 |
| Q5 | `Nonparametric Identifiability Causal Representations Unknown Interventions 2023` | NeurIPS X07 | 非参数理论与小规模实验边界 |
| Q6 | `Linear Causal Representation Learning Unknown Multi-node Interventions 2024` | NeurIPS X08 | 更弱干预监督；检查硬/软干预差异及样本规模 |
| Q7 | `site:proceedings.mlr.press causal representation identifiability 2026`；`Disentangling Dynamical Systems Local Sparse Attention` | PMLR323 X09；亦出现内部辅助变量、混合模型论文 | 选参数/物理系统相关性最高的X09；其他未作同等深读、不计纳入 |
| Q8 | `Structural practical identifiability profile likelihood Raue 2009`；`Raue profile likelihood Freiburg pdf` | DOI/OUP、机构库 X01 | 原始PDF多入口失败，保持B级证据 |
| Q9 | `Independent component analysis A new concept Comon 1994 DOI`；`Comon ICA pdf` | ScienceDirect、作者页 X02 | 作者PDF连接失败，仅原文索引，不补编理论细节 |
| Q10 | `Gradient Surgery Multi-Task Learning 2020`；`Conflict-Averse Gradient Descent 2021` | NeurIPS X10/X11 | 基础投影及平均目标收敛，不等于源可辨识 |
| Q11 | `Multi-Task Learning as a Bargaining Game`；`FAMO Fast Adaptive Multitask Optimization 2023` | PMLR/NeurIPS X12/X13 | 尺度和计算成本折中；检查NLL能否取log |
| Q12 | `ConFIG Towards Conflict-free Training Physics Informed Neural Networks 2025`；`site:openreview.net ConFIG` | ICLR2025正式页、arXiv2408.11104v3 X14 | OpenReview部分PDF验证页受限，转arXiv全文并用ICLR官方页确认发表 |
| Q13 | `Graph Networks Learnable Physics Engines Inference Control` | PMLR X15 | 直接读取结构迁移实验，而非仅从图模型名称推断 |
| Q14 | `site:openreview.net robot dynamics morphology generalization graph 2024 2025`；`site:roboticsproceedings.org 2024 morphology agnostic dynamics graph robot`；`Morphological Symmetry Equivariant Heterogeneous Graph Neural Network` | PMLR X16及若干控制策略候选 | 选物理动力学与错误对称消融强的X16；策略学习候选排除 |
| Q15 | `site:arxiv.org Gradient-Update Mismatch Rethinking`；`site:arxiv.org Cautious Conflict-Free Inverse Gradient Methods` | arXiv2609.01558/2610.31855 X17/X18 | 由ConFIG后向/前向关联查到最新限制，正式元数据和全文均核验，标预印本 |

### 引用扩展与排除留痕

| 类型/候选 | 决定 | 理由/证据边界 |
|---|---|---|
| X06背景→X03/X05 | 纳入经典链 | 无监督不可能性与有条件可辨识对照 |
| X07→X08 | 纳入较新扩展 | 未知多节点干预理论补充；并不声称完整引用网络穷尽 |
| X13比较→X10/X11/X12 | 纳入优化对照 | FAMO的成本优势需结合逐任务梯度方法比较 |
| X14→X17/X18 | 纳入2026后续 | 原方向保证与实际优化器更新的关键区别 |
| X15→X16 | 纳入结构偏置对照 | 通用图动力学与特定真对称约束的不同条件 |
| Toward Causal Representation Learning (2021) | 未计入原始方法数量 | 高价值综述，但本分工优先原始定理与实验；不把综述当新方法 |
| Morphology generalizable reinforcement learning via multi-level graph features (2025)；GCNT (IJCAI2025候选) | 排除本分工深读清单 | 主要策略/控制，较X15/X16对静态误差分解的证据距离更大；不据关键词凑数 |
| On Causal Representation Learning with Internal Auxiliaries (2026)；2026退化Gaussian mixture候选 | 未纳入 | 检索可见但尚未完整核查与项目适配，故不当成已核实结论 |
| Parameter uncertainty in dynamical models: a practical identifiability index (arXiv2606.08475) | 未纳入 | 较新预印本候选；本轮采用原始剖面似然经典与严格条件，不增加未经深读结论 |
| Unsupervised learning of physical concepts via causal representation learning (arXiv2611.36683候选) | 未纳入 | 极新预印本且未完成全文核查，不利用新近性替代质量 |
| X01原始OUP PDF、机构PDF；X02作者PDF/CORE | 全文访问失败 | 403或SSL/连接失败，不绕过权限；标仅摘要/原文索引片段 |

### 核验与计数

| 类别 | 数量/状态 |
|---|---|
| 可辨识/ICA/因果/参数表征 | X01–X09及X19，共10篇 |
| 多任务/优化与2026更新限制 | X10–X14、X17–X18，共7篇 |
| 机器人几何/结构物理学习 | X15–X16，共2篇 |
| 经典≤2020 | X01/X02/X03/X04/X05/X10/X15，共7篇 |
| 2021–2026 | 12篇；其中2024–2026为X08/X09/X14/X16/X17/X18/X19，共7篇 |
| 正式/预印本 | 正式17；预印本2；2026正式1+预印本2 |
| 全文下载与校验 | 16份；manifest.json、latest_manifest.json记录URL/页数/SHA256 |
| 不复用跨文实验指标 | 未将不同任务RMSE/成功率/DCI混排；表中数字必须随原任务/样本设置解释 |
| 后续需补 | X01/X02完整PDF；X09完整证明及静态问题适配；X17/X18代码复现与正式发表追踪，不影响当前边界判断 |

### 追加检索 Q16 / 已有 D07 核查

| 项目 | 记录 |
|---|---|
| 关键词 | `Nonlinear blind source separation exploiting spatial nonstationarity` 精确题名 |
| 来源 | ScienceDirect原始索引、作者Helsinki机构库、arXiv2311.08004；本地已有D07_2024_Spatial_iVAE.pdf |
| 纳入 | X19；2024正式发表，实际阅读v2版本已明示；新增1篇，总19篇 |
| 全文检查 | 方法/假设、6模拟、真实地化随机10折、表2、讨论全部检查；已有文件只读，提取文本仅写TEMP |
| 关键筛选结论 | 与空间R比一般图像因果任务更贴近，纳入；但恒定先验方差/相同核R不符合充分非平稳辨识条件，latent场不等于物理GE |
| 新候选未纳入 | 搜索发现2025 spatiotemporal iVAE、2026缺失值iVAE后续；本次未深读，不将摘要当已核实结论 |


## 概率、随机场与不确定性检索

### 概率预测、随机场与数学专题检索记录

| 检索日期 | 检索表达（实际执行） | 来源与用途 | 纳入/排除 |
|---|---|---|---|
| 2026-12-02 | identifiable nonlinear ICA auxiliary variables Khemakhem 2020 variational autoencoders nonlinear ICA | 通用网络学术检索发现→PMLR原始页面/论文 | 交由可辨识性专题，避免重复计数 |
| 2026-12-02 | 2024 2025 2026 uncertainty quantification spatial random fields neural processes conformal prediction repeated measurements | 网络检索→arXiv/出版社 | 空间共形候选交跨域专题；不纳入只有名称关联的生物系统/动作预测文章 |
| 2026-12-02 | site.proceedings.mlr.press faithful heteroscedastic regression 2023 Stirn | PMLR页面与PDF | X28；方法、证明与消融定向阅读 |
| 2026-12-02 | site.openreview.net pitfalls heteroscedastic uncertainty estimation beta NLL 2022 | OpenReview/arXiv原始论文 | X27；OpenReview直接下载403，使用公开arXiv作者版本，未绕访问控制 |
| 2026-12-02 | site.proceedings.mlr.press neural diffusion processes 2023 | PMLR页面/PDF | X31；保留为有条件备选 |
| 2026-12-02 | 2024 2025 2026 probabilistic prediction multivariate spatial covariance Gaussian neural process uncertainty | arXiv/出版者结果 | X33；其余学位论文、应用不匹配条目不扩充计数 |
| 2026-12-02 | Practical heteroskedastic Gaussian process modeling for large simulation experiments with replication Binois Gramacy Ludkovski 2018 | 作者主页、arXiv；Crossref精确标题查询rows=2 | X22；Crossref返回第二项hetGPy为软件文，不当成原方法重复纳入 |
| 2026-12-02 | site.gaussianprocess.org gpml Rasmussen Williams 2006 | 作者书站及第2章PDF | X20理论专著，统计时不冒充近年原始论文 |
| 2026-12-02 | Multi-task Gaussian Process Prediction Bonilla Chai Williams 2007 | NIPS正式PDF | X21；特查无噪声完整块设计下迁移抵消 |
| 2026-12-02 | Variational Learning of Inducing Variables in Sparse Gaussian Processes Titsias 2009 | PMLR原始论文；前向扩展返回2025新界与Vecchia研究 | X23→X36；X22→X37，区别近似后验与噪声机制 |
| 2026-12-02 | site.proceedings.neurips.cc 2017 Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles | NIPS正式PDF/arXiv | X24 |
| 2026-12-02 | site.proceedings.neurips.cc 2017 What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision | NIPS正式页/PDF | X25 |
| 2026-12-02 | site.proceedings.mlr.press v48 gal16 Dropout Bayesian Approximation | PMLR页面/PDF | X26，作近似推断比较 |
| 2026-12-02 | site.proceedings.neurips.cc 2024 Are Uncertainty Quantification Capabilities of Evidential Deep Learning a Mirage | NeurIPS、MIT作者页、原有R22 PDF | X32；本次重读，不沿用旧摘要判断 |
| 2026-12-02 | Gneiting Raftery 2007 Strictly Proper Scoring Rules Prediction Estimation DOI | 原始论文作者托管PDF | X29；明确理论发展兼综述 |
| 2026-12-02 | Scheuerer Hamill 2015 Variogram based proper scoring rules probabilistic forecasts multivariate quantities | AMS出版社、NOAA原文库 | X30；核对公式、模拟设计与缺点 |
| 2026-12-02 | Bishop 1994 Mixture density networks technical report original pdf | Microsoft Research作者论文页面/PDF | X34；PDF文本编码异常，渲染PDF8/20页目视核对 |
| 2026-12-02 | New Bounds for Sparse Variational Gaussian Processes 2025 2026 Titsias proceedings | PMLR2025正式页/PDF | X36正式发表；不把arXiv年份当独立第二篇 |
| 2026-12-02 | Uncertainty-Aware Neural Multivariate Geostatistics journal 2026 | arXiv版本记录、完整PDF | X33仅预印本；PDF25页Table1已渲染；95%名义区间第二输出覆盖0.92，报告保留这一区别 |
| 2026-12-02 | Vecchia approximated Bayesian heteroskedastic Gaussian processes journal 2026 | arXiv v2与Gramacy作者主页 | X37：2025预印本/2026修订，作者主页称Statistical Science待刊；不填未核实正式DOI |
| 2026-12-02 | Regression Quantiles Koenker Bassett 1978 doi | 原始PDF、学术索引与官方BLS出版指向 | X35；原始PDF扫描页已渲染；只作经典理论依据，不声称全篇深读 |

| 留痕项 | 实际状态 |
|---|---|
| 主持专题纳入 | 18项（X20–X37），含专著/理论综述兼发展/技术报告，类型在数据库区分 |
| 搜索引擎总命中数 | 工具没有提供稳定的可审计总量，记“不可获取”；不将显示结果条数伪称数据库命中总数 |
| 下载与抽取 | 17项公开PDF下载成功（X27改用arXiv）；X32复用既有原文；PDF与脚本仅置系统TEMP |
| 原文阅读范围 | 数据库逐项记录具体页/节；“获得全文”与“重点全文定向阅读”分开；未宣称复现论文实验 |
| 前向/后向扩展 | X28相关工作回溯X27/X24/X25；X22回溯重复统计与独立噪声假设，再向前查X37；X23向前查X36；X30向后查X29 |
| 核验限制 | 没有使用WoS/Scopus订阅检索，没有可重复的全库引文导出；属于多来源、可追溯的定向系统检索，不能当穷尽性或PRISMA级覆盖证明 |
| 写作参考 | 按写作风格工具检索“多源误差 文献调研”，Gmail/Drive未返回合适材料；遵循用户明确表格格式，不将项目旧文档假定为用户原创 |


## 泛化、有限观测与校准检索

### 跨领域检索与筛选记录

检索日期：2026-12-02；范围：X41–X59；检索渠道为 web 搜索与直接访问官方论文库/作者 arXiv、Crossref API。未声称访问 Google Scholar/Web of Science 全库，也未伪造总命中数。

| 阶段 | 执行记录 | 数量/限制 |
|---|---|---|
| 先项目审计 | 读实际G/E/R代码、协议、QC文件后确定同场条件化与分组校准问题 | 见ger_audit.md；未运行数据生成 |
| 初检 | 多组关键词、作者/题名精检、期刊/论文库限定检索 | 搜索服务未提供稳定完整结果总数，初检总命中数未报告 |
| 筛选 | 原始理论/方法论文；与任务变量、预算、漂移或覆盖保证直接相关；可取得官方或作者全文 | 19篇纳入；不以数量凑足；本分支未声称穷尽所有领域论文 |
| 阅读全文 | 下载19个PDF，pypdf提取完整文本，定向检查方法、理论、实验和限制；逐篇记录实际页面 | 19篇全文可读；版本差异见X42/X53/X58；未逐字读完每份长附录 |
| 题录核验 | PMLR/NeurIPS/ICLR/JMLR/TMLR/arXiv官方来源；三个期刊DOI再用Crossref核对 | 无DOI论文留空；没有猜测arXiv编号 |
| 下载失败 | OpenReview X42和X44直接下载遇403/浏览器挑战，回退作者arXiv | X42回退2020v1；X44公开稿首页为ICLR2021 |
| 保存 | cross_pdfs/download_manifest.json记录下载URL、页数、SHA256；本地PDF/TXT只在TEMP | 不改项目代码/数据；不push/commit |

### 查询表达留痕

| 编号 | 日期 | 检索表达/来源范围 |
|---|---|---|
| CD-01 | 2026-12-02 | site:proceedings.mlr.press domain generalization lost domainbed search 2021 |
| CD-02 | 2026-12-02 | site:proceedings.mlr.press NeuMiss NeuMISE missing data 2024 |
| CD-03 | 2026-12-02 | site:proceedings.mlr.press conformal prediction hierarchical 2024 group |
| CD-04 | 2026-12-02 | site:proceedings.mlr.press conformal prediction distribution shift 2024 2025 |
| CD-05 | 2026-12-02 | NeuMISE missing data mechanism shift 2024 2025 paper |
| CD-06 | 2026-12-02 | site:openreview.net Invariant Risk Minimization Arjovsky 2019 |
| CD-07 | 2026-12-02 | site:openreview.net Distributionally Robust Neural Networks Group Shifts Regularization Sagawa 2020 |
| CD-08 | 2026-12-02 | site:proceedings.neurips.cc NeuMiss networks differentiable programming supervised learning missing values |
| CD-09 | 2026-12-02 | site:proceedings.mlr.press Conditional Neural Processes Garnelo 2018 |
| CD-10 | 2026-12-02 | site:proceedings.mlr.press Deep Adaptive Design Amortizing Sequential Bayesian Experimental Design 2021 |
| CD-11 | 2026-12-02 | site:openreview.net Tent Fully Test-time Adaptation Entropy Minimization 2021 |
| CD-12 | 2026-12-02 | site:proceedings.mlr.press Fishr Invariant Gradient Variances 2022 |
| CD-13 | 2026-12-02 | "NeuMISE" |
| CD-14 | 2026-12-02 | "Conformal Prediction for Hierarchical Data" 2025 |
| CD-15 | 2026-12-02 | "Conformal risk control" ICLR 2024 Angelopoulos |
| CD-16 | 2026-12-02 | "Conformal prediction beyond exchangeability" Barber Candes Ramdas Tibshirani |
| CD-17 | 2026-12-02 | "NeuMISE" missingness shift |
| CD-18 | 2026-12-02 | "Hierarchical Conformal Prediction" Lee Barber Willett 2023 |
| CD-19 | 2026-12-02 | "Conformal Risk Control for Non-Monotonic Losses" |
| CD-20 | 2026-12-02 | "Robust prediction under missingness shifts" arxiv [arxiv.org限定] |
| CD-21 | 2026-12-02 | "Distribution-free inference with hierarchical data" Lee Barber Willett [arxiv/projecteuclid/oup/jmlr限定] |
| CD-22 | 2026-12-02 | "Conformal Prediction Under Covariate Shift" Tibshirani Barber Candes Ramdas [NeurIPS/arxiv限定] |
| CD-23 | 2026-12-02 | "Distribution-free inference with hierarchical data" "Lee" [arxiv/projecteuclid限定] |
| CD-24 | 2026-12-02 | "Distribution-free inference with hierarchical data" journal 2026 [期刊/作者来源] |
| CD-25 | 2026-12-02 | "Distributionally Robust Neural Networks for Group Shifts" arxiv |
| CD-26 | 2026-12-02 | "Distribution-free inference with hierarchical data" 2026 Lee Barber Willett Annals |
| CD-27 | 2026-12-02 | "In Search of Lost Domain Generalization" arxiv |

### 引用链扩展

| 起点 | 扩展发现 | 说明 |
|---|---|---|
| NeuMiss 2020 | Robust prediction under missingness shifts / NeuMISE 2024 | 向前相关工作检索；正文比较NeuMiss失效与NeuMISE |
| DAD 2021 | Step-DAD ICML2025 | 题名/方法向前检索并检查总EIG分解与半摊销改进 |
| HCP 作者稿2023 | GHCP 2026；HCP正式在线2026 | 向前题名/引用链；GHCP附录比较假设；正式发表用Crossref确认 |
| Conformal risk control 2024 | Non-monotonic losses 2026 | 向前检索；核查稳定性主定理与bootstrap尚未证明边界 |
| 经典weightedCP | Beyond exchangeability；multi-source；online DtACI | 沿非交换性、迁移与在线反馈三个不同机制扩展 |
| hierarchical关键词 | X57输出一致性与X53/X59抽样分组 | 同名概念必须分类，不能视为可互换方法 |

### 排除/留作后续的代表记录

| 候选 | 原因 | 处理 |
|---|---|---|
| DS-CP for Large Language Models（ICML2026检索结果） | 偏LLM分类选择，和当前连续位姿/空间场的保证需求不够贴近 | 本分支不纳入 |
| Conformal Prediction Under Generalized Covariate Shift with Posterior Drift（AISTATS2025） | 分类迁移问题；已有加权/多源/非交换候选足以覆盖当前决策，未进一步阅读全文 | 后续候选，非证据主表 |
| Weighted Conformal Predictive Systems（COPA2024） | 与经典加权CP部分重复；某些有效性讨论为猜想，当前不作为更强保证证据 | 保留候选 |
| 分区group-conditional prediction（UAI2024搜索结果） | 条件覆盖分区方向相关，但当前优先独立安装/组交换性，尚未全文核验 | 未纳入 |
| Nonexchangeable conformal / optimal transport（NeurIPS2025搜索结果） | 只核查到公开摘要，未完成理论/实验全文阅读 | 未纳入；不能据摘要声称解决任意偏移 |
| ResearchGate、AlphaXiv、博客/转载 | 仅用于发现，不作论文结论或发表身份的最终证据 | 以官方/作者全文或Crossref取代 |

### 纳入统计与证据局限

| 维度 | 数量/事实 |
|---|---|
| 总量 | 19 |
| 年份 | {"2018": 1, "2019": 2, "2020": 2, "2021": 3, "2022": 1, "2023": 1, "2024": 4, "2025": 1, "2026": 4} |
| 2024—2026 | 9 |
| 2026 | 4；X53/X57/X58正式，X59预印本 |
| 跨领域实证 | 均非机器人G/E/R同构任务；只迁移理论/方法启发，不能宣布已实证改善机器人性能 |
| 无结果填充 | 没有核验的精度数字不猜；部分只报作者实验设置/定性结果 |
| 未来边界 | 未完成所有2025/2026候选的全面引文图谱；报告应称证据导向检索，不宣称PRISMA穷尽性系统综述 |



## 最终分类修订与数学交叉复核

| 检查项 | 核验结论 |
| --- | --- |
| P3严格重审 | D13仅重力补偿器几何与弹性参数，主P2；D02/D09/D17/D18因来源联合预测证据不足主P2辅候选；仅D24/D25计已核验模型级P3。 |
| GP条件化 | 同(q,k)跨负载共享R导致重复随机量；oracle支持协方差可能奇异，应先合并或在一致观测子空间广义逆，未添加新的物理nugget。 |
| Fisher与参数族 | HᵀV⁻¹H限固定协方差；协方差参数需trace项；G+h、R−h混淆只在h属于允许函数族且满足约束时成立。 |
| 条件信息与模型 | 明确公开场编号及同场对应；Z为独立标准正态，ARD为有限工作窗归一距离；分组校准仍需要组级交换性。 |
| 论文内容与推断 | 数学推导为本报告推导；技术价值为分析；表16研究假设未经本轮新实验验证。 |
| 最终交叉审查 | V8/V9、GER与泛化、直接论文三路复审；修订chart观测映射、隐藏负载信息集、GP线性观测条件、跨负载副本计数、投影能量比、仪器噪声坐标及P5=0显示；D09必要性措辞和D07合成标签已更正。 |
| 联合学习证据 | 补充表5b逐项回答网络共享、总分约束、损失、梯度冲突、负迁移与独立训练对照；D01两损失实际独立训练，D24/D25子模型消融不能冒充联合训练胜独立训练。 |
