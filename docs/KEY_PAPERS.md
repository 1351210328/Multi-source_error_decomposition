# 重点论文阅读清单与证据卡

更新：2026-12-02。S=优先影响科学问题，A=强烈建议；已读范围如实列出，后续阅读不代表本轮已读其代码。

| 顺序 | 论文 | 优先级 | 阅读目的 | 下一步 |
| --- | --- | --- | --- | --- |
| 1 | [Compensation of Geometric, Backlash, and Thermal Drift Errors Using a Universal Industrial Robot Model](https://doi.org/10.1109/TASE.2023.3328835)；Pirmin Sigron; Ivo Aschwanden; Markus Bambach；2024；IEEE Transactions on Automation Science and Engineering 21:6615-6627；2023-11-06在线；正式卷期2024-10，TASE21(4):6615–6627 | S | 最接近的已发表物理多源模型；几何/回差/热漂移结构与可识别参数处理 | §模型、标定、分量消融及补充材料；先核实参数辨识与来源预测的边界 |
| 2 | [A Unified Calibration Framework for High-Accuracy Articulated Robot Kinematics](https://arxiv.org/abs/2601.16638)；Philip Tobuschat; Simon Duenser; Markus Bambach; Ivo Aschwanden；2026；arXiv:2601.16638v1；2026-01-23 v1预印本；截至本轮未核实正式期刊发表 | S | 最接近的2026统一标定，并明确归因不唯一；辨识限制、正则与物理归因区别 | §III–V、附录、表I/消融；先核代码如何处置等效解；仅预印本 |
| 3 | [Simultaneous compensation of geometric and compliance errors for robotics with consideration of variable payload effects](https://www.sciencedirect.com/science/article/pii/S095741582400093X)；Hung-Ming Li; Chien-Kuan Liu; Yong-Chun Yang; Meng-Shiun Tsai；2024；Mechatronics 102:103228；正式发表；截至2026-12-02核验 | A | 几何与柔顺顺序辨识的直接先例；载荷差异激励与两阶段混淆 | 目前部分正文；优先获取完整方法/实验，再据此推荐具体算法 |
| 4 | [A Comprehensive On-Load Calibration Method for Industrial Robots Based on a Unified Kinetostatic Error Model and Gaussian Process Regression](https://ieeexplore.ieee.org/document/10462209/)；Yaohua Zhou; Chin-Yin Chen; Ye Tang; Hongyu Wan; Jingbo Luo; Guilin Yang; Chi Zhang；2024；IEEE Transactions on Instrumentation and Measurement 73:1003611；正式发表；截至2026-12-02核验 | A | 负载下统一力静态与GP；物理均值与剩余误差组合 | 目前仅摘要；阅读全文是进入实现候选的前提 |
| 5 | [Quantification of uncertainty in robot pose errors and calibration of reliable compensation values](https://www.sciencedirect.com/science/article/pii/S0736584524000516)；Teng Zhang; Fangyu Peng; Rong Yan; Xiaowei Tang; Runpeng Deng; Jiangmiao Yuan；2024；Robotics and Computer-Integrated Manufacturing 89:102765；正式发表；截至2026-12-02核验 | S | 直接机器人6D点区间及补偿实证；区间宽度/覆盖与均值性能一起评价 | §3–4及Appendix B；复核Euler坐标、ANFIS与ensemble消融 |
| 6 | [Efficiently Improving and Quantifying Robot Accuracy In Situ](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ)；Karl Van Wyk; Joe Falco; Geraldine Cheok；2019；NIST/PMC作者稿登记IEEE Transactions on Automation Science and Engineering（正式卷期未核实）；2019作者稿；NIST/PMC登记TASE，但未核实IEEE正式卷期与DOI；PMC所列DOI实际为arXiv DOI | A | 机器人参数后验与测量链；贝叶斯校准与绝对/相对测量区别 | 方法、MCMC与验证；正式卷期未核实，不将作者稿当已确认期刊版本 |
| 7 | [Bayesian Optimal Experimental Design for Robot Kinematic Calibration](https://arxiv.org/abs/2409.10802)；Ersin Daş; Thomas Touma; Joel W. Burdick；2025；2025 IEEE International Conference on Robotics and Automation (ICRA) :1-7；ICRA2025正式会议；2024预印本，v3更新2025-03-05 | A | 任务几何与主动观测直接相关；有效姿态核、贝叶斯实验设计 | 方法、核合法性与机器人实验；需要复查代码/采样成本 |
| 8 | [Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood](https://doi.org/10.1093/bioinformatics/btp358)；Andreas Raue; Clemens Kreutz; Thomas Maiwald; Julie Bachmann; Marcel Schilling; Ursula Klingmüller; Jens Timmer；2009；Bioinformatics 25(15):1923–1929；正式发表 | S | 区别结构与实际可辨识性；剖面似然/平坦方向 | 当前仅公开摘要及索引；阅读全文后再选数值实现 |
| 9 | [Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://proceedings.mlr.press/v97/locatello19a.html)；Francesco Locatello; Stefan Bauer; Mario Lucic; Gunnar Rätsch; Sylvain Gelly; Bernhard Schölkopf; Olivier Bachem；2019；ICML; PMLR 97:4114–4124；正式发表 | S | 防止把重建或解耦指标当物理真值；无额外结构的一般不可辨识反例 | 定理及大规模实证；关注假设范围而非复现所有视觉实验 |
| 10 | [Variational Autoencoders and Nonlinear ICA: A Unifying Framework](https://proceedings.mlr.press/v108/khemakhem20a.html)；Ilyes Khemakhem; Diederik P. Kingma; Ricardo Pio Monti; Aapo Hyvärinen；2020；AISTATS; PMLR 108:2207–2217；正式发表 | S | 明确辅助变量可辨识条件；单射、充分变化、允许等价类 | 定理1–3、附录与合成恢复；代码仅在假设匹配时研究 |
| 11 | [Nonlinear blind source separation exploiting spatial nonstationarity](https://doi.org/10.1016/j.ins.2024.120365)；Mika Sipilä; Klaus Nordhausen; Sara Taskinen；2024；Information Sciences 665:120365；正式发表2024-04；本次实际阅读的是项目已有arXiv v2（2023-12-20），不是最终期刊排版PDF | A | 空间非平稳与可辨识性直接相邻；分区方差变化的spatial iVAE | 方法/定理、合成与地化实验；不能把当前平稳R视为满足假设 |
| 12 | [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/)；Carl Edward Rasmussen; Christopher K. I. Williams；2006；MIT Press；正式发表 | S | 当前R机制的精确概率参照；联合高斯条件化与核参数不确定性 | 第2章及核章节；无须先上复杂深度模型 |
| 13 | [Multi-task Gaussian Process Prediction](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf)；Edwin V. Bonilla; Kian Ming A. Chai; Christopher K. I. Williams；2007；NIPS 20；正式发表 | S | 跨轴与跨构型协方差的区别；多任务可分离核与迁移消失条件 | 模型、autokrigeability分析与实验；同网格无噪声时跨输出收益可能消失 |
| 14 | [Practical Heteroscedastic Gaussian Process Modeling for Large Simulation Experiments](https://doi.org/10.1080/10618600.2018.1458625)；Mickaël Binois; Robert B. Gramacy; Mike Ludkovski；2018；Journal of Computational and Graphical Statistics 27(4):808–821；正式发表 | A | 重复测量统计共享与噪声学习；压缩重复统计、异方差GP | 似然/Woodbury与重复实验；必须先改写相关场似然，不能直接套独立噪声 |
| 15 | [Faithful Heteroscedastic Regression with Neural Networks](https://proceedings.mlr.press/v206/stirn23a.html)；Andrew Stirn; Hans-Hermann Wessels; Megan Schertzer; Laura Pereira; Neville E. Sanjana; David A. Knowles；2023；AISTATS; PMLR 206:5593–5613；正式发表 | S | 均值与方差联合学习的真实失败机制；faithful训练的明确均值保证 | 定理1/2及消融；与标准NLL和β-NLL同容量比较，非校准保证 |
| 16 | [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437)；Tilmann Gneiting; Adrian E. Raftery；2007；Journal of the American Statistical Association 102(477):359–378；正式发表 | S | 概率目标与评价的理论依据；严格适当评分、CRPS/能量分数 | 定义、适当性定理与多变量评分；理论方法可直接作为评价储备 |
| 17 | [Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities](https://doi.org/10.1175/MWR-D-14-00269.1)；Michael Scheuerer; Thomas M. Hamill；2015；Monthly Weather Review 143(4):1321–1334；正式发表 | A | 边际分布好却空间依赖错误的诊断；变差分数 | 理论限制及相关错误实验；必须同均值/ES联合使用 |
| 18 | [In Search of Lost Domain Generalization](https://openreview.net/forum?id=lQdXeXDoWtI)；Ishaan Gulrajani; David Lopez-Paz；2021；ICLR 2021；正式会议论文；本地全文为2020 arXiv v1，最终会议版题录独立核验 | S | 防止以不公平模型选择制造泛化收益；域留出、等预算超参选择与强ERM | 实验协议和模型选择；先复核本项目划分，再选DG算法 |
| 19 | [Robust prediction under missingness shifts](https://arxiv.org/abs/2406.16484)；Patrick Rockenschaub; Zhicong Xian; Alireza Zamanian; Marta Piperno; Octavia-Andreea Ciora; Elisabeth Pachl; Narges Ahmidi；2024；arXiv；预印本；未核实正式接收；不能将匿名under-review稿当ICLR发表 | A | 区分缺失数量和缺失机制偏移；NeuMISE及缺失机制假设 | 理论、MAR/MNAR反例与实验；仅预印本，不能给一般缺失鲁棒保证 |
| 20 | [Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design](https://proceedings.mlr.press/v139/foster21a.html)；Adam Foster; Desi R. Ivanova; Ilyas Malik; Tom Rainforth；2021；ICML 2021, PMLR 139；正式会议论文 | A | 观测数量之外的信息价值；序贯EIG与摊销设计 | 定理、模型错配与时间成本；后续支线才能改变冻结支持协议 |
| 21 | [Distribution-free inference with hierarchical data](https://doi.org/10.1145/3786352)；Yonghoon Lee; Rina Foygel Barber; Rebecca Willett；2026；ACM Journal of Data Science（online 2026-03-19）；正式在线发表2026；全文阅读版本为作者2025-08-02 v4，初稿2023 | S | 安装/场内相关下的统计单位；HCP/HCP²与新组支持条件 | 定理、Remark1和重复结构；最终期刊版与所读作者稿差异待逐字复核 |
| 22 | [Conformal Prediction for Hierarchical Data](https://arxiv.org/abs/2411.13479)；Guillaume Principato; Gilles Stoltz; Yvenn Amara-Ouali; Yannig Goude; Bachir Hamrouche; Jean-Michel Poggi；2026；Transactions on Machine Learning Research, May 2026；正式期刊论文2026；初稿2024，已读v4 2026-05-27首页注明TMLR | A | 总量与分量概率区域一致性；线性输出协调及联合区域 | 方法及WLS/MinT消融；已硬闭合模型可能无需投影 |
| 23 | [Generalized Hierarchical Conformal Prediction](https://arxiv.org/abs/2608.15500)；Soham Mallick; Eric Tchetgen Tchetgen; Edgar Dobriban; Yonghoon Lee；2026；arXiv；预印本2026-08-16 v1；未核实正式接收 | A | 2026支持条件化组级覆盖理论；不等组规模与新组支持的对称构造 | 定理2.1 A1–A3及补充；空间相关固定网格不在现成保证内，先研究条件 |
| 24 | [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf)；Anastasios N. Angelopoulos; Stephen Bates; Adam Fisch; Lihua Lei; Tal Schuster；2024；ICLR 2024；正式会议论文 | A | 把可信度转成可检验风险目标；有界单调损失的风险控制 | 定理、反例及补测/拒绝规则适配；不要直接套任意选择策略 |


## D24：Compensation of Geometric, Backlash, and Thermal Drift Errors Using a Universal Industrial Robot Model

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Pirmin Sigron; Ivo Aschwanden; Markus Bambach；2024；IEEE Transactions on Automation Science and Engineering 21:6615-6627 |
| 正式链接/DOI | [10.1109/TASE.2023.3328835](https://doi.org/10.1109/TASE.2023.3328835) |
| 状态/版本 | 2023-11-06在线；正式卷期2024-10，TASE21(4):6615–6627 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；§II—IV模型/标定/实验；Discussion/Conclusion；PDF p2摘要；p11 §VI-C热漂移数值及表V—VI；p12表VII；p12—13讨论；表图未逐格转录 |
| 核心方法 | 通用POE机器人模型，联合几何/背隙/热膨胀参数拟合，同一测量序列 |
| 理论/可辨识前提 | 参数冗余和模型完整性处理；实验可辨识不等于跨结构无条件唯一性； |
| 作者实际结果 | 摘要平均位置误差：KR16 3.39→0.13 mm，KR30 0.36→0.12 mm；§VI-C未见热激励下固定参考位姿最大热漂移0.38→0.10 mm |
| 局限与不支持的结论 | 物理模型普适表示≠参数跨结构泛化；本项目未采温度，不能直接并入R |
| 本项目启发（分析） | 已有真正多物理源联合模型，必须作为创新边界基准 |
| 进一步阅读 | §模型、标定、分量消融及补充材料；先核实参数辨识与来源预测的边界 |


## D25：A Unified Calibration Framework for High-Accuracy Articulated Robot Kinematics

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Philip Tobuschat; Simon Duenser; Markus Bambach; Ivo Aschwanden；2026；arXiv:2601.16638v1 |
| 正式链接/DOI | [10.48550/arXiv.2601.16638](https://arxiv.org/abs/2601.16638) |
| 状态/版本 | 2026-01-23 v1预印本；截至本轮未核实正式期刊发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；§I—VII，§III-D正则、§V验证、§VI结果、§VII-C局限；PDF p6 §III-D；p9 表I；p10 Fisher；p12局限 |
| 核心方法 | 每个物理效应作为虚拟关节；解析梯度Gauss-Newton+正则；时间CV/消融/Fisher谱 |
| 理论/可辨识前提 | §III-D明确承认柔顺与joint模型之间唯一识别不保证；λJ=1e-5选定分配。Fisher良好不是全局物理唯一性定理； |
| 作者实际结果 | 5折时间CV表I：几何模型验证mean102.3 μm，完整mean26.8/max97.4 μm；另行去除rolling-mean热漂移后平均重复离差6.26 μm、RP14.52 μm（非直接R真值） |
| 局限与不支持的结论 | 最接近的物理多源模型仍以正则解决G/E-like重叠；单机；余误差含未建模确定项 |
| 本项目启发（分析） | 优先S：既是强近邻，也直接显示分解可辨识性不能由总误差小自动推出 |
| 进一步阅读 | §III–V、附录、表I/消融；先核代码如何处置等效解；仅预印本 |


## D09：Simultaneous compensation of geometric and compliance errors for robotics with consideration of variable payload effects

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Hung-Ming Li; Chien-Kuan Liu; Yong-Chun Yang; Meng-Shiun Tsai；2024；Mechatronics 102:103228 |
| 正式链接/DOI | [10.1016/j.mechatronics.2024.103228](https://www.sciencedirect.com/science/article/pii/S095741582400093X) |
| 状态/版本 | 正式发表；截至2026-12-02核验 |
| 证据级别/已读位置 | P 部分正文/索引/摘要；公开Abstract、Introduction及章节概览；出版商Abstract与Introduction；§3变负载方法摘要 |
| 核心方法 | 变负载先估柔顺系数，再给定系数识别几何和连杆参数，生成校准轨迹 |
| 理论/可辨识前提 | 明确指出柔顺与连杆参数耦合；利用负载变化分阶段解耦；全局唯一性未核实； |
| 作者实际结果 | 摘要定位精度改善80%—90%；逐负载表值未核实 |
| 局限与不支持的结论 | 阶段估计误差会传播；独立真实分量标签和严格唯一性需全文确认 |
| 本项目启发（分析） | 负载变化可为G/E区分提供额外激励，是否足够取决于观测秩；也可由其他独立物理测量提供约束；不能据此断言负载激励是一般必要条件。 |
| 进一步阅读 | 目前部分正文；优先获取完整方法/实验，再据此推荐具体算法 |


## D02：A Comprehensive On-Load Calibration Method for Industrial Robots Based on a Unified Kinetostatic Error Model and Gaussian Process Regression

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Yaohua Zhou; Chin-Yin Chen; Ye Tang; Hongyu Wan; Jingbo Luo; Guilin Yang; Chi Zhang；2024；IEEE Transactions on Instrumentation and Measurement 73:1003611 |
| 正式链接/DOI | [10.1109/TIM.2024.3374291](https://ieeexplore.ieee.org/document/10462209/) |
| 状态/版本 | 正式发表；截至2026-12-02核验 |
| 证据级别/已读位置 | A 仅摘要/官方公开信息；摘要/题录；官方摘要 |
| 核心方法 | LPOE+力Jacobian统一运动静力误差；几何/变形参数同标定；贝叶斯优化GPR拟合残差 |
| 理论/可辨识前提 | 摘要称同时校准；未核实秩/唯一性证明； |
| 作者实际结果 | 官方摘要相对比较方法提升约8.1%—54.8%；基准细节未核实，不作统一排名 |
| 局限与不支持的结论 | 缺全文；无独立分量精度、跨型号和覆盖结果可据 |
| 本项目启发（分析） | G/E机理联合识别+残差的近邻；优先获取全文 |
| 进一步阅读 | 目前仅摘要；阅读全文是进入实现候选的前提 |


## D01：Quantification of uncertainty in robot pose errors and calibration of reliable compensation values

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Teng Zhang; Fangyu Peng; Rong Yan; Xiaowei Tang; Runpeng Deng; Jiangmiao Yuan；2024；Robotics and Computer-Integrated Manufacturing 89:102765 |
| 正式链接/DOI | [10.1016/j.rcim.2024.102765](https://www.sciencedirect.com/science/article/pii/S0736584524000516) |
| 状态/版本 | 正式发表；截至2026-12-02核验 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；§2—5；§4.2.3消融；Appendix B误差定义；PDF p4 §3.1.1；p12表2—3；p13表4；p10表1划分；p18—19 Appendix B |
| 核心方法 | LSTM点预测+上下界网络，覆盖-区间宽度损失、ensemble与ANFIS补偿值校准 |
| 理论/可辨识前提 | 未给出物理多源可辨识性证据； |
| 作者实际结果 | LINE完整流程（含ANFIS校准）位置/Euler姿态RMSE 0.012 mm/0.006°，PICP 0.997/0.999（表2—3）；纯ensemble校准前为0.023 mm/0.015°（表4） |
| 局限与不支持的结论 | 区间高覆盖不等于多维联合校准；没有G/E/R真值；运动序列信息多于静态到位接口 |
| 本项目启发（分析） | 点区间联合预测与补偿评价的直接基线；不能作为真实误差源分解证据 |
| 进一步阅读 | §3–4及Appendix B；复核Euler坐标、ANFIS与ensemble消融 |


## D12：Efficiently Improving and Quantifying Robot Accuracy In Situ

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Karl Van Wyk; Joe Falco; Geraldine Cheok；2019；NIST/PMC作者稿登记IEEE Transactions on Automation Science and Engineering（正式卷期未核实） |
| 正式链接/DOI | [原始论文](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ) |
| 状态/版本 | 2019作者稿；NIST/PMC登记TASE，但未核实IEEE正式卷期与DOI；PMC所列DOI实际为arXiv DOI |
| 证据级别/已读位置 | F 全文关键章节/定向核验；§II—VII；后验、三种精度与独立验证；PDF §IV—VII；表VIII |
| 核心方法 | 零偏及传感器配准的Bayesian/MCMC标定，传播参数与误差模型不确定性 |
| 理论/可辨识前提 | 未给出物理多源可辨识性证据； |
| 作者实际结果 | 验证集表VIII，激光跟踪post-registration absolute mean=1.509 mm；不能与relative 0.492 mm混淆 |
| 局限与不支持的结论 | 仅更新zero-offset；作者估计剩余误差主要无法由零偏后验解释；不是空间R协方差模型 |
| 本项目启发（分析） | 区分参数认知误差、残差与测量链；校准只能降低可解释系统项 |
| 进一步阅读 | 方法、MCMC与验证；正式卷期未核实，不将作者稿当已确认期刊版本 |


## D27：Bayesian Optimal Experimental Design for Robot Kinematic Calibration

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Ersin Daş; Thomas Touma; Joel W. Burdick；2025；2025 IEEE International Conference on Robotics and Automation (ICRA) :1-7 |
| 正式链接/DOI | [10.1109/ICRA55743.2025.11127428](https://arxiv.org/abs/2409.10802) |
| 状态/版本 | ICRA2025正式会议；2024预印本，v3更新2025-03-05 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；§I—VI；核正定性反例、方法、仿真/实机、结论；arXiv HTML §III Example1/Matérn，§IV—V；正式版本差异未逐字比对 |
| 核心方法 | S³×R³几何有效Riemannian Matérn核GP-BO选位姿；测地误差目标；QP校准DH |
| 理论/可辨识前提 | 主动选姿改善数据条件；几何误差辨识不保证G/E分离； |
| 作者实际结果 | 作者实机与仿真验证；本轮不抄录尚未逐表核验数值 |
| 局限与不支持的结论 | 2023方法的四元数独立高斯问题被本论文主动修正；BO目标最优化保证不等于整个场风险最小化 |
| 本项目启发（分析） | S/A：姿态核与预算设计；当前小误差切空间与全SO3建模应区分 |
| 进一步阅读 | 方法、核合法性与机器人实验；需要复查代码/采样成本 |


## X01：Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Andreas Raue; Clemens Kreutz; Thomas Maiwald; Julie Bachmann; Marcel Schilling; Ursula Klingmüller; Jens Timmer；2009；Bioinformatics 25(15):1923–1929 |
| 正式链接/DOI | [10.1093/bioinformatics/btp358](https://doi.org/10.1093/bioinformatics/btp358) |
| 状态/版本 | 正式发表 |
| 证据级别/已读位置 | P 部分正文/索引/摘要；公开摘要；全文索引中的讨论及结果表1；DOI出版页；机构库https://opus.bibliothek.uni-augsburg.de/opus4/frontdoor/index/index/docId/113236；原文PDF索引页7 |
| 核心方法 | 固定一个参数、优化其余参数，检查剖面似然和置信界；识别平坦方向并指导补充测量。 |
| 理论/可辨识前提 | 结构不可辨识与数据不足引起的实际不可辨识应区分；局部曲率置信区间可能掩盖长平坦方向。；正确观测/噪声模型、足够可靠的约束优化；有限数值剖面不是任意非线性系统全局唯一性的证明。 |
| 作者实际结果 | 作者在生物动力学模型展示结构与实际不辨识；公开原文索引显示额外绝对浓度测量可约束原先的自由度。未转用其数值到机器人。 |
| 局限与不支持的结论 | 原始PDF下载受限；本条只采用出版信息、公开摘要和原文索引片段，不宣称完整读过方法/消融。 |
| 本项目启发（分析） | [推断] 对各support预算/观测mask分别做秩、条件数及剖面似然；重复次数增加不能消除结构零空间。 |
| 进一步阅读 | 当前仅公开摘要及索引；阅读全文后再选数值实现 |


## X03：Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Francesco Locatello; Stefan Bauer; Mario Lucic; Gunnar Rätsch; Sylvain Gelly; Bernhard Schölkopf; Olivier Bachem；2019；ICML; PMLR 97:4114–4124 |
| 正式链接/DOI | [原始论文](https://proceedings.mlr.press/v97/locatello19a.html) |
| 状态/版本 | 正式发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；Introduction；理论部分；Experiments；Discussion；全文第3–5节；PMLR完整标题/作者/会议信息 |
| 核心方法 | 理论反例与大规模解耦表示实验。 |
| 理论/可辨识前提 | 在无额外数据/模型归纳偏置时，存在不同混合潜变量产生相同观测分布，无法唯一选择真实解耦因素。；结论针对缺乏监督和额外假设的一般问题；不能外推为所有物理监督/干预问题都不可能。 |
| 作者实际结果 | 作者比较逾12,000模型、7个数据集；解耦指标、无监督模型选择和下游样本效率并不稳定支持常见主张。 |
| 局限与不支持的结论 | 主要是合成/视觉因素；并未证明某个机器人误差观测算子不可辨识，需独立分析。 |
| 本项目启发（分析） | [推断] 总误差闭合、潜变量互不相关或重建好都不足证明G/E物理正确；必须补标签、锚点、结构或干预证据。 |
| 进一步阅读 | 定理及大规模实证；关注假设范围而非复现所有视觉实验 |


## X05：Variational Autoencoders and Nonlinear ICA: A Unifying Framework

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Ilyes Khemakhem; Diederik P. Kingma; Ricardo Pio Monti; Aapo Hyvärinen；2020；AISTATS; PMLR 108:2207–2217 |
| 正式链接/DOI | [原始论文](https://proceedings.mlr.press/v108/khemakhem20a.html) |
| 状态/版本 | 正式发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；定理1–4；实验；附录讨论；全文第5–6页定理与条件，第6–8页实验；PMLR |
| 核心方法 | 辅助变量条件化的因子化指数族先验，配合VAE似然学习。 |
| 理论/可辨识前提 | 定理1先识别充分统计量到可逆线性变换；进一步条件缩小至逐分量/排列。nk+1个辅助条件构成自然参数差矩阵满秩，而非nk+1个样本即可学习。；生成映射单射；噪声特征函数几乎处处非零；充分统计量独立；辅助变化矩阵满秩；一致估计还需真后验在变分族内及全局最优。 |
| 作者实际结果 | 合成非平稳数据支持可辨识模型恢复；作者明确指出仅高斯均值变化可保留正交不确定性。机器人误差指标未报告。 |
| 局限与不支持的结论 | 一般G+E+R求和不是对所有潜变量单射；条件独立未必成立；定理不自动给G/E标签、物理尺度或有限样本保证。 |
| 本项目启发（分析） | [推断] S级理论审查：逐项验证单射/激励/等价类；iVAE结构只列备选，不能代替物理可观测性。 |
| 进一步阅读 | 定理1–3、附录与合成恢复；代码仅在假设匹配时研究 |


## X19：Nonlinear blind source separation exploiting spatial nonstationarity

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Mika Sipilä; Klaus Nordhausen; Sara Taskinen；2024；Information Sciences 665:120365 |
| 正式链接/DOI | [10.1016/j.ins.2024.120365](https://doi.org/10.1016/j.ins.2024.120365) |
| 状态/版本 | 正式发表2024-04；本次实际阅读的是项目已有arXiv v2（2023-12-20），不是最终期刊排版PDF |
| 证据级别/已读位置 | F 全文关键章节/定向核验；§1–3假设与iVAE；§4 scaled MASHAP；§5六模拟；§6真实地化/10折；§7–8结论局限；本地v2 PDF第4–5页方法，第7–9页模拟，第13–14页表2，第15页局限；arXiv abs页面journal reference确认期刊DOI |
| 核心方法 | 以空间分区one-hot作为辅助变量，拟合条件独立Gaussian潜变量iVAE；潜变量分别kriging再经解码器推回观测；scaled MASHAP解释特征贡献。 |
| 理论/可辨识前提 | 援引iVAE的无限数据辨识结果；高斯潜变量方差须随辅助空间分区充分变化，混合可逆光滑；恢复至排列/带符号尺度等价。；观察和潜维对应，给定辅助变量源条件独立，混合映射可逆，空间非平稳提供足够自然参数变化。平稳强相关单实现的样本方差差异只提供经验恢复，不自动满足总体辨识定理。 |
| 作者实际结果 | 6种模拟设置，每次5000位置、3源、1000重复、1–3层混合；GEMAS随机10折，v2表2 iVAE+ordinary kriging RMSE0.4201、cokriging0.4252（clr化学变量单位，不是mm）。 |
| 局限与不支持的结论 | 已有PDF是v2；真实地化数据没有源真值，仅解释性与预测验证；只研究Gaussian源，错设/异常值待研究；低空间变异平稳设置较差；解混时输入观测x，不能将query总误差偷作预测输入。 |
| 本项目启发（分析） | [推断] 空间随机场与可辨潜表示的直接桥梁，A级理论/边界阅读、B级待验证方法；当前R平稳同核且位置各轴等方差，不提供本文所需空间方差变化，潜场也不是GE物理标签。SHAP贡献不同于项目基于真实物理机制开关的Shapley标签。 |
| 进一步阅读 | 方法/定理、合成与地化实验；不能把当前平稳R视为满足假设 |


## X20：Gaussian Processes for Machine Learning

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Carl Edward Rasmussen; Christopher K. I. Williams；2006；MIT Press |
| 正式链接/DOI | [原始论文](https://gaussianprocess.org/gpml/) |
| 状态/版本 | 正式发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；第2章PDF pp.1–12，§2.1–2.4；第2章PDF pp.1–12，§2.1–2.4 |
| 核心方法 | GP条件分布与核 |
| 理论/可辨识前提 | 联合高斯条件化、正定核；选择的核/似然合理；超参数未知时需积分或估计 |
| 作者实际结果 | 教材推导；不提供机器人G/E/R实验 |
| 局限与不支持的结论 | 模型正确性不同于分布无关保证；这里只核对第2章 |
| 本项目启发（分析） | R同场后验与新场先验的基线 |
| 进一步阅读 | 第2章及核章节；无须先上复杂深度模型 |


## X21：Multi-task Gaussian Process Prediction

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Edwin V. Bonilla; Kian Ming A. Chai; Christopher K. I. Williams；2007；NIPS 20 |
| 正式链接/DOI | [原始论文](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf) |
| 状态/版本 | 正式发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；PDF pp.2–4 §2–3；p7 Fig1/Table1；PDF pp.2–4 §2–3；p7 Fig1/Table1 |
| 核心方法 | 可分离多输出GP |
| 理论/可辨识前提 | K_task⊗K_input；PSD任务协方差；共享输入核；参数量与数据匹配 |
| 作者实际结果 | 编译器/学校数据比较独立GP；无噪声完整块设计会出现跨任务迁移抵消 |
| 局限与不支持的结论 | 相关输出并非总能提高均值；自由任务矩阵需数据 |
| 本项目启发（分析） | 6D R与跨构型联合，不能将latent因子命名为物理来源 |
| 进一步阅读 | 模型、autokrigeability分析与实验；同网格无噪声时跨输出收益可能消失 |


## X22：Practical Heteroscedastic Gaussian Process Modeling for Large Simulation Experiments

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Mickaël Binois; Robert B. Gramacy; Mike Ludkovski；2018；Journal of Computational and Graphical Statistics 27(4):808–821 |
| 正式链接/DOI | [10.1080/10618600.2018.1458625](https://doi.org/10.1080/10618600.2018.1458625) |
| 状态/版本 | 正式发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；arXiv PDF pp.3–4,9,18,20,23；§2–5；arXiv PDF pp.3–4,9,18,20,23；§2–5 |
| 核心方法 | hetGP、重复统计与Woodbury恒等式 |
| 理论/可辨识前提 | 均值GP+log方差GP；似然等价缩减；给定均值后的观测噪声独立；平滑方差结构 |
| 作者实际结果 | 摩托车、库存、流行病模拟；重复结构可减少矩阵分解成本 |
| 局限与不支持的结论 | 噪声本身不是当前跨q相关R；点估计方差未完整积分 |
| 本项目启发（分析） | 借鉴重复汇聚，不能照搬独立噪声似然 |
| 进一步阅读 | 似然/Woodbury与重复实验；必须先改写相关场似然，不能直接套独立噪声 |


## X28：Faithful Heteroscedastic Regression with Neural Networks

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Andrew Stirn; Hans-Hermann Wessels; Megan Schertzer; Laura Pereira; Neville E. Sanjana; David A. Knowles；2023；AISTATS; PMLR 206:5593–5613 |
| 正式链接/DOI | [原始论文](https://proceedings.mlr.press/v206/stirn23a.html) |
| 状态/版本 | 正式发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；PDF pp.1–6；Definition1–2, Theorem1, Eq5, §3.1–3.2；PDF pp.1–6；Definition1–2, Theorem1, Eq5, §3.1–3.2 |
| 核心方法 | faithful均值/方差优化 |
| 理论/可辨识前提 | 同初始化/随机性下均值及共享干路更新等于SSE；Theorem1；相同均值子网、优化器及随机过程；方差梯度与共享干路隔离 |
| 作者实际结果 | UCI十折与两项单独消融；共同修改保证均值训练轨迹一致 |
| 局限与不支持的结论 | 不是任意架构/优化步骤/真实方差校准定理 |
| 本项目启发（分析） | 概率扩展的均值保全基线；对总量/分量分别检查 |
| 进一步阅读 | 定理1/2及消融；与标准NLL和β-NLL同容量比较，非校准保证 |


## X29：Strictly Proper Scoring Rules, Prediction, and Estimation

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Tilmann Gneiting; Adrian E. Raftery；2007；Journal of the American Statistical Association 102(477):359–378 |
| 正式链接/DOI | [10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437) |
| 状态/版本 | 正式发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；PDF p7 §4.1及全文公式定向核查；PDF p7 §4.1及全文公式定向核查 |
| 核心方法 | 适当概率评分 |
| 理论/可辨识前提 | 期望评分在真实分布最优；可积性/概率族；严格适当与适当有别 |
| 作者实际结果 | 理论推导及示例；并非机器人方法或统一RMSE基准 |
| 局限与不支持的结论 | 评分好不自动保证每个条件分组覆盖 |
| 本项目启发（分析） | NLL/CRPS/ES/区间评分基础 |
| 进一步阅读 | 定义、适当性定理与多变量评分；理论方法可直接作为评价储备 |


## X30：Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Michael Scheuerer; Thomas M. Hamill；2015；Monthly Weather Review 143(4):1321–1334 |
| 正式链接/DOI | [10.1175/MWR-D-14-00269.1](https://doi.org/10.1175/MWR-D-14-00269.1) |
| 状态/版本 | 正式发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；PDF pp.3,5；Eq3–4和§3；PDF pp.3,5；Eq3–4和§3 |
| 核心方法 | 变差分数 |
| 理论/可辨识前提 | 成对差值p阶矩评分，非负权重；有限所需矩；分量尺度可比较 |
| 作者实际结果 | 模拟与五处风场数据比较；较ES更敏感于相关错设 |
| 局限与不支持的结论 | 不严格适当，无法检测共同偏移；需与边际/ES联合 |
| 本项目启发（分析） | R空间依赖专门评分，避免仅逐点PICP |
| 进一步阅读 | 理论限制及相关错误实验；必须同均值/ES联合使用 |


## X42：In Search of Lost Domain Generalization

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Ishaan Gulrajani; David Lopez-Paz；2021；ICLR 2021 |
| 正式链接/DOI | [原始论文](https://openreview.net/forum?id=lQdXeXDoWtI) |
| 状态/版本 | 正式会议论文；本地全文为2020 arXiv v1，最终会议版题录独立核验 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；Introduction；模型选择规则；实验协议；结果与讨论；v1附录；本地v1 PDF pp.1,5–7；正式元数据 OpenReview；最终版下载受403/浏览器挑战 |
| 核心方法 | DomainBed：统一实现、数据划分、超参数预算与模型选择，比较 ERM 和域泛化算法 |
| 理论/可辨识前提 | 经验性基准研究，不是任意 OOD 理论保证；将模型选择视作完整算法组成；相同骨干、训练预算、域划分、选择协议；oracle 测试域选择必须与部署可用信息分开 |
| 作者实际结果 | 作者（本地v1）：7个数据集、9个当时纳入算法、20组超参数搜索、3次重复；公平调参后 ERM 很强，未见算法平均提升超过1个百分点。最终版算法数量有变化，本报告不混合版本 |
| 局限与不支持的结论 | 主要图像分类；不能证明所有 DG 无效；最终正式全文因访问挑战未获取，定量描述严格归属于v1 |
| 本项目启发（分析） | 推断：跨结构留出、源域验证、等预算强 ERM 必须先建立；优先级 S |
| 进一步阅读 | 实验协议和模型选择；先复核本项目划分，再选DG算法 |


## X47：Robust prediction under missingness shifts

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Patrick Rockenschaub; Zhicong Xian; Alireza Zamanian; Marta Piperno; Octavia-Andreea Ciora; Elisabeth Pachl; Narges Ahmidi；2024；arXiv |
| 正式链接/DOI | [原始论文](https://arxiv.org/abs/2406.16484) |
| 状态/版本 | 预印本；未核实正式接收；不能将匿名under-review稿当ICLR发表 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；Introduction；缺失偏移命题；NeuMISE；模拟与半合成实验；讨论；PDF pp.1,3–4,8–9；arXiv题录无journal-ref |
| 核心方法 | 分析不同缺失机制下 Bayes 预测器变化；NeuMISE 对缺失坐标迭代填补并保留已观测坐标 |
| 理论/可辨识前提 | 完整数据联合分布固定时，源/目标均可忽略的缺失变化可保持按模式条件 Bayes 预测器不变；非可忽略改变可能造成预测器变化；必须区分完整数据分布变化与掩码机制变化；MNAR无普适保证；缺失模式支持/正性仍重要 |
| 作者实际结果 | 作者：100000训练、10000验证、10000测试、10次重复；部分“缺失变少”情境 NeuMiss 退化，NeuMISE 更稳健；半合成 LBIDD 多方法相近，不存在全面领先 |
| 局限与不支持的结论 | 预印本；多为模拟/半合成；Y依赖缺失时原域捷径会跨域失效；不解决一般 MNAR识别 |
| 本项目启发（分析） | 推断：预算档位改变与元数据缺失机制改变应分别设实验；评估“信息更多反而更差”及掩码捷径，A |
| 进一步阅读 | 理论、MAR/MNAR反例与实验；仅预印本，不能给一般缺失鲁棒保证 |


## X49：Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Adam Foster; Desi R. Ivanova; Ilyas Malik; Tom Rainforth；2021；ICML 2021, PMLR 139 |
| 正式链接/DOI | [原始论文](https://proceedings.mlr.press/v139/foster21a.html) |
| 状态/版本 | 正式会议论文 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；Introduction；EIG分解；sPCE理论；实验/时延；PDF pp.1–5,8(时延与EIG表) |
| 核心方法 | 离线学习 history→下一设计的策略，以序贯对比估计优化总期望信息增益(EIG) |
| 理论/可辨识前提 | sPCE 是总 EIG 下界，在相应假设下随对比样本数 L 收敛，偏差 O(1/L)；可模拟生成模型和先验、可评估似然/合适梯度估计；设计/目标参数明确；先验或模型错配有风险 |
| 作者实际结果 | 作者时间折扣20问实验：DAD 部署0.0901秒、Badapted25.2679秒；EIG界分别5.021–5.123和4.454–4.536；不是机器人数据 |
| 局限与不支持的结论 | 离线训练有成本；信息增益依赖模型，未必等于误差预测收益；零信息方向不能靠优化凭空辨识 |
| 本项目启发（分析） | 推断：优先研究物理参数 Fisher/敏感度与EIG，区分更多构型、更多负载、更多独立重复的价值；冻结预算基准之后再比较主动采样 |
| 进一步阅读 | 定理、模型错配与时间成本；后续支线才能改变冻结支持协议 |


## X53：Distribution-free inference with hierarchical data

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Yonghoon Lee; Rina Foygel Barber; Rebecca Willett；2026；ACM Journal of Data Science（online 2026-03-19） |
| 正式链接/DOI | [10.1145/3786352](https://doi.org/10.1145/3786352) |
| 状态/版本 | 正式在线发表2026；全文阅读版本为作者2025-08-02 v4，初稿2023 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；Introduction；hierarchical exchangeability；HCP定理；Remark1；HCP²；Lorenz96实验；作者v4 PDF pp.1,6–8(定理/Remark1),18,25–26；Crossref:online2026-03-19 |
| 核心方法 | 按组拆分训练/校准，先对组等权、再对组内观测等权构造 HCP；HCP² 进一步控制条件误覆盖二阶矩 |
| 理论/可辨识前提 | 组交换性和组内交换性下 HCP 新组边缘覆盖≥1−α；有限组数给离散粒度；HCP²需特定重复观测结构，控制E[条件误覆盖²]而非逐输入条件覆盖；完整独立组数量比总行数关键；固定网格空间相关数据不自动满足其组内交换性。Remark1允许等组规模、对称分数构造下使用测试组少量观测，不能声称完全不能用support |
| 作者实际结果 | 作者含仿真、真实数据及 Lorenz96重复动力系统实验；模型更难预测时 HCP² 区间明显变宽，体现更强控制代价；不把特定仿真宽度换算本项目 |
| 局限与不支持的结论 | 组大小/支持采样改变需重新审查交换性；HCP²重复条件独立假设与同场跨q相关不相同；正式在线最终版内容未逐字比对 |
| 本项目启发（分析） | 推断：S级阅读，定义独立校准单位首要参考。按安装或更高结构簇聚合分数可借鉴，但需要证明/检验相应部署抽样假设 |
| 进一步阅读 | 定理、Remark1和重复结构；最终期刊版与所读作者稿差异待逐字复核 |


## X57：Conformal Prediction for Hierarchical Data

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Guillaume Principato; Gilles Stoltz; Yvenn Amara-Ouali; Yannig Goude; Bachir Hamrouche; Jean-Michel Poggi；2026；Transactions on Machine Learning Research, May 2026 |
| 正式链接/DOI | [原始论文](https://arxiv.org/abs/2411.13479) |
| 状态/版本 | 正式期刊论文2026；初稿2024，已读v4 2026-05-27首页注明TMLR |
| 证据级别/已读位置 | F 全文关键章节/定向核验；Introduction；投影方法；覆盖/体积理论；合成实验；估计误差讨论；v4 PDF pp.1,8–12；TMLR官方目录 https://www.jmlr.org/tmlr/papers/ 核对2026年5月 |
| 核心方法 | y=H y_bottom，投影/MinT/WLS协调到线性一致子空间，再做分量区间或联合椭球共形 |
| 理论/可辨识前提 | 投影PH=H；i.i.d.校准下覆盖；更小联合体积可证明；分量效率比较需椭圆分布/有限二阶矩等条件；oracle协方差MinT有最优性；数据拆分让投影估计与校准独立；已知精确线性约束；有限样本协方差估计可能不稳 |
| 作者实际结果 | 作者最终版合成实验：6种层级、16–1801节点；WLS 总区间长度相对直接法减15–65%；MinT在最大两个层级可劣于直接法，真实数据实验未见 |
| 局限与不支持的结论 | hierarchical这里是输出求和层级，不是独立安装的分组采样；一致性不证明物理分解正确；已硬闭合的输出无需重复投影 |
| 本项目启发（分析） | 推断：A/B级总误差与G/E/R联合置信集约束；须在同一左平凡化chart中审查线性闭合，不能把Cartesian加法和SE(3)混同 |
| 进一步阅读 | 方法及WLS/MinT消融；已硬闭合模型可能无需投影 |


## X59：Generalized Hierarchical Conformal Prediction

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Soham Mallick; Eric Tchetgen Tchetgen; Edgar Dobriban; Yonghoon Lee；2026；arXiv |
| 正式链接/DOI | [原始论文](https://arxiv.org/abs/2608.15500) |
| 状态/版本 | 预印本2026-08-16 v1；未核实正式接收 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；Introduction；A1–A3；Algorithm1；定理2.1；实验；附录与HCP比较；PDF pp.1,5–8(A3在p6),14(表4),16(ACS),20(与HCP假设比较) |
| 核心方法 | 使用新组o条观测局部适配，随机 donor 组规模与对称切分，使校准/新组角色可交换；按组加权共形 |
| 理论/可辨识前提 | 定理2.1在A1组特征/生成律交换、A2参考组样本数可交换且对生成律无信息、A3条件组内i.i.d.与跨组独立下有限样本新组边缘覆盖；组大小非信息性；条件组内i.i.d.比HCP组内交换性更强；同一固定q网格的空间相关R不自动满足。目标结构簇OOD也可能破坏组交换性 |
| 作者实际结果 | 作者表4：K=20,N=21,α=.1,o=20时加权GHCP宽13.57、非加权26.68，覆盖.893(.010)/.892(.010)；1000次ACS实验中少量新组观测可缩短区间；均非机器人 |
| 局限与不支持的结论 | 预印本；理论不直接覆盖空间随机场/主动选择q/结构OOD；近似条件不能当已证明；n=3重复不等于大量独立组 |
| 本项目启发（分析） | 推断：A级最新理论阅读但本项目直接应用B；值得研究“同场支持条件化后按独立安装校准”的专门构造，先证明对称性与交换性 |
| 进一步阅读 | 定理2.1 A1–A3及补充；空间相关固定网格不在现成保证内，先研究条件 |


## X55：Conformal Risk Control

| 项目 | 记录 |
| --- | --- |
| 作者/来源 | Anastasios N. Angelopoulos; Stephen Bates; Adam Fisch; Lihua Lei; Tal Schuster；2024；ICLR 2024 |
| 正式链接/DOI | [原始论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf) |
| 状态/版本 | 正式会议论文 |
| 证据级别/已读位置 | F 全文关键章节/定向核验；Introduction；Algorithm1；定理及近紧界；非单调反例；应用；正式PDF pp.1,3–4,13；附录反例 |
| 核心方法 | 选择λ使 n/(n+1)Rhat_n(λ)+B/(n+1)≤α，控制新样本期望有界损失 |
| 理论/可辨识前提 | 在交换性、L_i(λ)单调非增/右连续、上界B、安全最大λ等条件下 E[L_new(λhat)]≤α；近紧界 O(1/n)；必须定义符合条件的有界风险及参数方向；校准单位可交换；期望风险与高概率条件风险不同 |
| 作者实际结果 | 作者含图像分割、多标签分类等；理论给明确样本有限的期望风险保证；非单调反例可使风险达到B |
| 局限与不支持的结论 | 不能直接对任意拒绝预测策略套公式；平均风险控制不保证每个安装/结构风险；风险/区间越保守可能不可用 |
| 本项目启发（分析） | 推断：A/S级将位姿超差风险、请求补充测量规则形式化；先固定损失和统计单位再做校准 |
| 进一步阅读 | 定理、反例及补测/拒绝规则适配；不要直接套任意选择策略 |
