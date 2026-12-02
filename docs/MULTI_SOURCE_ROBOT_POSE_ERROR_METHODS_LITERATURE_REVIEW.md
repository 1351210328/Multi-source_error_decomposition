# 机器人多源位姿误差预测与分解方法：系统性文献调研与研究决策依据

检索与文件核验截止：**2026-12-02（Asia/Shanghai）**。本报告是方法研究储备，不重新定义输入输出，不提出最终网络或实施算法。

| 范围/证据口径 | 本次记录 |
| --- | --- |
| 代码基线 | 本机完整Git工作区 `E:/1/MyPaper/第二项工作/项目代码`；HEAD `6e7526268e8bbd66d3fe866e5992174bf4c67db6`。先核查V8/V9，再核查当前v5.3.2 G/E/R；不依赖对话摘要。 |
| 文献规模 | 83条去重学术来源：机器人相关组27篇（26篇直接研究、1篇邻接UQ研究D08），跨领域方法/经典理论56条（含1部专著及技术报告）。数量不是质量排名；严格按实际阅读层次限制结论。 |
| 证据分级 | F=取得全文并核对重点方法/实验/局限，不代表逐字读完整篇；P=部分正文、扫描页或索引；A=仅官方摘要/公开信息。逐篇原始等级、页节、版本见数据库。 |
| 事实、推断、假设 | 论文表中“结果”仅记作者已核实结果；“项目价值/推荐”是本报告分析；表16为尚待验证假设。摘要未给指标时写未报告/未核实。 |
| 2026发表状态 | 逐条区分正式/在线发表、作者稿、预印本、待刊线索；arXiv DOI不证明同行评审。年份依据论文版本/正式题录，不从本地文件名推定。 |
| 统计与比较 | P1—P5仅统计直接研究；采用严格证据口径，P3候选不计入已确认P3。跨论文不同机器人、载荷、轨迹、测量链、指标不可直接按RMSE排名。 |
| 旧资料保护 | 原有01_调研内容包含54条记录、53份PDF，检查完整性并复用；没有覆盖旧文献、代码、数据、结果；没有启动计算/生成、提交或推送Git。 |
| 交付导航 | [文献数据库](LITERATURE_DATABASE.csv)；[检索与筛选日志](LITERATURE_SEARCH_LOG.md)；[重点阅读卡](KEY_PAPERS.md)。本报告D/X编号是新库ID，旧库ID在CSV单列。 |

| 首先确认的研究判断 | 证据与限制 |
| --- | --- |
| V8/V9与新R不可混称 | V8训练NPZ的unknown标签已是条件均值，V9已预测该均值并提供局部区间；CSV单次draw不同。新R是零均值、同场空间相关的6D场，不能把研究动机写成“旧模型都强行拟合随机实现”。 |
| 多源物理模型已有实质前人 | D24/D25是最接近的模型级P3；D25还明确指出柔顺与关节误差归因不唯一。本次严格纳入集未确认完整P5，不能据此宣称全球首次。 |
| R值得转向联合概率目标，但要保留条件均值 | 当前同场支持可预测R的一部分；新独立重复在现有零均值机制下不能恢复实现。概率分布应条件于实际信息集，不能把两种任务混为一谈。 |
| 先解决辨识与证据，再增加网络复杂度 | 物理闭合与Shapley分摊不证明唯一辨识；当前静力激励有局部秩缺陷，3重复不能自由估计6D协方差。先研究可辨组合、随机场参照及按独立单位校准。 |

## 表1：现有项目任务定义

源码行号相对上述Git根；简写文件路径按各表注释展开。以下保留历史版本与当前数据规范的边界。

### 表1a：核心版本边界

| 事项 | 实际核查结论 | 源码证据 |
|---|---|---|
| 历史来源体系 | V8/V9 仿真输出为 installation_translation、effective_joint_bias、payload、unknown 四来源，不是当前 G/E/R 三来源 | `V8/training/public_api.py:270`；`V9/sim/public.py:90` |
| unknown 训练标签 | V8 的 NPZ `source_position_mm[...,3,:]` 存工况均值 μ；训练 `bridge.episode` 从该数组取标签，不取每次随机 draw。V9 文档和 API 明确以条件均值为目标 | `V8/generation/native/world_arrays.py:15`；`V8/training/bridge.py:127`、`:268`；`V8/training/fit.py:65`；`V9/README.md:7`；`V9/sim/public.py:76` |
| CSV 与训练标签区别 | 历史 CSV `position_error_unknown_*` 存 μ+Lz 的单次值；同一 CSV 另存 `unknown_mean_*`。不能由 CSV 字段名推断神经网络训练目标 | `V8/generation/native/generate_world.py:253`、`:267`、`:268` |
| 旧 unknown 与新 R 不等价 | 旧 unknown 有依赖 TCP 位置/姿态/负载的非零平滑均值；协方差也依赖这些输入。给定场参数，逐记录标准正态 draw 独立；没有“同 repeat_id 跨构型共享随机场实现”的机制。当前 R 的具体机制须另查 v5.3.2 | `V8/generation/native/generate_world.py:36`—`:57`、`:252`—`:254` |
| V9 不确定性的目标 | 条件均值 f(x) 的预测误差尺度，分为场条件方差和机械歧义方差；nugget 同时吸收线性化、缺失负载和重复噪声，不能解释为已识别纯 aleatoric 方差 | `V9/sim/field.py:80`—`:107`；`V9/sim/public.py:75`—`:86` |
| 新路线研究措辞 | “R 从单次确定性预测转概率建模”是对当前 R 的候选研究方向；不能写成 V8/V9 都在强行拟合单次随机值。V8 已监督均值，V9 已有均值预测的校准区间；尚需研究新 R 的联合随机场分布 | 上述代码证据 |

### 表1b：现有任务定义总表

| 项目 | V8 实现 | V9 实现/差异 | 证据 |
|---|---|---|---|
| 研究对象 | 六轴串联工业机械臂；43 型号，37 训练候选、6 整型号留出；4,300 固定安装 | 仿真沿用 V8 分区、冻结权重；新增核先验和混合比例；真机单独总位置入口 | `V8/training/data.py:14`—`:16`、`:39`—`:44`；`V9/predict.py:12`—`:43` |
| 场景输入 | 名义机器人几何、臂展、额定负载、世界参考系名义基座位姿；可选安装平移3、有效关节零偏6、关节柔顺系数6，共15维值与逐元素 mask | 共用 V8 `adapt`；同样15参数补全 | `V8/training/public_api.py:25`—`:87`；`V9/sim/public.py:67` |
| 每条支持/查询必需 | 六轴命令角 `command_joint_deg[6]`（deg）、理论 TCP `target_pose.position_mm[3]`、`orientation_wxyz[4]`（单位四元数） | 不改变公开 schema | `V8/training/public_api.py:39`—`:79`；`V9/predict.py:1` |
| 支持额外观测 | 必需总位置误差3，或 measured_position−target_position；可选实际四元数4或完整三维总姿态旋转向量（deg）及 mask；不允许四元数或旋转向量部分可见 | 同左 | `V8/training/public_api.py:123`—`:156` |
| 查询禁止信息 | 查询禁止 total_position_error、actual_orientation、total_orientation_rotvec、measured_position、contributions；不读取查询实测真值 | 共用 V8 验证 | `V8/training/public_api.py:46`—`:59` |
| 总输出 | `total[Nq,6]`，世界系 XYZ mm + 旋转向量 XYZ deg | 仿真同左；真机 `real-total` 仅总位置 `[Nq,3]` | `V8/training/public_api.py:268`—`:279`；`V9/real/universal.py:132`—`:143` |
| 分量输出 | `parts[Nq,4,6]`：安装平移、有效零偏、负载、unknown；安装/unknown 姿态为0 | 仿真同左；真机入口无分来源真值输出/验证 | `V8/training/model.py:200`—`:207`；`V8/training/mechanics.py:84`—`:87`；`V9/sim/public.py:88`—`:94` |
| 输出补全 | 场景15参数；每查询 mass_kg1、com_flange_mm3；返回 completed_value、observed_mask、observed/imputed 状态；已知值原样保留 | 同样保留既知值；不是补全可信区间 | `V8/training/public_api.py:194`—`:254`；`V9/sim/public.py:36`—`:64` |
| 总位置定义 | 逐次观测 `observed_position_mm-target_position_mm`；另有四源条件均值之和，评估同时区分这两种 target | V9 亦分别计分条件均值与逐次观测 | `V8/training/bridge.py:126`；`V8/training/evaluate.py:69`—`:82`；`V9/sim/evaluate.py:75` |
| 总姿态定义 | 世界系左乘相对旋转 `Log(R_actual R_nominal^T)` 的旋转向量，转 deg；不是 Euler 角直接相减 | 同左；附仅位置条件下有效零偏姿态近似区间 | `V8/training/geometry.py:19`—`:36`；`V8/generation/native/generate_world.py:249`；`V9/sim/attitude.py:80`—`:99` |
| 分量标签 | 开/关安装平移、有效零偏、负载的8种反事实状态；位置和相对旋转向量分别做 Shapley；unknown 均值相加，unknown 姿态0 | 继承标签，没有新增实测 G/E/R 标签 | `V8/generation/native/generate_world.py:59`—`:65`、`:239`—`:251`；`world_arrays.py:15` |
| 机械组合 | 部署 finite-rotation `exact` 对关节零偏和负载做二因素 Shapley（平移单独可加）；得到3机械分量，再加 unknown，总量由四分量严格求和 | 仿真 joint 分支重估机械与场，再按 profile 混合；混合后仍 sum(parts) | `V8/training/mechanics.py:28`—`:87`；`V9/sim/field.py:120`—`:147` |
| 安装角规约 | 安装来源只有世界平移；沿实际 J1 轴的安装转角合入第1轴有效零偏；其余倾斜排除。公开 API 拒绝可见独立 installation_rotation | 沿用；不能宣称已识别独立安装转角与J1零偏 | `V8/generation/native/generate_world.py:192`—`:195`、`:221`；`V8/training/public_api.py:30`—`:33` |
| 负载物理 | mass/rated_payload、法兰系质心；g=[0,0,−9.81]；关节力矩由杠杆×重力求得，与柔顺系数结合；历史生成固定质心[0,0,50]mm，连杆自重和工具基线假定已补偿 | 物理同左，真实预测核另用可见质量/组别 | `V8/training/mechanics.py:11`—`:25`、`:58`—`:67`；`generate_world.py:223`—`:226` |
| 重复到位 | 每姿态随机选1/2/3次，5质量工况共享该次数；`row_pose,row_mass,row_repeat`；均值标签不随repeat变化，观测 μ+Lz 随repeat变化 | 沿用；不是当前更多重复/同场协议 | `world_arrays.py:5`—`:22`；`generate_world.py:187`、`:218`、`:252`—`:254` |
| 支持预算 | 8,16,32,64,128,256条；真实4档8,16,32,64；预算是条数，不是固定不同姿态数或重复次数 | 同左 | `V8/training/bridge.py:10`；`V8/real/tasks.py:11` |
| 支持/查询隔离 | q六轴∞范数≤0.5°构成连通姿态组，随机二分，双向两折；同姿态的负载及重复不跨支持/查询；每折优先遍历姿态及随机质量选择单个repeat，截预算 | 沿用；每查询在每预算计一次，但跨预算重复计分不等于新增独立样本 | `V8/training/bridge.py:153`—`:185`；`V8/training/evaluate.py:83`—`:85`；`V9/README.md:19` |
| 分布变化 | 37已见型号新安装/6整型号留出；谱函数替代 unknown 规律；目录外 M-800；局部支持/内部连接力臂偏差压力试验 | 延用并比较区间覆盖退化 | `V8/RESULTS.md` 专项验证；`V9/README.md:41`—`:45` |
| 真机证据 | 同工位支持适配、冻结离线回放；UR5、KR210两型号、KR240、KR300两工作区；没有独立重采及实测分来源标签 | 四成员支持交叉拟合组合；输出 XYZ 和权重诊断；总位置改进不能证明分量正确 | `V8/real/tasks.py:13`—`:17`、`:32`—`:54`；`V9/real/README.md` |

### 表1c：输入字段完整核对（公开入口与实际使用）

| 层级 | 字段与宽度 | 物理含义/使用方式 | mask/约束 | 代码 |
|---|---|---|---|---|
| 全局 | `scene.coordinate_system.output_frame` | 世界固定坐标输出，允许world/scene/world_frame别名 | 必需且验证 | `public_api.py:27`—`:29` |
| 名义基座 | `nominal_base_position_mm[3]`,`nominal_base_orientation_wxyz[4]` | 机器人名义链映射到世界参考系 | 公开几何链必需；主仿真基座位置0、姿态单位 | `geometry.py:43`—`:46`；`bridge.py:80`—`:88` |
| 名义尺寸 | `robot_nominal.reach_reference_mm[1]`,`rated_payload_kg[1]` | 尺度归一化、先验、自适应核和质量归一化 | 无缺失通道 | `bridge.py:45`—`:46`；`model.py:116` |
| 名义链方案1 | `joint_axes_at_zero[6,3]`,`joint_origins_at_zero_mm[6,3]` | POE空间轴/原点；各轴计算名义link frame | 向量归一化 | `geometry.py:48`—`:70` |
| 名义链方案2 | 6个 `joint_frames`，各含 parent_to_joint_matrix_m[4,4],child_to_joint_matrix_m[4,4],axis_in_joint_frame[3] | 相邻刚体与关节坐标变换，沿链传播 | geometry_available不能false，必须6轴 | `geometry.py:71`—`:91`；`bridge.py:47`—`:49` |
| 指令 | `command_joint_deg[6]`,`target_pose.position_mm[3]`,`orientation_wxyz[4]` | 构型、TCP位置和姿态 | 全部必需，四元数范数检查；不能以缺失mask跳过 | `public_api.py:39`—`:76` |
| 法兰 | `nominal_flange_pose.position_mm[3]`,`orientation_wxyz[4]` | 质心投影与力矩 | 未提供时退回target_pose；不是学习补全 | `public_api.py:60`—`:79` |
| 可选机械参数 | `installation_translation_mm[3]`,`joint_offset_deg[6]`,`joint_compliance_rad_per_nm[6]` | 安装平移、有效关节偏置、关节力矩柔顺 | value+observed_mask，可逐元素；隐藏值置0后mask显式保留 | `public_api.py:80`—`:87`；`bridge.py:213`—`:220` |
| 可选负载 | 每行或load_groups映射中 `mass_kg[1]`,`com_flange_mm[3]` | 质量kg/法兰质心mm；行级优先于组级 | value+mask；质量标量、质心逐元素 | `public_api.py:88`—`:120` |
| 负载身份 | `load_group`,`load_group_observed` | 仅可交换组别，用相等关系共享质量/核项 | 未见或unknown_all→−1；已声明可见组需存在定义 | `public_api.py:95`—`:107`；`model.py:77`—`:102` |
| 支持位置 | `total_position_error_mm[3]` 或 `measured_position_mm[3]` | 作为 y_s 进入机械推断及残差核 | 必需，后一种减target；不是两组独立输入 | `public_api.py:125`—`:133` |
| 支持姿态 | `actual_orientation_wxyz[4]` 或 `total_orientation_rotvec_deg[3]` | 姿态观测增强机械可辨识 | 完整可见或完全隐藏；两者同时给定需一致 | `public_api.py:134`—`:156` |
| 测量精度 | `measurement_precision_mm[1]` | 输入σ平方加入support_extra_variance_mm2 | mask，非负；是位置每轴同一额外方差，不含姿态精度 | `public_api.py:169`—`:176` |
| 可选采集元数据 | `measurement_method`,`data_quality`,`batch_token` | 仅同工况重复之间估计可靠方差差异，名义ID不当数值排序 | dict value+mask；无重复对照或无稳定证据时不激活 | `acquisition_evidence.py:181`—`:254` |
| 可选关节反馈 | `joint_feedback_deg[6]`,`repeat_index[1]` | 相同命令/负载/采集分层、独立repeat内位置离散与关节反馈关联；影响支持权重 | 每轴mask；至少3独立到位/工况且≥5有信息工况；重复ID复制剔除 | `feedback_evidence.py:80`—`:105`、`:172`—`:236` |
| 支持方差融合 | 来源为采集分层或关节反馈证据 | 同一残差的两估计没有独立性证明时取max，避免相加重复计数 | 与显式测量精度组合 | `support_dispersion.py:8`—`:21` |
| 中间几何张量 | axes/origins/link_frames、xyz=(p−base)/reach、flange rotation | 名义机械灵敏度与核距离 | 由必需名义输入派生，不是额外真值 | `bridge.py:52`—`:64` |
| 神经控制器实际特征 | 14维：log(reach/1000),log(rating),log1p(support位置RMS),log1p(位置绝对值均值)3,归一化支持XYZ标准差3,log(n_s)/5,四种可见性比例 | 小MLP14→28→20→10控制核尺度、振幅、噪声及参数先验宽度 | 非端到端大网络把全部原始变量直接拼接 | `model.py:14`—`:20`、`:127`—`:166` |
| 质量网络实际特征 | 5维：同组去中心位置残差均值3、残差范数均值1、log1p(计数)/4 | MLP5→12→1输出缺失质量比例修正 | 已知质量与同组已知质量优先 | `model.py:21`—`:23`、`:71`—`:104` |

本表中 `public_api.py/model.py/bridge.py/geometry.py/acquisition_evidence.py/feedback_evidence.py/support_dispersion.py` 均位于 `V8/training/`。

### 表1d：六种可见性、学习与评价

| 条目 | 精确定义 | 证据 |
|---|---|---|
| full | 15机械参数、负载质量与质心、支持姿态均可见，组别可见 | `V8/training/bridge.py:230`—`:255` |
| mixed | 机械逐元素/质量/质心/支持姿态各自 Bernoulli(0.5)可见；组别可见 | 同上 |
| scene_hidden | 15机械参数全隐藏，负载与支持姿态可见，组别可见 | 同上 |
| position_only | 15机械参数、负载质量/质心、支持姿态、负载组别均隐藏；命令六轴及理论完整位姿、名义几何仍必需 | 同上 |
| orientation_hidden | 仅支持姿态全隐藏，其余可见 | 同上 |
| load_hidden | 质量与质心全隐藏，机械/支持姿态可见；负载组别仍可见 | 同上 |
| V8训练目标 | pseudoHuber(total−sum真实分量)+0.7 pseudoHuber(parts−真实分量)，姿态用reach·π/180转换为等效mm；训练时refine=False、exact_mechanics=False | `V8/training/fit.py:65`—`:72` |
| 总量一致性 | 总量由分量求和，非单独总量头软惩罚；评价最大闭合误差≤1e−7 | `V8/training/model.py:205`—`:207`；`evaluate.py:65`—`:87` |
| 有界分配更新 | bounded refinement可改机械参数与分量分配，保持总位置及所有姿态不变；unknown位置接收剩余量 | `V8/training/model.py:259`—`:268`；`evaluate.py:45`—`:53` |
| 直接几何分支 | 机械mask和姿态mask都全隐藏，≥16不同支持姿态且名义几何/留姿态增益通过时启用；只将新总位置修正归入unknown | `V8/geometry_addback/candidate.py:8`—`:41` |
| 常规指标 | 来源逐轴MAE/RMS；来源3D RMS；单轴容差位置0.158004mm、姿态0.0035938768489664867°；4源位置12轴汇总；总量均值范数及RMS；观测总量和条件均值总量分开 | `V8/training/evaluate.py:58`—`:82`、`:143`—`:173` |
| 分组指标 | 按budget、visibility、budget×visibility、model报告；same queries跨budget重复计分 | `V8/training/evaluate.py:175`—`:195` |
| V9校准 | 每安装/预算均匀抽1代表query，max_xyz(abs(error)/scale)，rank ceil((n+1)·0.9)；依profile与budget校准XYZ联合区间 | `V9/sim/evaluate.py:128`、`:228`—`:238`、`:283` |
| V9额外输出 | unknown_position_uncertainty：target/scope/status/profile/count/level/校准安装数/bounds[Nq,3,2]/scale[Nq,3]/场variance[Nq]/机械歧义variance[Nq,3]；非6×6完整协方差或跨查询协方差输出 | `V9/sim/public.py:75`—`:86`；`field.py:103`—`:116` |
| V9姿态区间 | 仅position_only、匹配预算/点预测variant/先验哈希时输出；有效零偏世界旋转向量3轴联合覆盖，线性化参数后验传播；不是总姿态R噪声模型 | `V9/sim/attitude.py:49`—`:99` |
| V9仿真点中心 | full/position_only采用50% joint；orientation_hidden 25%；mixed/load_hidden/scene_hidden保留V8中心；所有profile计算尺度 | `V9/sim/calibration.json:2`—`:10`；`V9/sim/field.py:120`—`:147` |
| 真机指标及范围 | 同工位8/16/32/64支持、5冻结种子；6工作区、5型号；XYZ MAE，KR300姿态等权；240回放条件317,540计分；无独立重采，无分量真值 | `V8/real/tasks.py:11`—`:17`；`V9/real/README.md` |

### 表1e：对后续报告的精度限制

| 可能误写 | 核查后的准确表达 |
|---|---|
| V8/V9都预测单次随机误差 | 正式训练的unknown是均值；CSV单次标签与训练NPZ均值需要明确区分 |
| unknown就是R | 旧unknown为非零、负载相关平滑场均值+独立到位高斯波动；新R是重新定义的数据生成机制，不能直接替换术语 |
| 已有6D随机输出 | 旧unknown姿态恒0；V9只给unknown XYZ均值区间及特定条件的零偏姿态区间 |
| V9已分开aleatoric与epistemic | 场条件方差和机械歧义只是近似模型推断分项，nugget混合多种残差；不等于纯噪声与纯认知的经过验证分离 |
| 真实数据验证分解正确 | 真实只有总位置，改善不说明误差来源正确；分量验证是仿真标签与反事实干预 |
| 无目标域信息跨结构零样本预测 | 共享冻结权重，但每目标工位提供支持位置，现场重拟合后验/几何/混合权重；属于支持条件化泛化 |
| 新输入缺失包括任意指令和名义几何 | 历史六档mask仅机械状态/负载/支持姿态；命令关节角、理论完整位姿与名义链仍必须存在 |
| 标准共形保证覆盖所有OOD | V9有协议范围限制；主测试总体覆盖约91%，position_only不足，谱场与M-800覆盖明显下降，经验校准不自动保证机制偏移 |
| R独立的证据来自旧模型 | 旧模型逐次draw独立仅是历史生成机制；当前R的空间核、repeat对齐、G/E相关性须以当前生成代码为准 |

### 表1f：可直接引用的现有结果（来自项目已有报告，未重新运行）

| 结果 | 公开记录值 | 边界 |
|---|---|---|
| V9 unknown位置3D RMS | 已见新安装1.4584→1.3506mm；整型号留出1.4439→1.3067mm | `V9/README.md:27`；条件均值误差，不是单次R残差 |
| V9总位置3D RMS | 1.24611→1.24238mm；1.16976→1.16607mm | `V9/README.md:32`；逐次总量 |
| V9 unknown名义90% XYZ联合覆盖 | 主测试91.05%/91.28%；position_only87.25%/87.62% | `V9/README.md:37`；协议内代表query校准，不是任意条件覆盖 |
| 改unknown规律/目录外机型 | 谱函数position_only覆盖82.31%；M-800覆盖77.61% | `V9/README.md:45` |
| V9真机64支持三轴MAE | UR5 0.18684，KR210-R2700 0.05713，KR210-R3100 0.13369，KR240 0.13476，KR300 W1 0.04417/W2 0.03269mm | `V9/README.md:51`—`:58`；各实验条件不同，不可当模型总排名 |
| 真机改进与退化并存 | 48组合42改善；8支持KR240和16支持KR210-R2700为主条件退化；均为离线既有记录 | `V9/README.md:60` |

### 表1g：当前GER—数据机制与任务定义

| 项目 | 实际实现与边界 | 文件证据（行号） |
|---|---|---|
| 生效版本 | `configs/generation_parameter_protocol.json` 与 `docs/geu_v5_3_2/generation_parameter_protocol.json` 字节哈希一致：`2bd29d7819d5980347333048cbaaa47141ead2d21bd867a5ef61c0443533b787`。正式授权仍为 false。 | config:2–10；本次 Get-FileHash |
| 资产分布 | 65 FK 代表、57 结构簇；53 ID / 12 OOD；结构簇 ID/OOD 不重叠。200 安装/代表；Train 7420、Selection 1060、Calibration 1060、Test-ID 1060、Test-OOD 2400。均为计划，正式全量尚未启动。 | configs/split_manifest_v531.json:7–103；production_generator.py:67–86 |
| 几何输入机制 | USD 冻结链的局部前/后连接变换、6 轴、法兰、关节限位、质量和质心用于 FK/静力计算。当前生产 MODES 全为 finite；随机场通用库另支持 periodic/multi_turn。 | docs/geu_v5/geu_v5/installation.py:15–38；production_generator.py:119–155 |
| G 物理参数 | 30维有效参数：每轴2个垂直轴向的平移+2个轴倾角，6轴共24，加末端6；单位15个长度与15个角度。基座/编码零偏等原始冗余已折入有效几何表示，并非逐一独立可辨参数。标准正态截断 ±2.5 后缩放为单位方差；安装固定。长度标准差1000 α L_local mm，角度β rad；α=0.00061875，β=0.000225。 | docs/geu_v5_2_1/geometry.py:13–18,62–86；docs/geu_v5/geu_v5/installation.py:41–49；configs/generation_parameter_protocol.json:12–20；docs/geu_v5_1/identifiability_analysis.md |
| E 物理参数 | 关节准静态平衡 Kδ=τ(q+δ)；K 正对角，单位 N·m/rad。K_j=T_bound,j/dref × exp(a_i+h_ij)，dref=0.002065 rad；安装公共 a_i 均匀[-ln1.25,ln1.25]，关节 h_ij 均匀[-ln1.12,ln1.12]；同一安装固定。含机械臂自重与六负载，求名义/扰动几何两种弹性态。 | docs/geu_v5_3_1/parameterized_cases.py:119–155；docs/geu_v5/geu_v5/installation.py:56–66 |
| 六负载 | 质量为额定参考值×[0,0.1,0.25,0.5,0.25,0.25]；法兰质心m为前四[0,0,0.05]，第五[0.025,0,0.05]，第六[0,0.025,0.07]；重力[0,0,-9.81]m/s²。这些是冻结合成工况，非全部资产真实作业资质证明。 | docs/geu_v5/geu_v5/installation.py:15–25；docs/geu_v5_2_1/payload_supplement.md |
| 四态来源标签 | T00名义刚性、T10扰动几何刚性、T01名义几何弹性、T11扰动几何弹性+工具。v_ab=Log_chart(T_ab T00^-1)；G=[(v10-v00)+(v11-v01)]/2；E=[(v01-v00)+(v11-v10)]/2。是两因素对称分摊，平分非线性交互；不是刚性差和弹性差任意直接相加。G/E标签可共同依赖几何和刚度，即使底层随机参数独立也不能假设标签独立。 | docs/geu_v5_3_1/parameterized_cases.py:148–156；docs/geu_v5/geu_v5/physics.py:166–174 |
| 总六维误差 | ξ_total=G+E+R，在同一空间左图坐标中严格成立。Tobs=Exp_chart(ξ_total)T00；recover=Log_chart(Tobs T00^-1)。ξ=[ρ_mm,φ_rad]，ρ不是TCP位置差Δp。原点/杠杆臂与左Jacobian都会使ρ和Δp不同。主对数图要求旋转范数<π。 | docs/geu_v5_2/observations.py:25–48；docs/geu_v5/geu_v5/physics.py:34–59 |
| 实际TCP位置能量 | p00,p10,p01,p11四态原点；dg=0.5[(p10-p00)+(p11-p01)]；de=0.5[(p01-p00)+(p11-p10)]；dr=pobs-p11；dg+de+dr=pobs-p00。来源比例使用均方笛卡尔能量，监督仍用六维左图标签。来源各自均方能量之和不是总误差均方能量（存在交叉项）。 | docs/geu_v5_3_2/production_generator.py:179–188；production_data_contract.md:20 |
| R 生成 | 每个安装/重复在完整400构型网格采一张六维场：R_ik=L_K Z_ik L_Σ^T，Z iid标准正态；不同安装/重复随机流独立；不逐场去均值、不归一化、不正交投影、不加入白噪声 nugget。 | docs/geu_v5_2/random_field.py:80–116；random_field_model.md:3 |
| R 空间核 | 有限轴q按工作窗归一；ARD长度[0.30,0.36,0.42,0.48,0.54,0.60]；Matérn3/2：k=(1+√3d)exp(-√3d)。通用周期轴以圆嵌入处理；当前生产全finite。R条件于机器人固定几何和型号参数时零均值高斯；单场空间均值并非严格零。 | docs/geu_v5_2/random_field.py:34–77；configs/generation_parameter_protocol.json:28–34,564–577 |
| R 输出协方差 | 当前运行spec实际构建 diag(σp(model)^2×3,σφ^2×3)，σφ=0.0001rad；σp按65型号固定表读取，没有安装层随机超参数；通用Field类支持非对角6×6协方差，但当前数据不含这种交叉项。Σ位置单位mm²、姿态rad²。转到实际TCP或未知参数的后验后仍可能产生位置姿态或来源相关。 | production_generator.py:105–112；configs/generation_parameter_protocol.json:21–24,38–562；random_field.py:17–31 |
| R 跨负载 | 相同构型i与重复k的R严格共享给六负载；R库[400,3,6]，不是[400,6,3,6]独立采样；同(q,k)跨负载的R副本不增加独立场数。没有R载荷、方向、温度机制。 | observations.py:34,48；production_data_contract.md:9–14 |
| 数据规模/组织 | 每安装400构型×6负载×3重复=7200观测。构型配额200全局、100局部、25边界、25高力矩、50逆解。nominal[400,6,4,4]，pose[400,6,3,4,4]；G/E[400,6,6]；R[400,3,6]；total[400,6,3,6]。 | production_data_contract.md:5–14 |
| 支持预算 | 8,12,16,24,32,48,64,96,128,192,256,384,512（13档）。固定512顺序取嵌套前缀；查询集不随预算改变；2折×R1/R2/R3。R1用场0；R2用场0,1；R3用0,1,2；在固定原始观测成本下重复增多会减少覆盖工况。 | docs/geu_v5/geu_v5/tasks.py:10；same_field.py:35–53 |
| 折隔离 | 先按等价q、窗口归一无穷范数≤0.02近邻和登记IK配对形成连通分量，再分两折。支持/查询不能跨折共享这些构型；局部/逆解专项独立评分册。 | docs/geu_v5/geu_v5/tasks.py:113–176；same_field_support_query_protocol.md:5–9 |
| 同场任务A | 支持与查询访问同安装中同一张R表；只暴露任务内episode_sweep=0,1,2对应关系，禁止种子、全局安装ID和GP系数。每个查询场均在支持出现。意味着R在查询的后验均值通常非零且可以预测一部分；不能把本实验解释为预测独立新重复。真实现场是否有对应关系待验证。 | same_field.py:24–30,47–67；same_field_support_query_protocol.md:7；docs/geu_v5_2/identifiability_analysis.md:15 |
| 当前最小生产模型适配器 | `model_input()`实际仅返回q_cmd_rad、nominal_pose_m、episode_sweep；support额外obs_pose_m。虽然observations文件有payload_kg/com，此函数未返回；不能将存储字段都说成实际模型输入。 | production_generator.py:229–241 |
| 更丰富通用白名单 | `Installation.render`经public_payload提供q、nominal xyz/quaternion、sweep、support obs_xyz，加整类别可见字段及visibility：nominal_geometry必需；load(mass,CoM,inertia)；geometry_effective；elastic；mass_properties；support_feedback；support_orientation；repeat_field(kernel,length,cov)。v5.2取消旧robot_noise/sensor_noise类别。需要区别通用协议与最小生产adapter，并且都不是已经训练的V8/V9接口。 | docs/geu_v5_2/observations.py:8–22；docs/geu_v5/geu_v5/tasks.py:12–21,178–199；same_field.py:55–69 |
| 审计/标签隔离 | 查询实测姿态、G/E/R/total、实际扰动、种子、全局ID、结构私有标签、分片摘要供离线评分和审计，不输入网络。R六负载副本只计一个(q,k)；G/E按(q,l)，total按观测。安装聚类、场嵌套、q核相关；多预算曝光不新增独立样本。 | production_data_contract.md:10–14；same_field_support_query_protocol.md:9 |

### 表1h：当前GER—数学与可辨识性边界

| 问题 | 当前机制支持的结论 | 不能外推的结论/待验证点 |
|---|---|---|
| R的零均值 | E[R(q)∣机器人/核参数]=0；单场平均非零；新独立场在不给同场支持时均值0。 | E[R_query∣同场support]一般≠0；若support观测含未知GE，不能直接将观测残差当真实R。真实现场零均值尚未证实。 |
| 同场联合预测 | Cov(R(q),R(q′)∣型号)=k(q,q′)Σ；不同重复协方差0。Gaussian条件预测可以同时给均值和条件协方差。 | 不同结构使用不同有限工作窗，坐标相同不代表相同物理响应；固定长相关核是合成假设，未实测拟合。 |
| G/E/R统计依赖 | 给定全部安装参数与q/load，G/E为确定量、R独立随机场。G和E标签共享几何—柔顺交互，未条件化参数时应保留Cov(G,E)。按型号混合时R幅值与GE能量映射相关（统计依赖不等于非零交叉协方差）。 | 在支持观测后条件化会耦合潜在GE与R，不能沿用先验独立来丢弃后验交叉协方差；全域混合分布不必高斯。 |
| 负载差分 | 相同q/k下左图y(La)-y(Lb)精确消R。 | 消R后是G/E的负载相关响应；因Shapley交互G可依赖负载，不能说必然只剩E。若真实R不共享负载则不再精确消去。 |
| 重复平均 | K次独立对齐场均值协方差C/K，典型随机幅度缩小；理论投影期望能量比tr(PC)/tr(C)不变（P为固定投影，C为场协方差）；不指每次实现或GER总能量比例。 | 仅3重复不能非参数估计一般6D协方差：中心化样本协方差秩≤2，更不能可靠拟合多峰或尾部。需要跨安装/构型共享结构或更多重复；构型相关不等于独立样本。 |
| 几何/弹性结构秩 | 既有数值诊断：128q、6负载、6D观测，UR5e/M710/R2000刚性G秩30；竖直联合GE秩35/36、负载差分E秩5/6；倾斜25°/-17°诊断恢复36/6。第一轴平行重力时零力矩使该刚度不可见。 | 这是局部数值响应秩而非全局结构辨识证明；增加同类样本不能消结构零方向；仅位置且8支持联合GE秩24；512位置支持恢复所测35仍有混淆。 |
| R与系统性空间重叠 | 当前R不投影去除GE子空间。三个型号GE期望投影为8.78%,9.97%,9.94%；单场平滑趋势可能伪装为GE。 | 强制正交可人为制造可辨识性、改变既定数据机制；本任务不应修改。总量拟合好不证明分量正确。 |
| 测量噪声 | v5.2去除独立robot_noise/sensor_noise模型输入类别；当前观测仅由GE+R组合，未发现另加传感器噪声项。 | 不能宣称实测R已从测量仪噪声分离；需要重复测量链或仪器协方差证据。 |
| 位置姿态 | 当前chart内Σ_R对角；各轴方差固定于型号，q只改变空间相关而非单点方差。 | 转换为TCP位置时姿态扰动经杠杆臂造成q依赖方差与相关；因此异方差合理性需先说明预测坐标。 |

原始证据：`docs/geu_v5_1/identifiability_analysis.md`、`docs/geu_v5_2/identifiability_analysis.md:3–15`、`docs/geu_v5_2_1/parameter_unit_audit.md:7–14`。

### 表1i：当前GER—质量控制与历史文档差异

| 检查 | 已有实现/报告 | 审计解释 |
|---|---|---|
| 物理门禁 | 四态关节合法、静力归一残差≤1e-10、切线最小特征值>0、最大关节偏转<0.01rad、图坐标闭合<1e-8；具备LOAD_SCREEN的型号额外筛工况。 | `parameterized_cases.py:157–185`；是虚拟数据数值门禁，不等于所有工况实机安全或所有参数真实。 |
| 标签/位姿回算 | `recover`与total差<1e-8；TCP四态三来源闭合；shape与有限值；分片SHA和输入指纹。 | `production_generator.py:176–188,211–225`。 |
| R数值机制 | 正半定核分解，无nugget，退化时仅截非正舍入值；等价q canonical去重；400×400空间因子复用三场与6输出。精确主项O(n³)时间O(n²)空间。 | `random_field.py:80–116`、`field_sampling.py:16–44`。 |
| 最新独立验收 | 65/65型，608独立安装，4,377,600诊断观测，失败0；G/E/R型号等权22.17/58.68/19.15%；UR5最大R=26%，95%安装重采样区间24.46–27.62%。 | `production_preflight_report.md:13–17`；点估计低于27.5%但区间上界仍跨阈值；审批pending。 |
| 真实量级锚定 | UR5真实727指令，20新虚拟安装；真实RMS2.469mm，虚拟2.122mm；真实P95为3.885mm、虚拟3.568mm。原数据工具/负载记录不确认。 | `production_preflight_report.md:21–28`；只提供总位置量级锚定，不验证GE独立真值、R空间核/协方差及跨结构真实泛化。 |
| 文档滞后 | `final_parameter_distribution.md:3–5`为pc=.24、23.597/57.392/19.0105%；`r_size_scaling_design.md:3–7`又为A0=2.51881,pc=.25。 | 均不可当当前最终事实；以实际config型号表与最新preflight为准。当前A0=2.471957846、design cap=.225。JSON calibration.actual_stats也保留历史结果，production_preflight_R_adjustment记录后续调整。 |
| 映射兼容字段 | config `R.covariance_rule`仍写size_scale，但实际spec直接读65型号表，r_gamma=0，无运行时再次按尺寸缩放。 | `production_generator.py:105–112`优先于遗留说明字段。 |
| 目录副本核验 | configs协议与docs协议哈希相同；configs清单与docs/geu_v5_3_1清单哈希同为`34d27db6336a5aaa612f6f8b46da77450816279c8a7e13ea1509b5d2e6cf08ff`。 | 本次只读核验。 |


## 表2：直接相关文献总表

P3表示物理模型级联合辨识/总量组合，并不默认独立来源真值已验证；P2中的P3候选需补足正文证据。

| 序号 | 论文完整标题 | 作者 | 年份/状态 | 发表来源 | DOI/正式链接 | 研究对象 | 主要任务分类 | 核心方法 | 主要实验结果/阅读证据 | 局限性 | 与本项目的关系 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D01 | Quantification of uncertainty in robot pose errors and calibration of reliable compensation values | Teng Zhang; Fangyu Peng; Rong Yan; Xiaowei Tang; Runpeng Deng; Jiangmiao Yuan | 2024；正式发表；截至2026-12-02核验 | Robotics and Computer-Integrated Manufacturing 89:102765 | [10.1016/j.rcim.2024.102765](https://www.sciencedirect.com/science/article/pii/S0736584524000516) | Stäubli TX2-90L；5个轨迹/恒载/铣削任务 | P4；P1； | LSTM点预测+上下界网络，覆盖-区间宽度损失、ensemble与ANFIS补偿值校准 | LINE完整流程（含ANFIS校准）位置/Euler姿态RMSE 0.012 mm/0.006°，PICP 0.997/0.999（表2—3）；纯ensemble校准前为0.023 mm/0.015°（表4）；F 全文关键章节/定向核验；PDF p4 §3.1.1；p12表2—3；p13表4；p10表1划分；p18—19 Appendix B | 区间高覆盖不等于多维联合校准；没有G/E/R真值；运动序列信息多于静态到位接口 | 点区间联合预测与补偿评价的直接基线；不能作为真实误差源分解证据 |
| D02 | A Comprehensive On-Load Calibration Method for Industrial Robots Based on a Unified Kinetostatic Error Model and Gaussian Process Regression | Yaohua Zhou; Chin-Yin Chen; Ye Tang; Hongyu Wan; Jingbo Luo; Guilin Yang; Chi Zhang | 2024；正式发表；截至2026-12-02核验 | IEEE Transactions on Instrumentation and Measurement 73:1003611 | [10.1109/TIM.2024.3374291](https://ieeexplore.ieee.org/document/10462209/) | ABB IRB4400，不同负载 | P2；P3（候选）；主P2；辅P3候选（非确证）。摘要/部分正文支持物理多类模型与合成补偿，不足以确认独立分量预测、组合关系和来源正确性验证均已完成。 | LPOE+力Jacobian统一运动静力误差；几何/变形参数同标定；贝叶斯优化GPR拟合残差 | 官方摘要相对比较方法提升约8.1%—54.8%；基准细节未核实，不作统一排名；A 仅摘要/官方公开信息；官方摘要 | 缺全文；无独立分量精度、跨型号和覆盖结果可据 | G/E机理联合识别+残差的近邻；优先获取全文 |
| D03 | Artificial Neural Network Guided Compensation of Nonlinear Payload and Wear Effects for Industrial Robots | Julian Raible; Oliver Rettig; Benjamin Alt; Alper Yaman; Isabelle Katharina Gauger; Lorenzo Biasi; Silvan Müller; Darko Katic; Marcus Strand; Marco Huber | 2023；正式发表；截至2026-12-02核验 | IEEE CASE 2023 | [10.1109/CASE56687.2023.10260559](https://publica.fraunhofer.de/entities/publication/c8960868-f558-4f7f-978b-db8e2370704c) | UR5e负载实机；磨损另用仿真 | P1；； | 先DH标定，再ANN学习非几何位置修正；两种修正/逆运动学连接方式 | 表II：默认RMSE/MAE/MAX=1.40/1.28/2.42 mm，DH+Method2=0.57/0.54/0.98 mm；F 全文关键章节/定向核验；PDF p7 表II；p3—4输入与架构；p7—8磨损仿真 | 磨损证据为仿真；自称robot-agnostic方法不代表已验证跨机器人共享权重 | 经典机理+ANN残差基线，防止把多输入/多案例当来源分解 |
| D04 | CME-EPC: A coarse-mechanism embedded error prediction and compensation framework for robot multi-condition tasks | Teng Zhang; Fangyu Peng; Xiaowei Tang; Rong Yan; Runpeng Deng | 2024；正式发表；截至2026-12-02核验 | Robotics and Computer-Integrated Manufacturing 86:102675 | [10.1016/j.rcim.2023.102675](https://www.sciencedirect.com/science/article/pii/S0736584523001503) | Stäubli TX2-90L；无载/恒载/动态载4任务 | P1；； | 粗机理仿真域+主动标注few-shot+聚类替换与平衡域适应；共享网络部分冻结 | 10%标注；表6 N-LINE位置RMSE=0.053 mm，表7某任务最大均值改善94.31%，非跨机型指标；F 全文关键章节/定向核验；PDF p3 表1—2；p6表3；p10表6；p11表7；p13—14比例分析 | 单型号多工况；输入假设较完整；不分G/E贡献标签 | 目标域few-shot与模拟失配强对照；须区别固定权重support条件预测 |
| D05 | A Novel Deep Learning-Based Spatio-Temporal Model for Prediction of Pose Residual Errors in Optical Processing Hybrid Robot | Jun Li; Gang Cheng; Yusong Pang | 2024；正式发表；截至2026-12-02核验 | IEEE Transactions on Industrial Informatics 20(6):8749–8762 | [10.1109/TII.2024.3369246](https://doi.org/10.1109/TII.2024.3369246) | 光学加工混联机器人 | P1；； | EKF先标定几何；IASTGCN用传感器时空图/注意力/门控膨胀卷积预测残差 | 作者在3种加工轨迹比较MAE/RMSE/MAPE及模块消融；数值表为图像，本轮未逐格核验；F 全文关键章节/定向核验；PDF p9输入；p10—11 表III—IV及消融说明；p12表V—VI | 静态重复到位数据不能直接构造其真实时序；GNN节点是传感器，不能当跨机械臂形态泛化证据 | 结构化序列预测候选，当前R机制适配性较低 |
| D06 | Robotic machining quality enhancement via physics-informed error prediction and collaborative compensation | Teng Zhang; Zhao Yang; Xiaowei Tang; Fangyu Peng; Runpeng Deng; Rong Yan | 2026；正式发表：AEI 72:104459，2026-05（Crossref/出版商与本地PDF一致） | Advanced Engineering Informatics 72:104459 | [10.1016/j.aei.2026.104459](https://www.sciencedirect.com/science/article/pii/S1474034626001515) | Stäubli机器人+外部线性轴的曲面铣削系统 | P1；； | 时空注意力总误差预测+物理约束补偿量再分配；等效、敏感性与外轴利用损失 | 表6 W5曲面加工Peak/Mean=0.139/0.029 mm；不能当G/E/R分解RMSE；F 全文关键章节/定向核验；PDF p6—8 §3.3；p14表4；p19表6—7 | unsupervised distributed prediction一词容易误读为误差源分解；实际是补偿决策 | 输出物理一致性和多执行器约束参考；不是核心来源恢复先例 |
| D07 | Uncertainty-aware Cartesian error compensation in industrial robots via point interval prediction and residual calibration | Ihtisham Ul Haq; Luigi D’Alfonso; Luigi Longo; Giuseppe Fedele; Francesco Lamonaca | 2026；正式发表：Discover Robotics 2:2，2026-02-05 | Discover Robotics 2:2 | [10.1007/s44430-026-00017-5](https://link.springer.com/article/10.1007/s44430-026-00017-5) | 4DOF串联机器人合成数据，非实机 | P4；P1； | LSTM点预测+LSTM区间+ridge/分区线性/ANFIS残差校准及退回门 | 摘要RMSE改善x +4.7%、z +8.1%、y −2.7%；突变轴欠覆盖；不能宣传全轴改善；F 全文关键章节/定向核验；PDF p1摘要；p7—9输入；p12起实验；§5 | 纯合成4DOF；误差量级不等于典型工业误差；未实机/6D验证 | 可信性失效案例与校准拒绝机制参考 |
| D08 | Evidence-based Bayesian neural network for uncertainty quantification of industrial robots | Xinyu Jia; Luqian Gao; Xing-ao Li; Shuoshuo Shen; Guosong Ning; Dequan Zhang | 2026；正式发表：AEI 76 Part C:105056，2026-11（Crossref/出版商/PDF） | Advanced Engineering Informatics 76, Part C:105056 | [10.1016/j.aei.2026.105056](https://www.sciencedirect.com/science/article/pii/S1474034626007482) | HSR-JR612与HSR-JR650，两机分别建模 | P4；； | Bayes-by-Backprop BNN+广义/χ证据下界CLBO架构选择；高斯预测CRPS | HSR-JR612仅50样本按8:1:1；表4原始位置RMSE=152.07 mm、PICP=88.67%（p11称99%区间）；非误差残差补偿；表4统计集是否严格仅test未核实；F 全文关键章节/定向核验；PDF p3式5—8；p5逐维CRPS；p10—12 §4.1.5；p13表4；p15—16表6 | 原始坐标回归任务与误差残差不等价；高维协方差只按输出逐维CRPS，不能据此证明联合校准 | BNN模型选择与小样本UQ的批判性对照；不建议直接移植 |
| D09 | Simultaneous compensation of geometric and compliance errors for robotics with consideration of variable payload effects | Hung-Ming Li; Chien-Kuan Liu; Yong-Chun Yang; Meng-Shiun Tsai | 2024；正式发表；截至2026-12-02核验 | Mechatronics 102:103228 | [10.1016/j.mechatronics.2024.103228](https://www.sciencedirect.com/science/article/pii/S095741582400093X) | 串联工业机械臂；简化两连杆柔顺分析，实机型号未核实 | P2；P3（候选）；主P2；辅P3候选（非确证）。摘要/部分正文支持物理多类模型与合成补偿，不足以确认独立分量预测、组合关系和来源正确性验证均已完成。 | 变负载先估柔顺系数，再给定系数识别几何和连杆参数，生成校准轨迹 | 摘要定位精度改善80%—90%；逐负载表值未核实；P 部分正文/索引/摘要；出版商Abstract与Introduction；§3变负载方法摘要 | 阶段估计误差会传播；独立真实分量标签和严格唯一性需全文确认 | 负载变化可为G/E区分提供额外激励，是否足够取决于观测秩；也可由其他独立物理测量提供约束；不能据此断言负载激励是一般必要条件。 |
| D10 | Gaussian process regression for enhancing the positional accuracy of collaborative robot | Shuo Chen; Dongdong Kong; Dongdong Chen | 2025；正式发表；截至2026-12-02核验 | Measurement 256:118142 | [10.1016/j.measurement.2025.118142](https://www.sciencedirect.com/science/article/abs/pii/S0263224125015015) | Elite EC63协作机械臂 | P4；P1； | 关节空间GPR位置误差及置信区间；核对比；KL散度评估区间 | 官方摘要补偿后mean absolute positional error<0.05 mm；全文表及样本组织未核实；A 仅摘要/官方公开信息；官方摘要 | 不能由“误差服从GP”摘要推断现场重复R已被验证；区间是否潜在均值或新观测需核实 | 最直接的R/空间概率先例候选，优先补全文核对随机变量 |
| D11 | An Active Learning Based Robot Kinematic Calibration Framework Using Gaussian Processes | Ersin Daş; Joel W. Burdick | 2023；正式发表；截至2026-12-02核验 | 2023 IEEE International Conference on Robotics and Automation (ICRA) :11495-11501 | [10.1109/ICRA48891.2023.10161070](https://arxiv.org/abs/2303.03658) | 2DOF、6DOF OceanWATERS、7DOF Barrett WAM仿真 | P1；P4； | 7个独立标量GP拟合名义FK的XYZ+四元数残差，GP-UCB主动选择采样点 | 3种仿真臂比较主动与随机/传统标定；不提取未逐格核验数值；F 全文关键章节/定向核验；PDF p2—4式21及§III-A；§IV | §III-A承认7独立GP忽略输出耦合；2025后续修正位姿核几何 | 有限观测预算和误差GP基线；不能直接用四元数欧氏GP作6D联合分布 |
| D12 | Efficiently Improving and Quantifying Robot Accuracy In Situ | Karl Van Wyk; Joe Falco; Geraldine Cheok | 2019；2019作者稿；NIST/PMC登记TASE，但未核实IEEE正式卷期与DOI；PMC所列DOI实际为arXiv DOI | NIST/PMC作者稿登记IEEE Transactions on Automation Science and Engineering（正式卷期未核实） | [原始论文](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ) | 7DOF KUKA；动捕与激光跟踪仪对照 | P4；P2； | 零偏及传感器配准的Bayesian/MCMC标定，传播参数与误差模型不确定性 | 验证集表VIII，激光跟踪post-registration absolute mean=1.509 mm；不能与relative 0.492 mm混淆；F 全文关键章节/定向核验；PDF §IV—VII；表VIII | 仅更新zero-offset；作者估计剩余误差主要无法由零偏后验解释；不是空间R协方差模型 | 区分参数认知误差、残差与测量链；校准只能降低可解释系统项 |
| D13 | Identification of geometrical and elastostatic parameters of heavy industrial robots | A. Klimchik; Y. Wu; C. Dumas; S. Caro; B. Furet; A. Pashkevich | 2013；正式发表；截至2026-12-02核验 | 2013 IEEE International Conference on Robotics and Automation :3707-3714 | [10.1109/ICRA.2013.6631098](https://arxiv.org/abs/1311.6810) | KUKA KR270重载工业机器人，重力补偿器 | P2；；主P2。标题中的geometrical不应被扩张解释为已经验证机器人整体G与E误差场的独立恢复。 | 重力补偿器几何辨识；VJM关节/补偿器弹性联合辨识与试验设计；Gibbs参数区间 | KR270实机；表II为补偿器几何参数及3σ CI，表IV为关节/补偿器弹性参数及3σ CI；无本轮确证的整体G/E逐源恢复与总量预测联合评估；F 全文关键章节/定向核验；PDF p3 §IV范围；p5表II；p5—8 §V；p8表IV/结论 | 依赖已知重载结构及专用加载实验；不处理未知机制或结构共享迁移 | 弹性参数、补偿器机制及观测设计的经典依据；不能作为完整G/E联合预测已获验证的先例 |
| D14 | Design of Calibration Experiments for Identification of Manipulator Elastostatic Parameters | Alexandr Klimchik; Anatol Pashkevich; Yier Wu; Stéphane Caro; Benoît Furet | 2012；arXiv官方journal-ref及作者HAL履历确认2012期刊出处；本轮全文为arXiv作者稿，期刊DOI未核实 | Journal of Mechanics Engineering and Automation 2 (2012):531–542 | [原始论文](https://arxiv.org/abs/1211.6101) | 用于加工的串联机械臂弹性参数 | P2；； | 面向目标工位与力方向的非线性最优实验设计；最小化辨识后末端位置误差 | 给串联机械臂应用例；未核实可与本项目比较的统一RMSE；F 全文关键章节/定向核验；作者PDF p3—8实验设计与例子 | 模型/噪声和目标工位假设明确；最优性随任务与载荷改变 | 支持预算应同时按独特构型和重复数评价；识别任务相关设计 |
| D15 | Visual-Based Joint Compliance Calibration Using Measurement Pose Optimization | Xiaotian Zhang; Yusheng Wang; Shouhei Shirafuji; Naoya Kagawa; Noritaka Takamura; Keiji Okuhara; Hiroyasu Baba; Jun Ota | 2025；正式发表；截至2026-12-02核验 | International Journal of Automation Technology 19:204-215 | [10.20965/ijat.2025.p0204](https://www.jstage.jst.go.jp/article/ijat/19/3/19_204/_article/-char/en) | 相机观测的工业机器人柔顺标定 | P2；； | LPOE联合zero-offset/柔顺；改进视觉可观测性指标选姿，降低相机误差敏感性 | 官方摘要报告改善零偏/柔顺标定；详细数值未核实；P 部分正文/索引/摘要；J-STAGE正文p205、p211；DOI核验 | 全文PDF可下载但本环境AES解析依赖缺失；只使用已核实公开正文片段 | 信息预算不仅多少，还取决于测量通道与噪声方向 |
| D16 | A method for calibrating robotic kinematic parameters based on a multi-error source model and an optimized measurement pose set | Bo Cheng; Bo Wang; Shujun Chen; Ziqiang Zhang; Jun Xiao | 2025；正式发表；截至2026-12-02核验 | Industrial Robot: the international journal of robotics research and application 52:618-630 | [10.1108/IR-10-2024-0482](https://doi.org/10.1108/IR-10-2024-0482) | Nantong Zhenkang ZK1400-6 | P2；； | MDH加入减速比/靶球安装/坐标变换误差；NSGA-II优化O1与柔性变形指标 | 官方摘要定位精度2.11→0.31 mm（85.3%），指标细节未核实；A 仅摘要/官方公开信息；官方摘要 | 减少柔性污染不等于学到E场；测量靶安装误差与机器人G不能混为一源 | 测量模型与机器人误差应分开，支持点选择须降低混淆 |
| D17 | Modeling and compensation of measurement errors in hand-eye system for heavy-load industrial robots with line laser sensor | Xiaoyu Guo; Bao Zhu; Meng Chi; Chen Liu; Yanding Wei; Qiang Fang | 2026；正式发表：RCIM 98:103155，2026-04；DOI含2025不代表卷年2025 | Robotics and Computer-Integrated Manufacturing 98:103155 | [10.1016/j.rcim.2025.103155](https://www.sciencedirect.com/science/article/abs/pii/S0736584525002091) | 重载机器人+线激光传感器手眼测量系统 | P2；P3（候选）；主P2；辅P3候选（非确证）。摘要/部分正文支持物理多类模型与合成补偿，不足以确认独立分量预测、组合关系和来源正确性验证均已完成。 | MSCC联合几何、柔顺、跟踪仪外参；CMA-ES/退火/LM三阶段EALM优化 | 官方摘要在线测量mean/max=0.0545/0.1296 mm，降低84.36%/78.31%；不是纯TCP分解精度；P 部分正文/索引/摘要；出版商摘要及§2—4概览 | 摘要与公开引言；独立真实源标签、全局可辨识性未核实 | 非常接近G/E联合物理辨识，测量链干扰必须另列 |
| D18 | High-order joint-dependent kinematic error modeling and compensation considering joint flexibility in industrial robots | Tao Ling; Xu Zhang; Dawei Tu; Xianpeng Zhang | 2026；正式发表：Mechatronics119:103583，2026-10 | Mechatronics 119:103583 | [10.1016/j.mechatronics.2026.103583](https://www.sciencedirect.com/science/article/abs/pii/S0957415826001315) | TB6-R10，标称重复性0.05 mm | P2；P3（候选）；主P2；辅P3候选（非确证）。摘要/部分正文支持物理多类模型与合成补偿，不足以确认独立分量预测、组合关系和来源正确性验证均已完成。 | Chebyshev高阶构型相关关节几何误差+自重/载荷柔顺参数；混合选姿 | 官方摘要max4.197→0.115 mm，mean1.405→0.043 mm；跨payload对比，非跨机型；P 部分正文/索引/摘要；出版商Abstract；§4实验TB6-R10；结论Chebyshev | 近年复杂物理模型已有，创新不能仅称几何+弹性；高阶参数混淆需独立审查 | 当前G/E生成模型外的结构化机制偏移对照 |
| D19 | Refinement Modeling Method of Error Field in Full Domain for Industrial Robot and Its Corresponding Error Compensation Strategy | Dequan Zhang; Xingao Li; Ning Zhang; Guosong Ning; Xu Han | 2024；正式发表；截至2026-12-02核验 | 机械工程学报 / Journal of Mechanical Engineering 60(13):316起；页末未核实 | [10.3901/JME.2024.13.316](https://qikan.cmes.org/jxgcxb/EN/10.3901/JME.2024.13.316) | 3/12/50 kg三种国产机器人，分别建模 | P1；； | 名义XYZ→位置误差RBF；交叉验证+PSO；工作域误差场补偿 | 官方摘要3机最大绝对误差分别降低42.55%/76.07%/82.24%；具体型号未核实；A 仅摘要/官方公开信息；官方摘要 | “空间误差场”一词不自动代表随机过程；不分来源 | 空间均值场基线与术语区分 |
| D20 | An online prediction and compensation method for robot position errors embedded with error-motion correlation | Teng Zhang; Hao Sun; Fangyu Peng; Xiaowei Tang; Rong Yan; Runpeng Deng | 2024；正式发表；截至2026-12-02核验 | Measurement 234:114866 | [10.1016/j.measurement.2024.114866](https://www.sciencedirect.com/science/article/abs/pii/S0263224124007516) | 工业机器人无载轨迹与加工两个工况 | P1；； | 显式error-motion correlation/error-step；在线自发现与自调整预测/补偿 | 公开摘要验证无载/加工；本轮未提取未核实数值；P 部分正文/索引/摘要；出版商公开摘要/引言 | 需要真实时间信息；不应把结构化预测模块视为物理源 | 机制变化/误差突变压力测试参考 |
| D21 | A machine learning–based tool for enhancing position accuracy in industrial robots with a reduced dataset | Giuseppe Romano; Pietro Bilancia; Alberto Locatelli; Mirko Mucciarini; Manuel Iori; Marcello Pellicciari | 2026；正式发表：RCIM101:103289，2026-10；2026-02-27接受，作者正式PDF/数据公开 | Robotics and Computer-Integrated Manufacturing 101:103289 | [10.1016/j.rcim.2026.103289](https://iris.unimore.it/bitstream/11380/1403148/1/RCIM_MLofflineIR.pdf) | KUKA KR210 R2700 prime+FARO（无姿态测量） | P1；； | TabPFN等小表格回归比较；离线程序位置补偿；控制空间网格与工况采样 | 64位置×6方向×3负载=1152样本，约1h；不能称仅64条观测。新负载65/92kg验证；最高改善98.4%来自作者结果；P 部分正文/索引/摘要；PDF p14 64×6×3与Fig7；Mendeley DOI10.17632/6k37n6v5k5.1 | 位置而非6D；重复/方向变化是系统工况，不等同当前R；方法泛化与机型迁移分开 | 必须加入的小样本强非深度基线；优先读公开代码/数据 |
| D22 | A vision-based self-calibration method for industrial robots using variable pose constraints | Yiyang Feng; Jianhui He; Jingbo Luo; Zaojun Fang; Chi Zhang; Guilin Yang | 2026；正式发表：RCIM98:103142，2026-04；DOI为2025 | Robotics and Computer-Integrated Manufacturing 98:103142 | [10.1016/j.rcim.2025.103142](https://www.sciencedirect.com/science/article/pii/S0736584525001966) | Aubo i5；单目+双目视觉 | P1；； | POE可变位姿约束；工具坐标系表达误差以分离姿态测量对位置的污染 | 官方摘要平均位置2.47→0.77 mm，平均姿态0.016→0.0039 rad；A 仅摘要/官方公开信息；官方摘要 | pose measurement errors decoupled不是多源误差分解；标定输入有视觉约束 | 仅位置信息预算与姿态观测价值的近邻 |
| D23 | Experimental Analysis of Robot Hybrid Calibration Based on Geometrical Identification and Artificial Neural Network | Maxime Selingue; Adel Olabi; Stephane Thiery; Richard Bearee | 2022；正式发表；截至2026-12-02核验 | IECON 2022 – 48th Annual Conference of the IEEE Industrial Electronics Society :1-6 | [10.1109/IECON49645.2022.9968704](https://ieeexplore.ieee.org/document/9968704/) | 轻量协作机器人、特定子工作空间 | P1；； | 解析几何标定+ANN合并残差；实验优化混合校准 | IEEE摘要定位误差3.10→0.13 mm（特定子工作空间，指标细节未核实）；A 仅摘要/官方公开信息；官方摘要 | 局部工作空间、非物理逐源标签；后续2026D26更有预算分析 | 混合残差方法沿革和ANN基线 |
| D24 | Compensation of Geometric, Backlash, and Thermal Drift Errors Using a Universal Industrial Robot Model | Pirmin Sigron; Ivo Aschwanden; Markus Bambach | 2024；2023-11-06在线；正式卷期2024-10，TASE21(4):6615–6627 | IEEE Transactions on Automation Science and Engineering 21:6615-6627 | [10.1109/TASE.2023.3328835](https://doi.org/10.1109/TASE.2023.3328835) | KUKA KR16与KR30，分别标定；不同热激励 | P3；；主P3仅指显式多个物理子模型与总量补偿/预测联合验证；仍未确证全部分量独立真值恢复和全局来源唯一性，不能升级P5。 | 通用POE机器人模型，联合几何/背隙/热膨胀参数拟合，同一测量序列 | 摘要平均位置误差：KR16 3.39→0.13 mm，KR30 0.36→0.12 mm；§VI-C未见热激励下固定参考位姿最大热漂移0.38→0.10 mm；F 全文关键章节/定向核验；PDF p2摘要；p11 §VI-C热漂移数值及表V—VI；p12表VII；p12—13讨论；表图未逐格转录 | 物理模型普适表示≠参数跨结构泛化；本项目未采温度，不能直接并入R | 已有真正多物理源联合模型，必须作为创新边界基准 |
| D25 | A Unified Calibration Framework for High-Accuracy Articulated Robot Kinematics | Philip Tobuschat; Simon Duenser; Markus Bambach; Ivo Aschwanden | 2026；2026-01-23 v1预印本；截至本轮未核实正式期刊发表 | arXiv:2601.16638v1 | [10.48550/arXiv.2601.16638](https://arxiv.org/abs/2601.16638) | KUKA KR30-3，温度/背隙/负载相关实验 | P3；；主P3仅指显式多个物理子模型与总量补偿/预测联合验证；仍未确证全部分量独立真值恢复和全局来源唯一性，不能升级P5。 | 每个物理效应作为虚拟关节；解析梯度Gauss-Newton+正则；时间CV/消融/Fisher谱 | 5折时间CV表I：几何模型验证mean102.3 μm，完整mean26.8/max97.4 μm；另行去除rolling-mean热漂移后平均重复离差6.26 μm、RP14.52 μm（非直接R真值）；F 全文关键章节/定向核验；PDF p6 §III-D；p9 表I；p10 Fisher；p12局限 | 最接近的物理多源模型仍以正则解决G/E-like重叠；单机；余误差含未建模确定项 | 优先S：既是强近邻，也直接显示分解可辨识性不能由总误差小自动推出 |
| D26 | Data-efficient, Fast and Autonomous Hybrid Calibration for Robot Positioning Accuracy Enhancement using Active Learning-based Method | Maxime Selingue; Adel Olabi; Stéphane Thiery; Richard Bearee | 2026；2026-02-13在线，2026-03-11 version of record；正式发表 | Journal of Intelligent & Robotic Systems112:26 | [10.1007/s10846-026-02356-2](https://link.springer.com/article/10.1007/s10846-026-02356-2) | KUKA KR300与LBR iiwa14R820；分别标定 | P1；P4； | MDH几何标定+Matérn3/2 GPR残差；自适应noise核、Halton初始点、基于不确定性图的主动采样/停止 | 表7 iiwa30验证点mean/max=0.109/0.266 mm；GP只用19样本。KR300 GP24点，不能忽略先前几何观测预算；F 全文关键章节/定向核验；PDF p10预算；p13表6；p14表7；p15§5.3与表9 | 少于30仅指GP阶段；固定工况限制很强；σ图均匀并非预测可信性充分条件 | 支持预算、成本与OOD失败的强基线；对R可借核而不能照搬语义 |
| D27 | Bayesian Optimal Experimental Design for Robot Kinematic Calibration | Ersin Daş; Thomas Touma; Joel W. Burdick | 2025；ICRA2025正式会议；2024预印本，v3更新2025-03-05 | 2025 IEEE International Conference on Robotics and Automation (ICRA) :1-7 | [10.1109/ICRA55743.2025.11127428](https://arxiv.org/abs/2409.10802) | OWLAT NASA采样机械臂实机与仿真 | P2；P4； | S³×R³几何有效Riemannian Matérn核GP-BO选位姿；测地误差目标；QP校准DH | 作者实机与仿真验证；本轮不抄录尚未逐表核验数值；F 全文关键章节/定向核验；arXiv HTML §III Example1/Matérn，§IV—V；正式版本差异未逐字比对 | 2023方法的四元数独立高斯问题被本论文主动修正；BO目标最优化保证不等于整个场风险最小化 | S/A：姿态核与预算设计；当前小误差切空间与全SO3建模应区分 |

## 表3：前人研究任务分类统计

| 主类别 | 定义 | 严格主类数量 | 本库文献 | 主要方法与研究空白 |
| --- | --- | --- | --- | --- |
| P1 | 主要只预测/补偿总误差 | 11 | D03,D04,D05,D06,D11,D19,D20,D21,D22,D23,D26 | 低总误差不证明分量正确；少样本不等于跨结构。 |
| P2 | 主要识别物理误差参数/来源；未充分证明完整分量预测与总量联合 | 9 | D02,D09,D13,D14,D15,D16,D17,D18,D27 | 参数标定不自动成为来源函数预测；满秩/标签/交互分配需核查。 |
| P3 | 同时含可解释多源模型与总量预测/补偿；本库仅确认模型级联合 | 2 | D24,D25 | 来源作用可计算但缺独立真实源标签；无完整当前同场R与结构OOD证据。 |
| P4 | 主要随机误差/不确定性量化；可兼总量预测 | 5 | D01,D07,D08,D10,D12 | 区间或GP方差不等于识别机器人重复场；仪器噪声、相关性与认知项常混杂。 |
| P5 | 总量、物理来源分解、随机误差量化三者共同得到验证 | 0 | 本纳入集未确认 | 本纳入集未确认；不能推论所有文献均不存在。 |

| 统计边界 | 说明 |
| --- | --- |
| P3候选 | D02/D09/D17/D18为有联合建模线索但全文证据不足的P2，辅标签P3候选；与D24/D25已核验模型级P3分开。D13仅重力补偿器几何与弹性辨识，不当作机器人整体G/E已完成分解。 |
| 多重标签 | D01等P4可兼总量P1；辅标签不互斥，不与主类别相加。完整列表在CSV secondary_categories/classification_note。 |
| 不纳入物理分解的例子 | D04共同/独特多任务特征是统计表示；D06分配关节补偿不是识别物理来源；X54 multi-source指数据站点，非G/E/R。 |

## 表4：总误差预测方法对比

| 论文 | 输入与可用观测 | 输出/模型 | 物理信息用法 | 指标与已核实结果 | 跨结构/分布偏移 | 不完整信息/预算 | 训练推理成本/局限 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [D01](https://www.sciencedirect.com/science/article/pii/S0736584524000516) | 20步序列；无载q与qdot共12维，有载再加法兰6维广义力，共18维（§3.1.1 p4） | 6维位置差与Euler角差的点值/逐维区间；ANFIS逐维校准补偿值，非SO(3)测地角（Appendix B）；LSTM点预测+上下界网络，覆盖-区间宽度损失、ensemble与ANFIS补偿值校准 | 误差微分运动推导用于任务说明；预测主体数据驱动 | 点RMSE、PICP、MPIW/PINAW；补偿后误差；LINE完整流程（含ANFIS校准）位置/Euler姿态RMSE 0.012 mm/0.006°，PICP 0.997/0.999（表2—3）；纯ensemble校准前为0.023 mm/0.015°（表4） | 单机多任务/工况，未发现共享模型跨未见结构实验 | 训练/测试比例与小样本，不是字段缺失预算 | 比较预测器；完整训练推理成本未逐项核验；区间高覆盖不等于多维联合校准；没有G/E/R真值；运动序列信息多于静态到位接口 |
| [D02](https://ieeexplore.ieee.org/document/10462209/) | 关节状态、运动学/力映射、负载与实测末端信息；完整维度未核实 | 几何/柔顺模型参数、合成误差与GP残差；LPOE+力Jacobian统一运动静力误差；几何/变形参数同标定；贝叶斯优化GPR拟合残差 | 局部POE、力Jacobian、adjoint映射 | 不同负载标定精度；官方摘要相对比较方法提升约8.1%—54.8%；基准细节未核实，不作统一排名 | 公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究 | 公开材料未说明多档缺失输入预算；全文未核实 | 未核实；缺全文；无独立分量精度、跨型号和覆盖结果可据 |
| [D03](https://publica.fraunhofer.de/entities/publication/c8960868-f558-4f7f-978b-db8e2370704c) | 关节角θ、负载质量m；磨损分支不需要m | 3D位置修正或通过运动学变换补偿关节；先DH标定，再ANN学习非几何位置修正；两种修正/逆运动学连接方式 | DH/IK与数据网络结合 | RMSE/MAE/MAX，未见位置和负载留出；表II：默认RMSE/MAE/MAX=1.40/1.28/2.42 mm，DH+Method2=0.57/0.54/0.98 mm | 同UR5e未见位置/质量；没有跨型号零样本证据 | 无字段缺失研究；未见质量并非缺失质量 | 未核实；磨损证据为仿真；自称robot-agnostic方法不代表已验证跨机器人共享权重 |
| [D04](https://www.sciencedirect.com/science/article/pii/S0736584523001503) | 关节/工况、粗运动学与刚度模拟数据、少量目标域实测标签 | 位姿误差与补偿；粗机理仿真域+主动标注few-shot+聚类替换与平衡域适应；共享网络部分冻结 | DH几何与关节刚度/外力生成粗机理域 | MAE、RMSE、补偿误差均值/范围；噪声与标注比例分析；10%标注；表6 N-LINE位置RMSE=0.053 mm，表7某任务最大均值改善94.31%，非跨机型指标 | 显式仿真—实测域适应；目标域有标签、需适配，非无目标域DG | 2/3/5/10/20%目标标注比例；非输入字段缺失 | 未核实；单型号多工况；输入假设较完整；不分G/E贡献标签 |
| [D05](https://doi.org/10.1109/TII.2024.3369246) | 每时间步20个传感器变量；滑动序列；不是机器人拓扑跨结构图 | 位置与姿态残差；EKF先标定几何；IASTGCN用传感器时空图/注意力/门控膨胀卷积预测残差 | 几何误差模型与EKF；后续传感器图学习 | 位置/姿态MAE/RMSE/MAPE、训练推理时间；作者在3种加工轨迹比较MAE/RMSE/MAPE及模块消融；数值表为图像，本轮未逐格核验 | 同一混联机器人3类轨迹；未见结构迁移证据 | 软传感器为未来工作；20变量序列完整输入 | 未核实；静态重复到位数据不能直接构造其真实时序；GNN节点是传感器，不能当跨机械臂形态泛化证据 |
| [D06](https://www.sciencedirect.com/science/article/pii/S1474034626001515) | 关节/加工序列、主轴扭矩、工作条件与先验灵敏度 | 总位姿误差与机器人/外部轴的补偿控制分配；时空注意力总误差预测+物理约束补偿量再分配；等效、敏感性与外轴利用损失 | Jacobian灵敏度、几何/柔顺机理用于约束 | 预测MAE/RMSE、加工误差、关节调整量；表6 W5曲面加工Peak/Mean=0.139/0.029 mm；不能当G/E/R分解RMSE | 未见跨机器人结构留出实验 | 未见字段缺失预算实验 | 未核实；unsupervised distributed prediction一词容易误读为误差源分解；实际是补偿决策 |
| [D07](https://link.springer.com/article/10.1007/s44430-026-00017-5) | 4关节角+4关节速度，长度20窗口 | XYZ点预测、6个区间端点、校准残差；LSTM点预测+LSTM区间+ridge/分区线性/ANFIS残差校准及退回门 | 合成漂移/突变/周期场景；无来源物理分支 | RMSE、PICP/MPIW、PIT；按轨迹划分；摘要RMSE改善x +4.7%、z +8.1%、y −2.7%；突变轴欠覆盖；不能宣传全轴改善 | 留一轨迹，不是跨结构；刻意漂移/突变合成压力测试 | 只关节遥测，未做多档字段缺失 | 未核实；纯合成4DOF；误差量级不等于典型工业误差；未实机/6D验证 |
| [D08](https://www.sciencedirect.com/science/article/pii/S1474034626007482) | 动力学q/qd/qdd；运动学6关节角 | 关节力矩或原始XYZ位置的分布，非残差误差源；Bayes-by-Backprop BNN+广义/χ证据下界CLBO架构选择；高斯预测CRPS | 主要数据驱动；以网络权重概率化 | RMSE、CRPS、PICP、MPIW；HSR-JR612仅50样本按8:1:1；表4原始位置RMSE=152.07 mm、PICP=88.67%（p11称99%区间）；非误差残差补偿；表4统计集是否严格仅test未核实 | 两机分别实验；无跨型号共享训练/留出证据 | 少样本不等于缺失输入；未见多档支持机制 | p11—12：15架构约2.5 h；100次前向约10 s/预测（该运动学用例）；原始坐标回归任务与误差残差不等价；高维协方差只按输出逐维CRPS，不能据此证明联合校准 |
| [D09](https://www.sciencedirect.com/science/article/pii/S095741582400093X) | 多负载、关节/末端位置、MDH模型 | 柔顺系数、几何参数及合成补偿；变负载先估柔顺系数，再给定系数识别几何和连杆参数，生成校准轨迹 | MDH、线性柔顺、自重/外载 | RMSE、均值、最大值、STD；摘要定位精度改善80%—90%；逐负载表值未核实 | 不同payload实验，不代表跨结构迁移 | 公开材料未说明多档缺失输入预算；全文未核实 | 未核实；阶段估计误差会传播；独立真实分量标签和严格唯一性需全文确认 |
| [D10](https://www.sciencedirect.com/science/article/abs/pii/S0263224125015015) | 关节构型与已测位置误差 | XYZ位置误差与CI；关节空间GPR位置误差及置信区间；核对比；KL散度评估区间 | 作者论证关节空间GP误差机制，具体假设须全文复核 | 绝对位置误差、CI/KL、核函数比较；官方摘要补偿后mean absolute positional error<0.05 mm；全文表及样本组织未核实 | 公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究 | 公开材料未说明多档缺失输入预算；全文未核实 | 未核实；不能由“误差服从GP”摘要推断现场重复R已被验证；区间是否潜在均值或新观测需核实 |
| [D11](https://arxiv.org/abs/2303.03658) | 关节角、名义DH/FK、噪声位姿观测 | 位姿残差均值/方差与下一采样构型；7个独立标量GP拟合名义FK的XYZ+四元数残差，GP-UCB主动选择采样点 | 名义FK+SE核；观测噪声设i.i.d.零均值高斯 | 标定误差、采样轮数；非实机随机场检验；3种仿真臂比较主动与随机/传统标定；不提取未逐格核验数值 | 多个结构各自标定，非跨机器人共享权重泛化 | 主动采样数量；无字段缺失 | 未核实；§III-A承认7独立GP忽略输出耦合；2025后续修正位姿核几何 |
| [D12](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ) | 关节构型、FK、两种参考仪的末端位置 | 零偏后验、定位误差分布；零偏及传感器配准的Bayesian/MCMC标定，传播参数与误差模型不确定性 | 运动学+坐标配准；高斯似然 | 相对/配准后绝对/理论位置精度、95%区间；验证集表VIII，激光跟踪post-registration absolute mean=1.509 mm；不能与relative 0.492 mm混淆 | 同机配置留出；非跨机型 | 36位姿173构型拟合；32位姿156构型验证，非缺失字段 | 未核实；仅更新zero-offset；作者估计剩余误差主要无法由零偏后验解释；不是空间R协方差模型 |
| [D17](https://www.sciencedirect.com/science/article/abs/pii/S0736584525002091) | 多构型/多载荷位置测量；手眼与外参关系 | 机器人及测量链参数、合成测量误差补偿；MSCC联合几何、柔顺、跟踪仪外参；CMA-ES/退火/LM三阶段EALM优化 | 统一elasto-geometrical与外参模型 | 综合扫描测量精度，来源单项误差未核实；官方摘要在线测量mean/max=0.0545/0.1296 mm，降低84.36%/78.31%；不是纯TCP分解精度 | 公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究 | 公开材料未说明多档缺失输入预算；全文未核实 | 未核实；摘要与公开引言；独立真实源标签、全局可辨识性未核实 |
| [D18](https://www.sciencedirect.com/science/article/abs/pii/S0957415826001315) | 构型、名义DH、外载荷、位置测量 | 关节相关几何/柔顺参数与位置补偿；Chebyshev高阶构型相关关节几何误差+自重/载荷柔顺参数；混合选姿 | 高阶误差矩阵与柔顺耦合 | max/mean/RMSE，负载变化；官方摘要max4.197→0.115 mm，mean1.405→0.043 mm；跨payload对比，非跨机型 | 不同外载荷；未见跨结构训练/测试说明 | 公开材料未说明多档缺失输入预算；全文未核实 | 未核实；近年复杂物理模型已有，创新不能仅称几何+弹性；高阶参数混淆需独立审查 |
| [D19](https://qikan.cmes.org/jxgcxb/EN/10.3901/JME.2024.13.316) | 名义末端XYZ与位置误差样本 | 位置误差向量；名义XYZ→位置误差RBF；交叉验证+PSO；工作域误差场补偿 | 非运动学校准；空间插值场 | 绝对误差范围/最大值；官方摘要3机最大绝对误差分别降低42.55%/76.07%/82.24%；具体型号未核实 | 三机分别验证，不等于训练一次跨结构；输入XYZ可能无法区分同位置不同关节构型 | 公开材料未说明多档缺失输入预算；全文未核实 | 未核实；“空间误差场”一词不自动代表随机过程；不分来源 |
| [D20](https://www.sciencedirect.com/science/article/abs/pii/S0263224124007516) | 机器人运动/工作条件序列；完整维度未核实 | 总位置误差与连续补偿；显式error-motion correlation/error-step；在线自发现与自调整预测/补偿 | 误差成因指导运动关联，而非逐来源监督 | 预测误差与补偿一致性，详细数值未核实；公开摘要验证无载/加工；本轮未提取未核实数值 | 工况/误差阶跃变化，跨结构未核实 | 公开材料未说明多档缺失输入预算；全文未核实 | 未核实；需要真实时间信息；不应把结构化预测模块视为物理源 |
| [D21](https://iris.unimore.it/bitstream/11380/1403148/1/RCIM_MLofflineIR.pdf) | 位置、approach方向、payload；速度敏感性预分析 | XYZ误差；无姿态/来源；TabPFN等小表格回归比较；离线程序位置补偿；控制空间网格与工况采样 | 工况敏感性筛选，非显式G/E方程 | MAE/RMSE、测量时间、补偿改善；64位置×6方向×3负载=1152样本，约1h；不能称仅64条观测。新负载65/92kg验证；最高改善98.4%来自作者结果 | 同机新空间点/负载；作者将不同厂商测试列为未来工作 | 网格密度预算，字段完整；不符合13档信息掩码 | 数据采集约1h vs稠密3.5h；各模型训练20—4000s范围非TabPFN统一成本；位置而非6D；重复/方向变化是系统工况，不等同当前R；方法泛化与机型迁移分开 |
| [D22](https://www.sciencedirect.com/science/article/pii/S0736584525001966) | 视觉位姿约束、机器人运动学/构型 | 运动学参数及位置/姿态校准结果；POE可变位姿约束；工具坐标系表达误差以分离姿态测量对位置的污染 | POE与观测几何 | 位置/姿态均值；官方摘要平均位置2.47→0.77 mm，平均姿态0.016→0.0039 rad | 公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究 | 公开材料未说明多档缺失输入预算；全文未核实 | 未核实；pose measurement errors decoupled不是多源误差分解；标定输入有视觉约束 |
| [D23](https://ieeexplore.ieee.org/document/9968704/) | 关节/机器人模型和位置观测；维度未核实 | 位置误差补偿；解析几何标定+ANN合并残差；实验优化混合校准 | 几何机理和ANN非几何残差 | 位置误差；IEEE摘要定位误差3.10→0.13 mm（特定子工作空间，指标细节未核实） | 公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究 | 公开材料未说明多档缺失输入预算；全文未核实 | 未核实；局部工作空间、非物理逐源标签；后续2026D26更有预算分析 |
| [D24](https://doi.org/10.1109/TASE.2023.3328835) | q、方向/背隙状态、4个温度传感器、机器人链几何与TCP测量 | 多类物理参数、合成位置补偿；通用POE机器人模型，联合几何/背隙/热膨胀参数拟合，同一测量序列 | POE、方向性背隙、温度驱动连杆膨胀 | 位置误差/热漂移，分模型对照与新热激励；摘要平均位置误差：KR16 3.39→0.13 mm，KR30 0.36→0.12 mm；§VI-C未见热激励下固定参考位姿最大热漂移0.38→0.10 mm | 真实未知热激励；两机重标定，不能称跨机器人预训练迁移 | 每机约300—400姿态，温度传感器必需；未见字段掩码 | 校准约1—4h（尺寸相关）；物理模型普适表示≠参数跨结构泛化；本项目未采温度，不能直接并入R |
| [D25](https://arxiv.org/abs/2601.16638) | 关节角、机器人链、温度、载荷/质量参数及末端测量 | 几何、柔顺、热、关节传动参数及合成TCP误差；每个物理效应作为虚拟关节；解析梯度Gauss-Newton+正则；时间CV/消融/Fisher谱 | SE3串联虚拟变换、线性弹簧、温度和关节传动模型 | mean/95%分位/max、参数跨fold变动、Fisher谱、独立重复性；5折时间CV表I：几何模型验证mean102.3 μm，完整mean26.8/max97.4 μm；另行去除rolling-mean热漂移后平均重复离差6.26 μm、RP14.52 μm（非直接R真值） | 同机时间留出/激励变化；跨型号迁移未验证 | 没有本项目的信息缺失预算 | 未核实；最接近的物理多源模型仍以正则解决G/E-like重叠；单机；余误差含未建模确定项 |
| [D26](https://link.springer.com/article/10.1007/s10846-026-02356-2) | 构型、位置测量；几何标定另外先做 | 残差均值/不确定性地图、下一观测点；另有姿态扩展；MDH几何标定+Matérn3/2 GPR残差；自适应noise核、Halton初始点、基于不确定性图的主动采样/停止 | 名义/已校准FK+局部GP | 平均/最大定位误差，采样数、核/噪声/停止策略比较；表7 iiwa30验证点mean/max=0.109/0.266 mm；GP只用19样本。KR300 GP24点，不能忽略先前几何观测预算 | §5.3改变姿态后mean约1mm/max2mm；子工作空间外可达0.7mm；两机分别拟合 | 主动采样预算；无字段缺失；固定姿态/payload主实验 | 未核实；少于30仅指GP阶段；固定工况限制很强；σ图均匀并非预测可信性充分条件 |

## 表5：多源误差分解方法对比

| 论文/证据口径 | 物理来源与组合 | 来源标签/监督 | 辨识性及混淆 | 物理约束 | 验证与泛化边界 |
| --- | --- | --- | --- | --- | --- |
| [D02](https://ieeexplore.ieee.org/document/10462209/)；P2；主P2；辅P3候选（非确证）。摘要/部分正文支持物理多类模型与合成补偿，不足以确认独立分量预测、组合关系和来源正确性验证均已完成。 | 几何+关节柔顺变形+未解释残差；残差不是独立物理源 | 总误差/实测末端位置标签 | 摘要称同时校准；未核实秩/唯一性证明 | 局部POE、力Jacobian、adjoint映射 | 官方摘要相对比较方法提升约8.1%—54.8%；基准细节未核实，不作统一排名；公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究；缺全文；无独立分量精度、跨型号和覆盖结果可据 |
| [D09](https://www.sciencedirect.com/science/article/pii/S095741582400093X)；P2；主P2；辅P3候选（非确证）。摘要/部分正文支持物理多类模型与合成补偿，不足以确认独立分量预测、组合关系和来源正确性验证均已完成。 | 几何误差+自重/外载柔顺变形 | 总误差/实测末端位置标签 | 明确指出柔顺与连杆参数耦合；利用负载变化分阶段解耦；全局唯一性未核实 | MDH、线性柔顺、自重/外载 | 摘要定位精度改善80%—90%；逐负载表值未核实；不同payload实验，不代表跨结构迁移；阶段估计误差会传播；独立真实分量标签和严格唯一性需全文确认 |
| [D13](https://arxiv.org/abs/1311.6810)；P2；主P2。标题中的geometrical不应被扩张解释为已经验证机器人整体G与E误差场的独立恢复。 | §IV几何主要指重力补偿器机构；§V识别关节与补偿器弹性。主链几何视为可另行标定，不能当完整G/E贡献恢复。 | 激光跟踪补偿器标记点与受载位移；不是独立机器人G/E场标签 | §IV补偿器几何可独立标定；§V关节/补偿器弹性须联合识别。DoE改善参数估计，未证明完整机器人G/E/R可辨识。 | VJM与任务位姿精度指标 | KR270实机；表II为补偿器几何参数及3σ CI，表IV为关节/补偿器弹性参数及3σ CI；无本轮确证的整体G/E逐源恢复与总量预测联合评估；公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究；依赖已知重载结构及专用加载实验；不处理未知机制或结构共享迁移 |
| [D14](https://arxiv.org/abs/1211.6101)；P2； | 弹性误差；不完成G/E/R分解 | 总误差/实测末端位置标签 | 信息矩阵需足秩；重复同一无激励点不能替代方向丰富的观测 | 柔顺回归与参数协方差传播 | 给串联机械臂应用例；未核实可与本项目比较的统一RMSE；公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究；模型/噪声和目标工位假设明确；最优性随任务与载荷改变 |
| [D15](https://www.jstage.jst.go.jp/article/ijat/19/3/19_204/_article/-char/en)；P2； | 几何零偏+关节柔顺 | 总误差/实测末端位置标签 | 视觉误差感知的可观测性；不能仅用普通Jacobian奇异值 | LPOE、视觉观测噪声传播 | 官方摘要报告改善零偏/柔顺标定；详细数值未核实；公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究；全文PDF可下载但本环境AES解析依赖缺失；只使用已核实公开正文片段 |
| [D16](https://doi.org/10.1108/IR-10-2024-0482)；P2； | 机器人参数与测量链误差分别建模；柔性主要通过选姿减小 | 总误差/实测末端位置标签 | O1可观测性+最小柔性变形双目标；独立物理分量真值未核实 | MDH与误差Jacobian | 官方摘要定位精度2.11→0.31 mm（85.3%），指标细节未核实；公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究；减少柔性污染不等于学到E场；测量靶安装误差与机器人G不能混为一源 |
| [D17](https://www.sciencedirect.com/science/article/abs/pii/S0736584525002091)；P2；主P2；辅P3候选（非确证）。摘要/部分正文支持物理多类模型与合成补偿，不足以确认独立分量预测、组合关系和来源正确性验证均已完成。 | 几何+柔顺+外部跟踪仪配准参数 | 总误差/实测末端位置标签 | 姿态/载荷多样性改善解耦；优化收敛不等于结构唯一性 | 统一elasto-geometrical与外参模型 | 官方摘要在线测量mean/max=0.0545/0.1296 mm，降低84.36%/78.31%；不是纯TCP分解精度；公开材料未说明跨型号训练—留出型号测试；不能据此断言论文完全未研究；摘要与公开引言；独立真实源标签、全局可辨识性未核实 |
| [D18](https://www.sciencedirect.com/science/article/abs/pii/S0957415826001315)；P2；主P2；辅P3候选（非确证）。摘要/部分正文支持物理多类模型与合成补偿，不足以确认独立分量预测、组合关系和来源正确性验证均已完成。 | 固定/构型相关几何+自重/外载变形 | 总误差/实测末端位置标签 | 高参数模型的稳定估计/采样；唯一性证明未核实 | 高阶误差矩阵与柔顺耦合 | 官方摘要max4.197→0.115 mm，mean1.405→0.043 mm；跨payload对比，非跨机型；不同外载荷；未见跨结构训练/测试说明；近年复杂物理模型已有，创新不能仅称几何+弹性；高阶参数混淆需独立审查 |
| [D24](https://doi.org/10.1109/TASE.2023.3328835)；P3；主P3仅指显式多个物理子模型与总量补偿/预测联合验证；仍未确证全部分量独立真值恢复和全局来源唯一性，不能升级P5。 | 几何、backlash、热漂移；各有机理但未提供独立物理场全真值 | 总误差/实测末端位置标签 | 参数冗余和模型完整性处理；实验可辨识不等于跨结构无条件唯一性 | POE、方向性背隙、温度驱动连杆膨胀 | 摘要平均位置误差：KR16 3.39→0.13 mm，KR30 0.36→0.12 mm；§VI-C未见热激励下固定参考位姿最大热漂移0.38→0.10 mm；真实未知热激励；两机重标定，不能称跨机器人预训练迁移；物理模型普适表示≠参数跨结构泛化；本项目未采温度，不能直接并入R |
| [D25](https://arxiv.org/abs/2601.16638)；P3；主P3仅指显式多个物理子模型与总量补偿/预测联合验证；仍未确证全部分量独立真值恢复和全局来源唯一性，不能升级P5。 | 几何+compliant bending+thermal+gear transmission，物理结构明确 | 总误差/实测末端位置标签 | §III-D明确承认柔顺与joint模型之间唯一识别不保证；λJ=1e-5选定分配。Fisher良好不是全局物理唯一性定理 | SE3串联虚拟变换、线性弹簧、温度和关节传动模型 | 5折时间CV表I：几何模型验证mean102.3 μm，完整mean26.8/max97.4 μm；另行去除rolling-mean热漂移后平均重复离差6.26 μm、RP14.52 μm（非直接R真值）；同机时间留出/激励变化；跨型号迁移未验证；最接近的物理多源模型仍以正则解决G/E-like重叠；单机；余误差含未建模确定项 |
| [D27](https://arxiv.org/abs/2409.10802)；P2； | 几何校准；GP是实验设计代理，不是独立G/E/R分布 | 总误差/实测末端位置标签 | 主动选姿改善数据条件；几何误差辨识不保证G/E分离 | 位姿流形核正定性、DH/QP | 作者实机与仿真验证；本轮不抄录尚未逐表核验数值；实机OWLAT，未做共享网络跨未见结构；2023方法的四元数独立高斯问题被本论文主动修正；BO目标最优化保证不等于整个场风险最小化 |

| 相似术语/论文 | 应当如何分类 | 缺少的分解证据 |
| --- | --- | --- |
| D04 CME-EPC | 共享/特有特征和跨任务迁移，主P1 | 未独立预测物理G/E/R、未给来源标签与可辨识证明。 |
| D06物理信息补偿 | 总量预测及关节补偿分配，主P1 | 校正控制量不是造成误差的物理源；总量改善不证明归因。 |
| ICA/iVAE潜变量 | 统计潜变量分解，跨领域理论X02–X05 | 还须物理尺度/排列锚定、可逆/单射与辅助变化等条件；低维和不自动满足。 |
| 当前G/E Shapley | 以四态反事实确定几何—弹性交互分摊约定 | 生成器内标签明确，不等于从有限总量观测可唯一反演。 |

### 表5b：联合研究的网络关系、任务协调与消融证据

| 对象 | 一个/多个网络、共享/独立关系 | 总量—分量或任务间关系 | 物理一致性/损失 | 梯度冲突与协调 | 泛化、负迁移和任务权衡证据 | 联合对独立消融能证明什么 | 依据 |
|---|---|---|---|---|---|---|---|
| D24，模型级P3 | 无神经网络；统一POE模型内多组物理参数，在同一数据集同时辨识；“共享特征层”不适用 | 几何、背隙、热变形进入统一运动学映射，得到合成末端位置；不是独立总量头的软加和约束 | 末端观测残差拟合；运动学/关节参数规范和温度膨胀物理式，不是PINN残差损失 | 不涉及多网络梯度冲突算法；不同参数效应可能混淆，规约与干预实验并非全局来源唯一性证明 | 同机未知热激励有验证；KR16/KR30分别标定，非共享权重跨结构；分量真实误差未全面测得，无法据总量改善排除某源归因退化 | §V-A列5种子模型组合，含geometry、geometry+backlash、geometry+thermal及full；证明添加物理项的总量作用，未构成同容量“所有来源分别训练再组合”对照 | PDF p9 §V-A；p10—12表III—VII；p12—13讨论 |
| D25，模型级P3、2026预印本 | 无神经网络；几何/柔顺/热/关节传动虚拟变换组成一个模型，解析梯度Gauss–Newton联合拟合 | 总量由SE(3)变换链计算；子模型参数有物理意义，但joint/compliance作用重叠 | 总位置残差+joint子模型正则；λJ=10^-5选择等价解，不能视作独立来源真值约束 | 非PCGrad式任务冲突研究；§III-D明确跨子模型非唯一，正则处理零空间不等于证明来源唯一 | 同机五折时间CV；总量由102.3降到26.8μm是验证均值；没有跨结构迁移和各源真实误差的负迁移审计 | 表I逐步增加子模型，显示总量改善；不能独立证明联合估计优于各来源单独训练，因为缺少独立来源标签与等容量分训对照 | PDF p6 §III-D；p9表I；p10局部谱；p12局限 |
| D01，P4+P1 | 两个预测器F_P/F_U；先训练点值，再将除最后层外结构/参数用于初始化区间预测器，以较小学习率异步启动；各自损失独立训练；另有ensemble及6个逐维ANFIS | 联合对象是同一总误差的点值和区间，随后校准补偿值；无物理G/E/R分量，也不存在总分来源闭合关系 | 点值MSE；区间捕获宽度+覆盖惩罚；ANFIS学验证集残差；不是物理来源一致性损失 | 作者明确不将两个损失合并成一个全局损失以减少相互影响；未报告梯度余弦/PCGrad等冲突量化，不能称共享骨干多任务反传 | 五个同机任务；表4点值基线与加区间LINE RMSE同为0.030mm，ensemble0.023，最终ANFIS0.012；未证跨结构或来源任务正迁移 | 表4有点值、加区间、加ensemble、加ANFIS四配置；支持流程消融与点值未退化，不是“联合损失优于两个独立损失”——其本来就独立优化 | PDF p4—6 §3.1.1—3.1.3；p13表4 |
| D04，P1 | 模拟域预训练与测量域模型共享架构/迁移参数，前两层冻结；其余层作域适配；不是独立来源预测分支 | 各工况以粗机理数据统一到总位姿误差预测；没有独立G/E输出与总分闭合 | 粗几何/柔顺模型用于造源域数据；微调目标为回归+平衡边际/条件域适配+权重正则，不是物理微分方程残差 | 未核实多任务梯度冲突量化或任务负迁移专门机制；冻结/域适配不等于PCGrad式梯度协调 | 有模拟→实测、少目标标签、多工况对照；同一型号，依赖目标标注和适配；不构成零目标数据跨结构泛化 | 有多方法、噪声及标注比例比较；不能由多工况效果推断来源联合学习优于独立来源训练，因为没有这些任务输出 | PDF p5—6 §2.3/Table3/Eq16；p10—14实验和比例分析 |
| V8/V9实际项目（非外部论文） | V8为超参数控制MLP+质量修正MLP、机械求解与核条件化；V9冻结沿用并增加机械–GP联合推断/按profile混合；不是简单四源独立神经头 | 四源parts严格求和生成total；机械有限转动/二因素Shapley分配；V9混合后仍sum(parts) | V8 pseudoHuber(total−sum真分量)+0.7 pseudoHuber(parts−真分量)；姿态等效mm缩放；硬组合为物理/标签闭合，无单独闭合软惩罚 | 未核实已有梯度冲突量化或等容量独立损失对照；总量与来源的梯度/归因冲突仍应专门审计 | 已有结构/机制/预算分组及真实总位置回放，但真实无分量标签；这些结果不能单独证明联合损失优于独立训练 | 当前可核联合目标与闭合机制；“去掉分量损失”“只训来源”“完全独立训练”等完整公平消融在本分支未核实，不能写已证联合优势 | 主报告表1；V8/training/fit.py:65—72、model.py:205—207；V9/sim/field.py:120—147 |

## 表6：随机误差与不确定性建模文献

### 表6a：机器人直接证据

| 论文 | 随机变量/数据 | 分布或区间方法 | 系统/随机/仪器及空间相关 | 验证结果与适用边界 |
| --- | --- | --- | --- | --- |
| [D01](https://www.sciencedirect.com/science/article/pii/S0736584524000516) | Stäubli TX2-90L；5个轨迹/恒载/铣削任务；20步序列；无载q与qdot共12维，有载再加法兰6维广义力，共18维（§3.1.1 p4）；6维位置差与Euler角差的点值/逐维区间；ANFIS逐维校准补偿值，非SO(3)测地角（Appendix B） | LSTM点预测+上下界网络，覆盖-区间宽度损失、ensemble与ANFIS补偿值校准 | 作者以独立模型/数据方差分解并用ensemble扩区间；验证为逐维PICP/宽度，未独立验证两类真实方差或空间R；无conformal有限样本保证 | LINE完整流程（含ANFIS校准）位置/Euler姿态RMSE 0.012 mm/0.006°，PICP 0.997/0.999（表2—3）；纯ensemble校准前为0.023 mm/0.015°（表4）；区间高覆盖不等于多维联合校准；没有G/E/R真值；运动序列信息多于静态到位接口 |
| [D07](https://link.springer.com/article/10.1007/s44430-026-00017-5) | 4DOF串联机器人合成数据，非实机；4关节角+4关节速度，长度20窗口；XYZ点预测、6个区间端点、校准残差 | LSTM点预测+LSTM区间+ridge/分区线性/ANFIS残差校准及退回门 | 边际区间经验覆盖，不给有限样本覆盖保证；不是6D协方差 | 摘要RMSE改善x +4.7%、z +8.1%、y −2.7%；突变轴欠覆盖；不能宣传全轴改善；纯合成4DOF；误差量级不等于典型工业误差；未实机/6D验证 |
| [D08](https://www.sciencedirect.com/science/article/pii/S1474034626007482) | HSR-JR612与HSR-JR650，两机分别建模；动力学q/qd/qdd；运动学6关节角；关节力矩或原始XYZ位置的分布，非残差误差源 | Bayes-by-Backprop BNN+广义/χ证据下界CLBO架构选择；高斯预测CRPS | 作者声明aleatoric/epistemic；ξ混含传感器噪声和未建模动力学，缺独立分离真值校验 | HSR-JR612仅50样本按8:1:1；表4原始位置RMSE=152.07 mm、PICP=88.67%（p11称99%区间）；非误差残差补偿；表4统计集是否严格仅test未核实；原始坐标回归任务与误差残差不等价；高维协方差只按输出逐维CRPS，不能据此证明联合校准 |
| [D10](https://www.sciencedirect.com/science/article/abs/pii/S0263224125015015) | Elite EC63协作机械臂；关节构型与已测位置误差；XYZ位置误差与CI | 关节空间GPR位置误差及置信区间；核对比；KL散度评估区间 | GP区间；重复场独立性/测量噪声分离/联合覆盖未核实 | 官方摘要补偿后mean absolute positional error<0.05 mm；全文表及样本组织未核实；不能由“误差服从GP”摘要推断现场重复R已被验证；区间是否潜在均值或新观测需核实 |
| [D11](https://arxiv.org/abs/2303.03658) | 2DOF、6DOF OceanWATERS、7DOF Barrett WAM仿真；关节角、名义DH/FK、噪声位姿观测；位姿残差均值/方差与下一采样构型 | 7个独立标量GP拟合名义FK的XYZ+四元数残差，GP-UCB主动选择采样点 | GP潜在函数认知不确定性+噪声；输出相关性主动省略 | 3种仿真臂比较主动与随机/传统标定；不提取未逐格核验数值；§III-A承认7独立GP忽略输出耦合；2025后续修正位姿核几何 |
| [D12](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ) | 7DOF KUKA；动捕与激光跟踪仪对照；关节构型、FK、两种参考仪的末端位置；零偏后验、定位误差分布 | 零偏及传感器配准的Bayesian/MCMC标定，传播参数与误差模型不确定性 | 参数与总残差概率传播；测量链明确，但余项未分物理来源 | 验证集表VIII，激光跟踪post-registration absolute mean=1.509 mm；不能与relative 0.492 mm混淆；仅更新zero-offset；作者估计剩余误差主要无法由零偏后验解释；不是空间R协方差模型 |
| [D24](https://doi.org/10.1109/TASE.2023.3328835) | KUKA KR16与KR30，分别标定；不同热激励；q、方向/背隙状态、4个温度传感器、机器人链几何与TCP测量；多类物理参数、合成位置补偿 | 通用POE机器人模型，联合几何/背隙/热膨胀参数拟合，同一测量序列 | 重复性/测量性能讨论；不学习新重复R场概率 | 摘要平均位置误差：KR16 3.39→0.13 mm，KR30 0.36→0.12 mm；§VI-C未见热激励下固定参考位姿最大热漂移0.38→0.10 mm；物理模型普适表示≠参数跨结构泛化；本项目未采温度，不能直接并入R |
| [D25](https://arxiv.org/abs/2601.16638) | KUKA KR30-3，温度/背隙/负载相关实验；关节角、机器人链、温度、载荷/质量参数及末端测量；几何、柔顺、热、关节传动参数及合成TCP误差 | 每个物理效应作为虚拟关节；解析梯度Gauss-Newton+正则；时间CV/消融/Fisher谱 | 重复性用于解释残余误差，不输出校准后的随机场预测分布 | 5折时间CV表I：几何模型验证mean102.3 μm，完整mean26.8/max97.4 μm；另行去除rolling-mean热漂移后平均重复离差6.26 μm、RP14.52 μm（非直接R真值）；最接近的物理多源模型仍以正则解决G/E-like重叠；单机；余误差含未建模确定项 |
| [D27](https://arxiv.org/abs/2409.10802) | OWLAT NASA采样机械臂实机与仿真；名义FK、相机marker位姿、候选任务空间位姿；采样位姿、修正运动学参数与误差 | S³×R³几何有效Riemannian Matérn核GP-BO选位姿；测地误差目标；QP校准DH | GP认知方差服务采样；非重复R统计分解 | 作者实机与仿真验证；本轮不抄录尚未逐表核验数值；2023方法的四元数独立高斯问题被本论文主动修正；BO目标最优化保证不等于整个场风险最小化 |

### 表6b：概率、随机场与不确定性核心方法

| 方法/论文 | 具体随机变量和模型 | 假设与数据 | 实际结果/检查部分 | 空间/两类不确定性及局限 | 项目用途（分析） |
| --- | --- | --- | --- | --- | --- |
| 概率预测/随机场/不确定性；[X20](https://gaussianprocess.org/gpml/) | 有限支持下的函数联合预测；GP条件分布与核 | 联合高斯条件化、正定核；选择的核/似然合理；超参数未知时需积分或估计 | 教材推导；不提供机器人G/E/R实验；第2章PDF pp.1–12，§2.1–2.4 | 模型正确性不同于分布无关保证；这里只核对第2章 | R同场后验与新场先验的基线 |
| 概率预测/随机场/不确定性；[X21](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf) | 多输出相关与缺测输出；可分离多输出GP | K_task⊗K_input；PSD任务协方差；共享输入核；参数量与数据匹配 | 编译器/学校数据比较独立GP；无噪声完整块设计会出现跨任务迁移抵消；PDF pp.2–4 §2–3；p7 Fig1/Table1 | 相关输出并非总能提高均值；自由任务矩阵需数据 | 6D R与跨构型联合，不能将latent因子命名为物理来源 |
| 概率预测/随机场/不确定性；[X22](https://doi.org/10.1080/10618600.2018.1458625) | 重复实验下均值/异方差与计算；hetGP、重复统计与Woodbury恒等式 | 均值GP+log方差GP；似然等价缩减；给定均值后的观测噪声独立；平滑方差结构 | 摩托车、库存、流行病模拟；重复结构可减少矩阵分解成本；arXiv PDF pp.3–4,9,18,20,23；§2–5 | 噪声本身不是当前跨q相关R；点估计方差未完整积分 | 借鉴重复汇聚，不能照搬独立噪声似然 |
| 概率预测/随机场/不确定性；[X23](https://proceedings.mlr.press/v5/titsias09a.html) | 大数据GP近似；变分诱导点GP | KL最小化与含trace惩罚的ELBO；诱导点能表示主要协方差结构 | §4–5比较精确GP、PP、SPGP；误差/概率评分表现不总同序；PDF pp.3,5,7；§3–5 | 小诱导点数造成偏差；不是无损压缩 | 先精确400点基线，扩大支持才研究近似 |
| 概率预测/随机场/不确定性；[X24](https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf) | 预测分布与模型差异；概率网络独立初始化集成 | 适当评分训练、混合分布方差分解；成员训练有效且差异有代表性 | 回归及分类比较NLL/RMSE与MC dropout，含未知类别实验；PDF pp.2–5；§2与§3.1–3.3 | 不是严格后验采样；所有成员可同样错设 | 低成本认知不确定性基线，单成员方差与均值分散分开 |
| 概率预测/随机场/不确定性；[X25](https://proceedings.neurips.cc/paper/2017/hash/2650d6089a6d640c5e85b2b88265dc2b-Abstract.html) | 两类预测不确定性；输入相关噪声+贝叶斯权重近似 | 后验预测；异方差似然；噪声与权重概率模型恰当 | 深度估计和语义分割任务；不直接涉及机器人来源辨识；PDF pp.2,4,7；方法与实验 | 条件信息改变时两类含义改变；无任意OOD保证 | 定义全方差分解，避免把全部残差称R |
| 概率预测/随机场/不确定性；[X26](https://proceedings.mlr.press/v48/gal16.html) | 低成本模型不确定性近似；MC dropout | 特定变分族与深GP关联；训练目标/先验/dropout参数符合推导 | 回归、分类和强化学习示例；本轮未独立复算指标；PDF pp.2,4；理论与推断；官方摘要实验 | 变分近似及dropout率可导致失校准 | 与集成比较，不把多次前向等同真实随机到位 |
| 概率预测/随机场/不确定性；[X27](https://openreview.net/forum?id=aPOpXlnV1T) | 方差放大使困难点均值梯度减小；β-NLL | 用stop-gradient方差权重调节NLL梯度；选择β存在任务权衡 | 合成、UCI、动力学、生成/深度任务；不是所有损失都有统一最优；arXiv PDF pp.3,5–6；§3–5 | 不提供物理来源识别或覆盖保证；权重改变优化目标 | 检查R方差吞掉G/E残差的风险 |
| 概率预测/随机场/不确定性；[X28](https://proceedings.mlr.press/v206/stirn23a.html) | 加入方差学习不损伤同容量均值基线；faithful均值/方差优化 | 同初始化/随机性下均值及共享干路更新等于SSE；Theorem1；相同均值子网、优化器及随机过程；方差梯度与共享干路隔离 | UCI十折与两项单独消融；共同修改保证均值训练轨迹一致；PDF pp.1–6；Definition1–2, Theorem1, Eq5, §3.1–3.2 | 不是任意架构/优化步骤/真实方差校准定理 | 概率扩展的均值保全基线；对总量/分量分别检查 |
| 概率预测/随机场/不确定性；[X29](https://doi.org/10.1198/016214506000001437) | 概率分布的诚实评价；适当概率评分 | 期望评分在真实分布最优；可积性/概率族；严格适当与适当有别 | 理论推导及示例；并非机器人方法或统一RMSE基准；PDF p7 §4.1及全文公式定向核查 | 评分好不自动保证每个条件分组覆盖 | NLL/CRPS/ES/区间评分基础 |
| 概率预测/随机场/不确定性；[X30](https://doi.org/10.1175/MWR-D-14-00269.1) | 联合预测相关结构评价；变差分数 | 成对差值p阶矩评分，非负权重；有限所需矩；分量尺度可比较 | 模拟与五处风场数据比较；较ES更敏感于相关错设；PDF pp.3,5；Eq3–4和§3 | 不严格适当，无法检测共同偏移；需与边际/ES联合 | R空间依赖专门评分，避免仅逐点PICP |
| 概率预测/随机场/不确定性；[X31](https://proceedings.mlr.press/v202/dutordoir23a.html) | 非高斯过程联合采样；函数分布扩散+双维attention | 学习有限边际、置换对称及条件采样；需要大量函数/场实例；条件采样近似 | §6示范Matérn长度边际化和随机阶跃多峰；图像回归；PDF pp.3–4,6；§3,4,6.1 | 迭代采样成本；对称性不独自保证所有随机过程一致性/校准 | 非高斯R确有证据后再研究，当前非主线 |
| 概率预测/随机场/不确定性；[X32](https://papers.nips.cc/paper_files/paper/2024/hash/c3177be226ee12e34d6ba3b5e6fe6a5b-Abstract-Conference.html) | 单网络元分布能否量化认知不确定性；EDL理论与消融审计 | 部分目标函数总体极限最优元分布不随样本量退化；结论针对所分析目标族，主实验分类；回归扩展在附录 | Theorem5.1与CIFAR样本量/超参数消融显示语义失配；PDF pp.3–6；§3–5及Fig1；回归附录未全读 | 不能外推所有未来EDL；未证明本项目BNN必然失败 | 防止仅凭输出名epistemic/aleatoric认可分解 |
| 概率预测/随机场/不确定性；[X33](https://arxiv.org/abs/2602.16146v2) | 非平稳多输出空间协方差；Deep Neural Coregionalization | 位置相关潜在因子和载荷，DGP/变分MC-dropout；空间结构、变分族与因子规约正确；需大量空间数据 | Table1：95%区间两输出覆盖0.95/0.92，RMSPE0.69/0.81；不能概括全部达到名义覆盖；PDF pp.7,10,17,21,25；Table1已渲染目视核对 | 预印本；模拟数据有模型结构匹配；非机器人迁移证据 | 作为非平稳R备选，而非默认优于当前精确GP |
| 概率预测/随机场/不确定性；[X34](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/) | 多峰条件分布；MDN | 网络预测混合权重/均值/尺度，似然拟合；足够混合成分/样本；正值尺度与权重归一 | 玩具逆映射和两连杆逆运动学多解示例；不是位姿误差分解；原PDF印刷pp7,19（PDF8,20）图2/10/§6渲染核对；抽取乱码已标记 | 混合成分无物理源语义；逐点MDN无空间联合 | 非高斯边际与当前高斯基线对照 |
| 概率预测/随机场/不确定性；[X35](https://doi.org/10.2307/1913643) | 非对称条件损失与分位数；分位数回归 | 加权绝对损失与线性回归分位数渐近性质；原文线性/独立观测条件；神经推广不是原文实验 | 理论奠基；不报告机器人实验；原始PDF首页及印刷p34渲染；官方索引；理论公式公开正文；非全篇精读 | 边际分位数不等于多元联合区域；需处理交叉 | 概率模型错设时的分位数对照 |
| 概率预测/随机场/不确定性；[X36](https://proceedings.mlr.press/v267/titsias25a.html) | 稀疏GP训练欠拟合与噪声偏大；更紧稀疏变分界 | 放松q(f\|u)，优化额外对角参数并解析消去；稀疏后验仍是近似；核/似然选择独立问题 | §5比较精确GP和SGPR；Pol/Bike噪声偏差降低，Elevators原近似已接近精确；PDF pp.2–3,6；Eq13与§5 | 更紧ELBO不代表所有预测/校准必胜 | 近似误差不能误当R噪声；作为规模化后备 |
| 概率预测/随机场/不确定性；[X37](https://arxiv.org/abs/2507.07815v2) | 大规模异方差及方差参数后验；Vecchia+重复充分统计+elliptical slice sampling | 稀疏条件分解、GP先验、后验积分；原噪声模型与整场相关R不同；邻域近似需验证 | 湖温模拟应用规模超过900万；本文未复算其指标；PDF pp.3,8,20；§3与§5.3；arXiv版本历史+作者主页 | 2026修订；作者称待刊，未核实正式期刊DOI；MCMC仍有成本 | 大规模、少重复方差不确定性研究的备选 |

## 表7：跨领域先进方法总表

“潜在价值”列是本调研判断，不能代替机器人实验；完整题录、读取版本与局限逐条保留。

| 方法名称/ID | 所属领域 | 代表论文（完整题录/状态） | 解决的数学问题 | 核心思想 | 理论基础 | 适用条件 | 主要优势/作者验证 | 主要局限 | 对本项目潜在价值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| X01；固定一个参数、优化其余参数，检查剖面似然和置信界；识别平坦方向并指导补充测量。 | 结构与实际可辨识性 | [Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood](https://doi.org/10.1093/bioinformatics/btp358)；Andreas Raue; Clemens Kreutz; Thomas Maiwald; Julie Bachmann; Marcel Schilling; Ursula Klingmüller; Jens Timmer；2009；Bioinformatics 25(15):1923–1929；正式发表 | 有限且部分观测能否分别估计物理参数。 | 固定一个参数、优化其余参数，检查剖面似然和置信界；识别平坦方向并指导补充测量。 | 结构不可辨识与数据不足引起的实际不可辨识应区分；局部曲率置信区间可能掩盖长平坦方向。 | 正确观测/噪声模型、足够可靠的约束优化；有限数值剖面不是任意非线性系统全局唯一性的证明。 | 作者在生物动力学模型展示结构与实际不辨识；公开原文索引显示额外绝对浓度测量可约束原先的自由度。未转用其数值到机器人。 | 原始PDF下载受限；本条只采用出版信息、公开摘要和原文索引片段，不宣称完整读过方法/消融。；P 部分正文/索引/摘要 | [推断] 对各support预算/观测mask分别做秩、条件数及剖面似然；重复次数增加不能消除结构零空间。 |
| X02；线性变换、独立性对比函数及高阶累积量。 | 线性ICA/盲源分离 | [Independent component analysis, A new concept?](https://www.sciencedirect.com/science/article/pii/0165168494900299)；Pierre Comon；1994；Signal Processing 36(3):287–314；正式发表 | 从线性混合观测恢复统计独立源。 | 线性变换、独立性对比函数及高阶累积量。 | 在相应独立非高斯和满列秩条件下只能辨识到尺度与排列；统计独立不赋予物理名称。 | 线性混合、独立源、充分非高斯性、观测维数/混合矩阵足以分离源；不能将任意三个6维向量和自动视作可逆混合。 | 原始论文提出ICA框架和算法；机器人分解实验未报告。 | 全文未能完整下载；不能把源不相关等同独立；G/E共享构型、负载时这些前提通常不自动成立。；P 部分正文/索引/摘要 | [推断] 作为失败条件与等价类的理论对照；不得因输出3个分支或去相关惩罚就认定分离G/E/R。 |
| X03；理论反例与大规模解耦表示实验。 | 无监督解耦不可辨识 | [Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://proceedings.mlr.press/v97/locatello19a.html)；Francesco Locatello; Stefan Bauer; Mario Lucic; Gunnar Rätsch; Sylvain Gelly; Bernhard Schölkopf; Olivier Bachem；2019；ICML; PMLR 97:4114–4124；正式发表 | 仅凭观测分布能否恢复真实潜在因素。 | 理论反例与大规模解耦表示实验。 | 在无额外数据/模型归纳偏置时，存在不同混合潜变量产生相同观测分布，无法唯一选择真实解耦因素。 | 结论针对缺乏监督和额外假设的一般问题；不能外推为所有物理监督/干预问题都不可能。 | 作者比较逾12,000模型、7个数据集；解耦指标、无监督模型选择和下游样本效率并不稳定支持常见主张。 | 主要是合成/视觉因素；并未证明某个机器人误差观测算子不可辨识，需独立分析。；F 全文关键章节/定向核验 | [推断] 总误差闭合、潜变量互不相关或重建好都不足证明G/E物理正确；必须补标签、锚点、结构或干预证据。 |
| X04；区分真实(x,u)与打乱辅助变量的(x,u*)；判别函数按源分量加和。 | 辅助变量非线性ICA | [Nonlinear ICA Using Auxiliary Variables and Generalized Contrastive Learning](https://proceedings.mlr.press/v89/hyvarinen19a.html)；Aapo Hyvärinen; Hiroaki Sasaki; Richard Turner；2019；AISTATS; PMLR 89:859–868；正式发表 | 用环境/时间/类别辅助变量打破非线性ICA的不唯一性。 | 区分真实(x,u)与打乱辅助变量的(x,u*)；判别函数按源分量加和。 | 条件独立和辅助变量充分变化等条件下，恢复分量至逐分量可逆变换/排列；特定指数族情况还需处理线性不确定性。 | 可逆光滑混合；给定u各源条件独立；充分变化/可辨识判别函数；无限样本一致估计的理论极限。 | 作者用合成非线性混合和辅助变量进行源恢复比较；未报告机器人G/E/R精度或跨结构试验。 | 机器人ID本身不保证充分变化；负载改变多个机制、观测为低维和时不能直接满足可逆性。；F 全文关键章节/定向核验 | [推断] 环境设计比套用对比网络更有价值；需验证u改变哪些源分布以及条件独立性。 |
| X05；辅助变量条件化的因子化指数族先验，配合VAE似然学习。 | iVAE/可辨识条件潜变量 | [Variational Autoencoders and Nonlinear ICA: A Unifying Framework](https://proceedings.mlr.press/v108/khemakhem20a.html)；Ilyes Khemakhem; Diederik P. Kingma; Ricardo Pio Monti; Aapo Hyvärinen；2020；AISTATS; PMLR 108:2207–2217；正式发表 | 使非线性潜变量生成模型在明确条件下可辨识。 | 辅助变量条件化的因子化指数族先验，配合VAE似然学习。 | 定理1先识别充分统计量到可逆线性变换；进一步条件缩小至逐分量/排列。nk+1个辅助条件构成自然参数差矩阵满秩，而非nk+1个样本即可学习。 | 生成映射单射；噪声特征函数几乎处处非零；充分统计量独立；辅助变化矩阵满秩；一致估计还需真后验在变分族内及全局最优。 | 合成非平稳数据支持可辨识模型恢复；作者明确指出仅高斯均值变化可保留正交不确定性。机器人误差指标未报告。 | 一般G+E+R求和不是对所有潜变量单射；条件独立未必成立；定理不自动给G/E标签、物理尺度或有限样本保证。；F 全文关键章节/定向核验 | [推断] S级理论审查：逐项验证单射/激励/等价类；iVAE结构只列备选，不能代替物理可观测性。 |
| X06；ILCM从未知干预目标的前后配对观测学习机制，无需训练时显式优化因果图。 | 弱监督因果表示/配对干预 | [Weakly supervised causal representation learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/fa567e2b2c870f8f09a87b6e73370869-Abstract-Conference.html)；Johann Brehmer; Pim de Haan; Phillip Lippe; Taco S. Cohen；2022；NeurIPS 35；正式发表 | 不用完整因果标签如何识别隐因果变量。 | ILCM从未知干预目标的前后配对观测学习机制，无需训练时显式优化因果图。 | 连续实值变量、独立外生噪声、光滑可逆解码及覆盖所有单点完美干预时，识别到适当因果等价类。 | 配对样本非干预变量的外生噪声保持相同；单点随机完美干预与无干预均有支持；不是普通独立重复测量。 | CausalCircuit实验ILCM-E的DCI约0.97、干预识别1.00、SHD0；这些是合成因果因素指标，不是末端位姿误差。 | 离散变量超出定理且实验失败；作者讨论约10潜变量后稳定性下降；真实观测配对条件难保证。；F 全文关键章节/定向核验 | [推断] 可借鉴模拟器source-off配对机制验证，须明确干预和共享随机种子；禁止将自然工况分组直接称干预。 |
| X07；利用多个未知完美干预环境的观测分布辨识隐变量与DAG。 | 非参数因果表示/未知干预 | [Nonparametric Identifiability of Causal Representations from Unknown Interventions](https://papers.neurips.cc/paper_files/paper/2023/hash/97fe251c25b6f99a2a23b330a75b11d4-Abstract-Conference.html)；Julius von Kügelgen; Michel Besserve; Liang Wendong; Luigi Gresele; Armin Kekić; Elias Bareinboim; David M. Blei; Bernhard Schölkopf；2023；NeurIPS 36；正式发表 | 无参数化因果机制和无已知干预目标下的理论极限。 | 利用多个未知完美干预环境的观测分布辨识隐变量与DAG。 | 2变量情形可用观测+每节点一次干预及一般位置条件；一般n需要每节点成对完美干预等条件，识别至图同构和逐分量重参数化。 | 已知潜维数；共享可逆光滑混合；Markov/faithfulness；非干预机制不变；干预非退化且成对结构满足定理。 | 主实验2变量、附录3变量，验证可恢复；没有高维真实工业机器人的实证。 | 组合图/干预搜索昂贵；机器人结构改变可能同时改变混合映射，违反共享机制；理论等价类仍非物理单位标签。；F 全文关键章节/定向核验 | [推断] 研究干预充分性与不可辨识边界；并非凭多机器人域标签即可使用。 |
| X08；由多环境score变化和足够多样的未知多节点干预恢复线性混合的潜因果变量。 | 线性因果表示/多节点干预 | [Linear Causal Representation Learning from Unknown Multi-node Interventions](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ca70528fb11dc8086c6a623da9f3fee6-Abstract-Conference.html)；Burak Varıcı; Emre Acartürk; Karthikeyan Shanmugam; Ali Tajer；2024；NeurIPS 37；正式发表 | 一次改变多个源时能否辨识。 | 由多环境score变化和足够多样的未知多节点干预恢复线性混合的潜因果变量。 | 满秩干预签名与正则性下，硬干预可恢复至尺度/排列；软干预通常只到祖先混合等价类，不能宣称完全分离。 | 满列秩线性混合；足够多样的干预；score可可靠估计；部分算法结果要求加性噪声机制。 | 线性高斯SEM，n=4–8、观测维10/50、100图、每环境10^5样本；表2 MCC约0.87–0.98。 | 正文“全部>0.90”与表2 n=8结果不一致，采用表格范围；本项目8–256支持预算不能据此期待同等效果；非线性求和不满足假设。；F 全文关键章节/定向核验 | [推断] 多工况激励矩阵设计有价值，现成算法当前低预算适配较弱。 |
| X09；SPARTAN以局部稀疏依赖约束动力学参数表示。 | 动力学参数可辨识/局部稀疏注意力 | [Disentangling Dynamical Systems: Causal Representation Learning Meets Local Sparse Attention](https://proceedings.mlr.press/v323/baumgartner26a.html)；Markus W. Baumgartner; Anson Lei; Joe Watson; Ingmar Posner；2026；CLeaR 2026; PMLR 323:119–165；正式发表：CLeaR 2026，PMLR 323；并非仅预印本 | 从轨迹推断耦合系统参数，超越全局稀疏不足。 | SPARTAN以局部稀疏依赖约束动力学参数表示。 | 参数到轨迹单射、光滑忠实依赖、充分Jacobian变化、最稀疏结构等条件下，图条件可使参数识别到排列和逐元素微分同胚。 | 潜维数已知；相关状态依赖提供足够局部稀疏性；图条件对每个参数的子节点父集交集仅含其自身。 | 4种合成动力系统、8个随机种子；重建相近时解耦表现仍明显不同，局部稀疏版本在各域有效。 | 作者明确未验证下游泛化/稳健性；静态到位数据不是动力学轨迹；注意力稀疏不自动等于误差物理因果。；F 全文关键章节/定向核验 | [推断] 关注“由观测依赖结构辨识参数”的理论；需另证静态多构型版本的单射/激励，暂不推荐直接移植Transformer。 |
| X10；负内积时减去某任务梯度在另一任务梯度上的冲突投影，再聚合。 | PCGrad/多任务梯度冲突 | [Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)；Tianhe Yu; Saurabh Kumar; Abhishek Gupta; Sergey Levine; Karol Hausman; Chelsea Finn；2020；NeurIPS 33；正式发表 | 共享参数时不同任务下降方向互相干扰。 | 负内积时减去某任务梯度在另一任务梯度上的冲突投影，再聚合。 | 两任务凸/光滑特例及一步改进条件；随机投影顺序的一般多任务情况不保证每个任务全程改善。 | 梯度可计算；冲突需与尺度/曲率共同分析；不取代损失合理定义与输出约束。 | NYUv2、CIFAR100、CelebA及MetaWorld等实验；消融说明方向与范数均影响收益。 | 逐任务反传和顺序代价；不证明误差来源可辨识，也不证明跨结构泛化。；F 全文关键章节/定向核验 | [推断] 先记录总误差/分量/概率任务梯度夹角，再作为简单基线；需检查优化器实际更新。 |
| X11；在平均梯度邻域内最大化最差任务的一阶改善。 | CAGrad/多目标优化 | [Conflict-Averse Gradient Descent for Multi-task Learning](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html)；Bo Liu; Xingchao Liu; Xiaojie Jin; Peter Stone; Qiang Liu；2021；NeurIPS 34；正式发表 | 兼顾平均目标下降与任务间负迁移。 | 在平均梯度邻域内最大化最差任务的一阶改善。 | 0≤c<1、光滑、适当步长和下界等假设下平均目标收敛至驻点；不是一般非凸全局最优保证。 | 超参数c控制离开平均梯度程度；逐任务梯度准确且损失尺度需合理。 | 监督、半监督、多任务RL和c消融验证折中；未报告机器人误差来源辨识。 | K次梯度和子问题代价；平均驻点不等于每任务最优；不能保证残差物理正确。；F 全文关键章节/定向核验 | [推断] 适合作为固定加权损失的对照，必须同时报告各源、总量及预算分层指标。 |
| X12；将任务的一阶改善视作效用，用Nash议价确定梯度组合。 | Nash-MTL/任务尺度 | [Multi-Task Learning as a Bargaining Game](https://proceedings.mlr.press/v162/navon22a.html)；Aviv Navon; Aviv Shamsian; Idan Achituve; Haggai Maron; Kenji Kawaguchi; Gal Chechik; Ethan Fetaya；2022；ICML; PMLR 162:16428–16446；正式发表 | 损失量纲差异和多目标公平折中。 | 将任务的一阶改善视作效用，用Nash议价确定梯度组合。 | 正效用和适当梯度条件下的Nash解；梯度组合满足GᵀGα=1/α；具有任务效用尺度不变性。 | 非Pareto驻点时梯度独立等假设；数值解和更新频率影响实际行为。 | 表5同一MT10设置10种子：成功率0.91±0.031，代价40.7秒/episode；降低权重更新频率显示速度/性能折中。 | 全任务梯度、子问题开销；特征层梯度近似可能退化；不能把MT10收益外推到位姿误差。；F 全文关键章节/定向核验 | [推断] mm、姿态与概率损失尺度差异值得关注，但先统一物理单位与意义；无辨识性保证。 |
| X13；利用相邻步log-loss变化自适应权重，平衡相对下降率。 | FAMO/高效多任务 | [FAMO: Fast Adaptive Multitask Optimization](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b2fe1ee8d936ac08dd26f2ff58986c8f-Abstract.html)；Bo Liu; Yihao Feng; Peter Stone; Qiang Liu；2023；NeurIPS 36；正式发表 | 避免每步存储/反传每个任务完整梯度。 | 利用相邻步log-loss变化自适应权重，平衡相对下降率。 | 相对任务下降率的近似优化；论文O(1)指相对任务数的反传/梯度存储，不表示所有任务输出计算恒定。 | 损失为正或已知可用下界；权重正则/平滑影响稳定性；连续概率NLL可能为负，不能直接套log。 | NYUv2、QM9、CityScapes、CelebA40任务及RL实验，通常3种子；成本降低且性能有竞争力，非所有任务全面占优。 | 依赖损失变化噪声与正则超参数；不能提供独立源定义。；F 全文关键章节/定向核验 | [推断] 当前任务数不多时优先级低于物理辨识；未来多源/多预算任务数扩大可作效率备选。 |
| X14；对归一化任务梯度矩阵求逆/伪逆得到共同方向；M-ConFIG用动量减少反传。 | ConFIG/物理约束多损失 | [ConFIG: Towards Conflict-free Training of Physics Informed Neural Networks](https://proceedings.iclr.cc/paper_files/paper/2025/hash/94e85561a342de88b559b72c9b29f638-Abstract-Conference.html)；Qiang Liu; Mengyu Chu; Nils Thuerey；2025；ICLR 2025；正式发表ICLR 2025；arXiv初稿2024，2025-03-24修订v3 | PINN中物理残差、初/边界等目标的冲突。 | 对归一化任务梯度矩阵求逆/伪逆得到共同方向；M-ConFIG用动量减少反传。 | 线性方程有精确解时可形成共同正内积方向；附录A.3明确秩不相容时最小二乘不保证无冲突。 | 梯度非零、可行方向及线性系统秩条件；优化器变换后另需检查真实更新。 | Burgers、Schrödinger、Kovasznay、Beltrami和CelebA；M-ConFIG在多任务时可能退化，内存随动量数增长。 | 消除局部冲突不修复混沌问题、物理模型错误或不可辨识；2026后续揭示Adam可破坏原方向无冲突性。；F 全文关键章节/定向核验 | [推断] B级优化器候选，不能代替硬物理闭合；应同读X17/X18并统计实际更新冲突率。 |
| X15；刚体节点、关节边及全局特征；共享消息传递学习动力学、系统辨识和可微规划。 | 图物理模型/结构泛化 | [Graph Networks as Learnable Physics Engines for Inference and Control](https://proceedings.mlr.press/v80/sanchez-gonzalez18a.html)；Alvaro Sanchez-Gonzalez; Nicolas Heess; Jost Tobias Springenberg; Josh Merel; Martin Riedmiller; Raia Hadsell; Peter Battaglia；2018；ICML; PMLR 80:4470–4479；正式发表 | 复用局部交互规律以适应系统参数和对象数量变化。 | 刚体节点、关节边及全局特征；共享消息传递学习动力学、系统辨识和可微规划。 | 图共享/置换结构是归纳偏置；没有任意机器人结构与误差机制OOD一致性定理。 | 图和物理属性足够表达动力学；训练覆盖相关局部机制。 | 7种模拟系统及真实JACO；Swimmer训练链接数3/4/5/6/8/9，测试7及10–15；控制在6–10较好、极短/长结构仍退化。 | 为动力学/控制任务；不是G/E/R分解，未评估空间随机误差/UQ；更复杂结构外推仍有限。；F 全文关键章节/定向核验 | [推断] 学习结构参数化和留结构测试的实验范式；不能把“用了GNN”写成已解决机器人误差跨结构泛化。 |
| X16；异构图结合真实形态对称群的等变消息传递。 | MS-HGNN/机器人形态对称 | [Morphological-Symmetry-Equivariant Heterogeneous Graph Neural Network for Robotic Dynamics Learning](https://proceedings.mlr.press/v283/xie25a.html)；Fengze Xie; Sizhe Wei; Yue Song; Yisong Yue; Lu Gan；2025；L4DC; PMLR 283:1392–1405；正式发表 | 机器人链结构和实际形态对称如何改善动力学学习。 | 异构图结合真实形态对称群的等变消息传递。 | 在指定真实对称群及表示作用下证明网络等变；不是对任意形态变化不变。 | 系统/任务确实满足所施加的C2或K4等对称；输入输出相应变换；环境和负载不能任意破坏对称。 | 真实Mini-Cheetah接触估计、仿真A1地面反力、Solo质心动量；错误S4对称约束的消融退化，说明对称必须正确。 | 不同机器人对应不同任务/训练，不是统一模型留机器人跨结构泛化；串联6轴不具四足重复肢体对称。；F 全文关键章节/定向核验 | [推断] 优先借鉴几何结构表达与错误对称消融；确切MS-HGNN结构对当前串联臂优先级较低。 |
| X17；将优化器建议更新投影至所有任务梯度定义的无冲突锥，并软调整优化器状态。 | GUM/GUA/实际优化更新 | [Gradient-Update Mismatch: Rethinking Conflict-Free Training of Physics-Informed Neural Networks](https://arxiv.org/abs/2609.01558)；Jing Xiao; Xinhai Chen; Qinglin Wang; Menghan Jia; Zhiquan Lai; Dongsheng Li; Jie Liu; Tiejun Li；2026；arXiv预印本；预印本v1，2026-09-01；截至2026-12-02未在原始页面核实正式接收 | 梯度手术方向经过Adam/动量/预条件后为何再次冲突。 | 将优化器建议更新投影至所有任务梯度定义的无冲突锥，并软调整优化器状态。 | 命题1给固定状态仿射变换保持锥的充要条件；命题2是在局部光滑、足够小步长下的一阶安全/最小修改结论，非有限步所有损失严格下降。 | 任务梯度可得；投影度量正定、QP解准确；非负内积可能为零，且有限步存在二阶项。 | 六PDE、5次运行，ConFIG之后M-SGD更新冲突率51.3%–86.3%；同状态且匹配更新范数的消融支持方向作用。 | 仅预印本；主要PDE为2/3损失；大任务数需QP，方向投影和状态调整有额外成本/超参数；未做机器人误差实验。；F 全文关键章节/定向核验 | [推断] A级诊断价值：若研究梯度冲突，应测真实参数更新而非只测输入方向；具体GUA列B级待复现。 |
| X18；用与ConFIG方向逐坐标同号的mask筛选Adam更新并重标定。 | Cautious ConFIG/更新方向 | [Cautious Conflict-Free Inverse Gradient Methods](https://arxiv.org/abs/2610.31855)；Damian Hattler; Qiang Liu; Nils Thuerey；2026；arXiv预印本；预印本v1，2026-10-22；截至2026-12-02未在原始页面核实正式接收 | 低成本缓解优化器导致的方向偏离。 | 用与ConFIG方向逐坐标同号的mask筛选Adam更新并重标定。 | 证明/分析重点是对ConFIG锚方向的夹角改善；正交象限不等于所有任务的无冲突锥，不能将经验高概率写成普遍保证。 | 主要锚方向有效；简化随机模型不含Adam预条件和内部状态；大冲突/小维数/多任务更困难。 | 三PDE各10种子，表1最小MSE均改善；原文说明采样点/训练轮数与原ConFIG不同，不应跨论文直接比绝对数值。 | 仅预印本；无GUA直接对比（作者称同期工作）；摘要“恢复保证”须结合正文“frequently”和简化模型限制审慎解释。；F 全文关键章节/定向核验 | [推断] 低成本备选为C/B级；优先验证实际逐任务内积，不应因三行改动就宣称严格无冲突。 |
| X19；以空间分区one-hot作为辅助变量，拟合条件独立Gaussian潜变量iVAE；潜变量分别kriging再经解码器推回观测；scaled MASHAP解释特征贡献。 | 空间非平稳iVAE/非线性盲源分离 | [Nonlinear blind source separation exploiting spatial nonstationarity](https://doi.org/10.1016/j.ins.2024.120365)；Mika Sipilä; Klaus Nordhausen; Sara Taskinen；2024；Information Sciences 665:120365；正式发表2024-04；本次实际阅读的是项目已有arXiv v2（2023-12-20），不是最终期刊排版PDF | 从非线性混合的多变量空间观测恢复潜在独立场并辅助预测。 | 以空间分区one-hot作为辅助变量，拟合条件独立Gaussian潜变量iVAE；潜变量分别kriging再经解码器推回观测；scaled MASHAP解释特征贡献。 | 援引iVAE的无限数据辨识结果；高斯潜变量方差须随辅助空间分区充分变化，混合可逆光滑；恢复至排列/带符号尺度等价。 | 观察和潜维对应，给定辅助变量源条件独立，混合映射可逆，空间非平稳提供足够自然参数变化。平稳强相关单实现的样本方差差异只提供经验恢复，不自动满足总体辨识定理。 | 6种模拟设置，每次5000位置、3源、1000重复、1–3层混合；GEMAS随机10折，v2表2 iVAE+ordinary kriging RMSE0.4201、cokriging0.4252（clr化学变量单位，不是mm）。 | 已有PDF是v2；真实地化数据没有源真值，仅解释性与预测验证；只研究Gaussian源，错设/异常值待研究；低空间变异平稳设置较差；解混时输入观测x，不能将query总误差偷作预测输入。；F 全文关键章节/定向核验 | [推断] 空间随机场与可辨潜表示的直接桥梁，A级理论/边界阅读、B级待验证方法；当前R平稳同核且位置各轴等方差，不提供本文所需空间方差变化，潜场也不是GE物理标签。SHAP贡献不同于项目基于真实物理机制开关的Shapley标签。 |
| X20；GP条件分布与核 | 概率预测/随机场/不确定性 | [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/)；Carl Edward Rasmussen; Christopher K. I. Williams；2006；MIT Press；正式发表 | 有限支持下的函数联合预测 | GP条件分布与核 | 联合高斯条件化、正定核 | 选择的核/似然合理；超参数未知时需积分或估计 | 教材推导；不提供机器人G/E/R实验 | 模型正确性不同于分布无关保证；这里只核对第2章；F 全文关键章节/定向核验 | R同场后验与新场先验的基线 |
| X21；可分离多输出GP | 概率预测/随机场/不确定性 | [Multi-task Gaussian Process Prediction](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf)；Edwin V. Bonilla; Kian Ming A. Chai; Christopher K. I. Williams；2007；NIPS 20；正式发表 | 多输出相关与缺测输出 | 可分离多输出GP | K_task⊗K_input；PSD任务协方差 | 共享输入核；参数量与数据匹配 | 编译器/学校数据比较独立GP；无噪声完整块设计会出现跨任务迁移抵消 | 相关输出并非总能提高均值；自由任务矩阵需数据；F 全文关键章节/定向核验 | 6D R与跨构型联合，不能将latent因子命名为物理来源 |
| X22；hetGP、重复统计与Woodbury恒等式 | 概率预测/随机场/不确定性 | [Practical Heteroscedastic Gaussian Process Modeling for Large Simulation Experiments](https://doi.org/10.1080/10618600.2018.1458625)；Mickaël Binois; Robert B. Gramacy; Mike Ludkovski；2018；Journal of Computational and Graphical Statistics 27(4):808–821；正式发表 | 重复实验下均值/异方差与计算 | hetGP、重复统计与Woodbury恒等式 | 均值GP+log方差GP；似然等价缩减 | 给定均值后的观测噪声独立；平滑方差结构 | 摩托车、库存、流行病模拟；重复结构可减少矩阵分解成本 | 噪声本身不是当前跨q相关R；点估计方差未完整积分；F 全文关键章节/定向核验 | 借鉴重复汇聚，不能照搬独立噪声似然 |
| X23；变分诱导点GP | 概率预测/随机场/不确定性 | [Variational Learning of Inducing Variables in Sparse Gaussian Processes](https://proceedings.mlr.press/v5/titsias09a.html)；Michalis Titsias；2009；AISTATS; PMLR 5:567–574；正式发表 | 大数据GP近似 | 变分诱导点GP | KL最小化与含trace惩罚的ELBO | 诱导点能表示主要协方差结构 | §4–5比较精确GP、PP、SPGP；误差/概率评分表现不总同序 | 小诱导点数造成偏差；不是无损压缩；F 全文关键章节/定向核验 | 先精确400点基线，扩大支持才研究近似 |
| X24；概率网络独立初始化集成 | 概率预测/随机场/不确定性 | [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf)；Balaji Lakshminarayanan; Alexander Pritzel; Charles Blundell；2017；NIPS 30；正式发表 | 预测分布与模型差异 | 概率网络独立初始化集成 | 适当评分训练、混合分布方差分解 | 成员训练有效且差异有代表性 | 回归及分类比较NLL/RMSE与MC dropout，含未知类别实验 | 不是严格后验采样；所有成员可同样错设；F 全文关键章节/定向核验 | 低成本认知不确定性基线，单成员方差与均值分散分开 |
| X25；输入相关噪声+贝叶斯权重近似 | 概率预测/随机场/不确定性 | [What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?](https://proceedings.neurips.cc/paper/2017/hash/2650d6089a6d640c5e85b2b88265dc2b-Abstract.html)；Alex Kendall; Yarin Gal；2017；NIPS 30；正式发表 | 两类预测不确定性 | 输入相关噪声+贝叶斯权重近似 | 后验预测；异方差似然 | 噪声与权重概率模型恰当 | 深度估计和语义分割任务；不直接涉及机器人来源辨识 | 条件信息改变时两类含义改变；无任意OOD保证；F 全文关键章节/定向核验 | 定义全方差分解，避免把全部残差称R |
| X26；MC dropout | 概率预测/随机场/不确定性 | [Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning](https://proceedings.mlr.press/v48/gal16.html)；Yarin Gal; Zoubin Ghahramani；2016；ICML; PMLR 48:1050–1059；正式发表 | 低成本模型不确定性近似 | MC dropout | 特定变分族与深GP关联 | 训练目标/先验/dropout参数符合推导 | 回归、分类和强化学习示例；本轮未独立复算指标 | 变分近似及dropout率可导致失校准；F 全文关键章节/定向核验 | 与集成比较，不把多次前向等同真实随机到位 |
| X27；β-NLL | 概率预测/随机场/不确定性 | [On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks](https://openreview.net/forum?id=aPOpXlnV1T)；Maximilian Seitzer; Arash Tavakoli; Dimitrije Antić; Georg Martius；2022；ICLR 2022；正式发表 | 方差放大使困难点均值梯度减小 | β-NLL | 用stop-gradient方差权重调节NLL梯度 | 选择β存在任务权衡 | 合成、UCI、动力学、生成/深度任务；不是所有损失都有统一最优 | 不提供物理来源识别或覆盖保证；权重改变优化目标；F 全文关键章节/定向核验 | 检查R方差吞掉G/E残差的风险 |
| X28；faithful均值/方差优化 | 概率预测/随机场/不确定性 | [Faithful Heteroscedastic Regression with Neural Networks](https://proceedings.mlr.press/v206/stirn23a.html)；Andrew Stirn; Hans-Hermann Wessels; Megan Schertzer; Laura Pereira; Neville E. Sanjana; David A. Knowles；2023；AISTATS; PMLR 206:5593–5613；正式发表 | 加入方差学习不损伤同容量均值基线 | faithful均值/方差优化 | 同初始化/随机性下均值及共享干路更新等于SSE；Theorem1 | 相同均值子网、优化器及随机过程；方差梯度与共享干路隔离 | UCI十折与两项单独消融；共同修改保证均值训练轨迹一致 | 不是任意架构/优化步骤/真实方差校准定理；F 全文关键章节/定向核验 | 概率扩展的均值保全基线；对总量/分量分别检查 |
| X29；适当概率评分 | 概率预测/随机场/不确定性 | [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437)；Tilmann Gneiting; Adrian E. Raftery；2007；Journal of the American Statistical Association 102(477):359–378；正式发表 | 概率分布的诚实评价 | 适当概率评分 | 期望评分在真实分布最优 | 可积性/概率族；严格适当与适当有别 | 理论推导及示例；并非机器人方法或统一RMSE基准 | 评分好不自动保证每个条件分组覆盖；F 全文关键章节/定向核验 | NLL/CRPS/ES/区间评分基础 |
| X30；变差分数 | 概率预测/随机场/不确定性 | [Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities](https://doi.org/10.1175/MWR-D-14-00269.1)；Michael Scheuerer; Thomas M. Hamill；2015；Monthly Weather Review 143(4):1321–1334；正式发表 | 联合预测相关结构评价 | 变差分数 | 成对差值p阶矩评分，非负权重 | 有限所需矩；分量尺度可比较 | 模拟与五处风场数据比较；较ES更敏感于相关错设 | 不严格适当，无法检测共同偏移；需与边际/ES联合；F 全文关键章节/定向核验 | R空间依赖专门评分，避免仅逐点PICP |
| X31；函数分布扩散+双维attention | 概率预测/随机场/不确定性 | [Neural Diffusion Processes](https://proceedings.mlr.press/v202/dutordoir23a.html)；Vincent Dutordoir; Alan Saul; Zoubin Ghahramani; Fergus Simpson；2023；ICML; PMLR 202:8990–9012；正式发表 | 非高斯过程联合采样 | 函数分布扩散+双维attention | 学习有限边际、置换对称及条件采样 | 需要大量函数/场实例；条件采样近似 | §6示范Matérn长度边际化和随机阶跃多峰；图像回归 | 迭代采样成本；对称性不独自保证所有随机过程一致性/校准；F 全文关键章节/定向核验 | 非高斯R确有证据后再研究，当前非主线 |
| X32；EDL理论与消融审计 | 概率预测/随机场/不确定性 | [Are Uncertainty Quantification Capabilities of Evidential Deep Learning a Mirage?](https://papers.nips.cc/paper_files/paper/2024/hash/c3177be226ee12e34d6ba3b5e6fe6a5b-Abstract-Conference.html)；Maohao Shen; J. Jon Ryu; Soumya Ghosh; Yuheng Bu; Prasanna Sattigeri; Subhro Das; Gregory W. Wornell；2024；NeurIPS 37；正式发表 | 单网络元分布能否量化认知不确定性 | EDL理论与消融审计 | 部分目标函数总体极限最优元分布不随样本量退化 | 结论针对所分析目标族，主实验分类；回归扩展在附录 | Theorem5.1与CIFAR样本量/超参数消融显示语义失配 | 不能外推所有未来EDL；未证明本项目BNN必然失败；F 全文关键章节/定向核验 | 防止仅凭输出名epistemic/aleatoric认可分解 |
| X33；Deep Neural Coregionalization | 概率预测/随机场/不确定性 | [Uncertainty-Aware Neural Multivariate Geostatistics](https://arxiv.org/abs/2602.16146v2)；Yeseul Jeon; Aaron Scheffler; Rajarshi Guhaniyogi；2026；arXiv v2（未核实期刊接收）；2026-02-20预印本v2 | 非平稳多输出空间协方差 | Deep Neural Coregionalization | 位置相关潜在因子和载荷，DGP/变分MC-dropout | 空间结构、变分族与因子规约正确；需大量空间数据 | Table1：95%区间两输出覆盖0.95/0.92，RMSPE0.69/0.81；不能概括全部达到名义覆盖 | 预印本；模拟数据有模型结构匹配；非机器人迁移证据；F 全文关键章节/定向核验 | 作为非平稳R备选，而非默认优于当前精确GP |
| X34；MDN | 概率预测/随机场/不确定性 | [Mixture Density Networks](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/)；Christopher M. Bishop；1994；Aston University Technical Report NCRG/94/004；机构技术报告 | 多峰条件分布 | MDN | 网络预测混合权重/均值/尺度，似然拟合 | 足够混合成分/样本；正值尺度与权重归一 | 玩具逆映射和两连杆逆运动学多解示例；不是位姿误差分解 | 混合成分无物理源语义；逐点MDN无空间联合；F 全文关键章节/定向核验 | 非高斯边际与当前高斯基线对照 |
| X35；分位数回归 | 概率预测/随机场/不确定性 | [Regression Quantiles](https://doi.org/10.2307/1913643)；Roger Koenker; Gilbert Bassett, Jr.；1978；Econometrica 46(1):33–50；正式发表 | 非对称条件损失与分位数 | 分位数回归 | 加权绝对损失与线性回归分位数渐近性质 | 原文线性/独立观测条件；神经推广不是原文实验 | 理论奠基；不报告机器人实验 | 边际分位数不等于多元联合区域；需处理交叉；P 部分正文/索引/摘要 | 概率模型错设时的分位数对照 |
| X36；更紧稀疏变分界 | 概率预测/随机场/不确定性 | [New Bounds for Sparse Variational Gaussian Processes](https://proceedings.mlr.press/v267/titsias25a.html)；Michalis Titsias；2025；ICML; PMLR 267:59621–59638；正式发表 | 稀疏GP训练欠拟合与噪声偏大 | 更紧稀疏变分界 | 放松q(f\|u)，优化额外对角参数并解析消去 | 稀疏后验仍是近似；核/似然选择独立问题 | §5比较精确GP和SGPR；Pol/Bike噪声偏差降低，Elevators原近似已接近精确 | 更紧ELBO不代表所有预测/校准必胜；F 全文关键章节/定向核验 | 近似误差不能误当R噪声；作为规模化后备 |
| X37；Vecchia+重复充分统计+elliptical slice sampling | 概率预测/随机场/不确定性 | [Vecchia approximated Bayesian heteroskedastic Gaussian processes](https://arxiv.org/abs/2507.07815v2)；Parul V. Patil; Robert B. Gramacy; Cayelan C. Carey; R. Quinn Thomas；2025；arXiv；作者主页列Statistical Science 2026 to appear；2025预印本，2026-02-27 v2；作者称2026待刊 | 大规模异方差及方差参数后验 | Vecchia+重复充分统计+elliptical slice sampling | 稀疏条件分解、GP先验、后验积分 | 原噪声模型与整场相关R不同；邻域近似需验证 | 湖温模拟应用规模超过900万；本文未复算其指标 | 2026修订；作者称待刊，未核实正式期刊DOI；MCMC仍有成本；F 全文关键章节/定向核验 | 大规模、少重复方差不确定性研究的备选 |
| X41；IRM：最小化各域风险，并约束同一分类器在所有训练域的表示上均最优；IRMv1 用梯度惩罚近似 | 域泛化；机制不变性 | [Invariant Risk Minimization](https://arxiv.org/abs/1907.02893)；Martin Arjovsky; Léon Bottou; Ishaan Gulrajani; David Lopez-Paz；2019；arXiv；预印本；未核实正式会议/期刊版本 | 多环境中相关特征变化时寻找稳定预测关系 | IRM：最小化各域风险，并约束同一分类器在所有训练域的表示上均最优；IRMv1 用梯度惩罚近似 | 线性结构模型下，足够多且处于一般位置的环境可约束不变解；IRMv1 是可计算替代而非原约束等价的普适保证 | 训练环境要暴露伪相关变化；存在可用的不变信号；定理限定线性模型、噪声和环境一般位置等条件 | 作者：Colored MNIST 表1，IRM 测试准确率66.9±2.5%，ERM17.1±0.6%，灰度 oracle73.0±0.4%；属于人为相关性反转实验 | 非凸优化/表示坍缩/不充分环境；不能保证未知 G/E/R 机制变化或任意几何外推；人工图像实验不能换算机器人精度；F 全文关键章节/定向核验 | 推断：可用于界定“哪些物理关系应不变”，不应将不同结构的所有表示强行对齐；研究候选 B |
| X42；DomainBed：统一实现、数据划分、超参数预算与模型选择，比较 ERM 和域泛化算法 | 域泛化评价；模型选择 | [In Search of Lost Domain Generalization](https://openreview.net/forum?id=lQdXeXDoWtI)；Ishaan Gulrajani; David Lopez-Paz；2021；ICLR 2021；正式会议论文；本地全文为2020 arXiv v1，最终会议版题录独立核验 | 区分算法收益与模型选择/调参差异 | DomainBed：统一实现、数据划分、超参数预算与模型选择，比较 ERM 和域泛化算法 | 经验性基准研究，不是任意 OOD 理论保证；将模型选择视作完整算法组成 | 相同骨干、训练预算、域划分、选择协议；oracle 测试域选择必须与部署可用信息分开 | 作者（本地v1）：7个数据集、9个当时纳入算法、20组超参数搜索、3次重复；公平调参后 ERM 很强，未见算法平均提升超过1个百分点。最终版算法数量有变化，本报告不混合版本 | 主要图像分类；不能证明所有 DG 无效；最终正式全文因访问挑战未获取，定量描述严格归属于v1；F 全文关键章节/定向核验 | 推断：跨结构留出、源域验证、等预算强 ERM 必须先建立；优先级 S |
| X43；min_theta max_g E_g[loss]，结合更强 L2、早停和组规模修正 | Group DRO；最差组风险 | [Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization](https://arxiv.org/abs/1911.08731)；Shiori Sagawa; Pang Wei Koh; Tatsunori B. Hashimoto; Percy Liang；2020；ICLR 2020；正式会议论文；公开稿首页注明ICLR 2020 | 整体平均好但少数群体表现差 | min_theta max_g E_g[loss]，结合更强 L2、早停和组规模修正 | 给出凸情形随机算法收敛分析；深网中必须控制组内泛化误差 | 训练组标签可得；各组样本足以估计风险；测试变化与已有组或其混合有关 | 作者摘要及实验：两个图像任务及一个自然语言任务，配合正则化的 group DRO 将最差组准确率改善10–40个百分点；不将该区间作统一机器人预期收益 | 小组过拟合；组划分影响结论；已观测组稳健不等于新结构/新误差机制稳健；凸优化保证不等于深网全局保证；F 全文关键章节/定向核验 | 推断：按结构簇/安装/工作区报告最差组风险；可比较组均衡 ERM 与 group DRO，不能按高度相关的每行当独立组 |
| X44；以测试批分类熵最小化更新归一化统计与通道仿射参数 | 测试时适应；无标签域适应 | [Tent: Fully Test-Time Adaptation by Entropy Minimization](https://openreview.net/forum?id=uXl3bZLkr3c)；Dequan Wang; Evan Shelhamer; Shaoteng Liu; Bruno Olshausen; Trevor Darrell；2021；ICLR 2021；正式会议论文 | 测试分布变化时仅利用无标签测试数据调整模型 | 以测试批分类熵最小化更新归一化统计与通道仿射参数 | 经验性方法；低熵预测并不等于正确预测，无任意漂移保证 | 分类任务、可用测试批次、允许测试时修改参数、归一化层可适应；对相关批次和错误高置信预测敏感 | 作者表3：SVHN→MNIST 错误率18.2%→10.0%；反向 MNIST→SVHN 从71.3%恶化到79.8%，明确存在负迁移 | 原方法分类熵不适合直接搬到连续位姿分布；最小化回归分布熵可能压缩方差；改变冻结权重实验协议；F 全文关键章节/定向核验 | 推断：当前仅技术储备 C；先明确是否允许在线更新、有何标签/反馈与失败回滚，再研究针对概率回归的适应 |
| X45；匹配各域逐样本损失梯度的方差；对分类头计算，EMA 稳定方差并 warm-up | 域泛化；梯度统计匹配 | [Fishr: Invariant Gradient Variances for Out-of-Distribution Generalization](https://proceedings.mlr.press/v162/rame22a.html)；Alexandre Ramé; Corentin Dancette; Matthieu Cord；2022；ICML 2022, PMLR 162:18347–18377；正式会议论文 | 环境间损失局部形状不同造成 OOD 退化 | 匹配各域逐样本损失梯度的方差；对分类头计算，EMA 稳定方差并 warm-up | 梯度方差与 Fisher/Hessian 的联系；局部二次近似说明风险相似性的作用，不是任意域外最优保证 | 有多个域标签、足够每域样本；局部近似/模型假设；λ过大可欠拟合 | 作者表4：DomainBed 平均准确率 Fishr70.8%、ERM68.7%，但采用 Test-domain 模型选择（oracle）；不能当无目标域条件收益。PACS 实现训练时间+2.7%、显存+0.2%，配置与硬件见p8 | 图像分类为主；逐样本梯度成本；实验最优选择使用目标域验证需单独标识；统计匹配不证明 G/E 物理不变性；F 全文关键章节/定向核验 | 推断：作为 B 级 DG 消融；应源域验证并按独立安装取样梯度，避免重复行使方差估计虚高置信 |
| X46；利用缺失掩码乘法与 Neumann 逆矩阵级数近似，学习不同缺失模式的预测函数 | 缺失输入；掩码感知预测 | [NeuMiss networks: differentiable programming for supervised learning with missing values](https://proceedings.neurips.cc/paper/2020/hash/42ae1544956fbe6e09242e6cd752444c-Abstract.html)；Marine Le Morvan; Julie Josse; Thomas Moreau; Erwan Scornet; Gaël Varoquaux；2020；NeurIPS 2020；正式会议论文 | 输入维度缺失时避免为每种模式独立训练；直接预测而非必须恢复每个缺失值 | 利用缺失掩码乘法与 Neumann 逆矩阵级数近似，学习不同缺失模式的预测函数 | 线性响应/高斯协变量情形可推导 Bayes 预测器；谱半径条件下 Neumann 近似收敛；讨论 MAR 与自掩码 MNAR | 所证模型具有高斯/线性等结构；缺失模式需要训练支持；MNAR 讨论不等于一般 MNAR 可辨识 | 作者实验：n=100000、d=10时 NeuMiss 接近 Bayes R²（差距<1%）；更高维/小样本设置可过拟合；自掩码MNAR有实验 | 不识别任意缺失机制；训练测试缺失机制变化可破坏预测；准确预测并不证明完整输入重建正确；F 全文关键章节/定向核验 | 推断：输入可见性掩码与支持预算应分开编码/评价；当前网络输入定义不修改，只作为后续缺失信息方法依据 |
| X47；分析不同缺失机制下 Bayes 预测器变化；NeuMISE 对缺失坐标迭代填补并保留已观测坐标 | 缺失机制偏移；NeuMISE | [Robust prediction under missingness shifts](https://arxiv.org/abs/2406.16484)；Patrick Rockenschaub; Zhicong Xian; Alireza Zamanian; Marta Piperno; Octavia-Andreea Ciora; Elisabeth Pachl; Narges Ahmidi；2024；arXiv；预印本；未核实正式接收；不能将匿名under-review稿当ICLR发表 | 训练/部署缺失率或缺失机制不同 | 分析不同缺失机制下 Bayes 预测器变化；NeuMISE 对缺失坐标迭代填补并保留已观测坐标 | 完整数据联合分布固定时，源/目标均可忽略的缺失变化可保持按模式条件 Bayes 预测器不变；非可忽略改变可能造成预测器变化 | 必须区分完整数据分布变化与掩码机制变化；MNAR无普适保证；缺失模式支持/正性仍重要 | 作者：100000训练、10000验证、10000测试、10次重复；部分“缺失变少”情境 NeuMiss 退化，NeuMISE 更稳健；半合成 LBIDD 多方法相近，不存在全面领先 | 预印本；多为模拟/半合成；Y依赖缺失时原域捷径会跨域失效；不解决一般 MNAR识别；F 全文关键章节/定向核验 | 推断：预算档位改变与元数据缺失机制改变应分别设实验；评估“信息更多反而更差”及掩码捷径，A |
| X48；置换不变 context 聚合并按 query 输出条件高斯均值/方差；标准 CNP 使用各 query 条件因子的乘积 | 有限上下文；神经过程 | [Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html)；Marta Garnelo; Dan Rosenbaum; Chris J. Maddison; Tiago Ramalho; David Saxton; Murray Shanahan; Yee Whye Teh; Danilo J. Rezende; S. M. Ali Eslami；2018；ICML 2018, PMLR 80；正式会议论文 | 有限支持观测下快速产生预测，无需为新任务梯度更新 | 置换不变 context 聚合并按 query 输出条件高斯均值/方差；标准 CNP 使用各 query 条件因子的乘积 | 集合函数与条件密度学习；作者明确不保证对应某个连贯先验随机过程的精确贝叶斯后验 | 元训练任务分布代表测试任务；原 CNP decoder 按query条件独立；通常高斯边缘 | 作者：回归、图像补全等支持集条件化实验；复杂度 O(n_context+n_query)；本次不摘取未核实图中精度数值 | 仅有各点方差无法表达同一次场实现跨 q 联合协方差；边缘概率可靠性仍需校准；任务外结构无保证；F 全文关键章节/定向核验 | 推断：固定权重支持条件化是重要基线 A；与 R 同场插值目标兼容，但若要完整随机场还需显式联合结构 |
| X49；离线学习 history→下一设计的策略，以序贯对比估计优化总期望信息增益(EIG) | 最优实验设计；有限预算 | [Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design](https://proceedings.mlr.press/v139/foster21a.html)；Adam Foster; Desi R. Ivanova; Ilyas Malik; Tom Rainforth；2021；ICML 2021, PMLR 139；正式会议论文 | 在线逐次求解贝叶斯实验设计成本高 | 离线学习 history→下一设计的策略，以序贯对比估计优化总期望信息增益(EIG) | sPCE 是总 EIG 下界，在相应假设下随对比样本数 L 收敛，偏差 O(1/L) | 可模拟生成模型和先验、可评估似然/合适梯度估计；设计/目标参数明确；先验或模型错配有风险 | 作者时间折扣20问实验：DAD 部署0.0901秒、Badapted25.2679秒；EIG界分别5.021–5.123和4.454–4.536；不是机器人数据 | 离线训练有成本；信息增益依赖模型，未必等于误差预测收益；零信息方向不能靠优化凭空辨识；F 全文关键章节/定向核验 | 推断：优先研究物理参数 Fisher/敏感度与EIG，区分更多构型、更多负载、更多独立重复的价值；冻结预算基准之后再比较主动采样 |
| X50；间歇后验推断与策略微调，按当前后验优化剩余实验 EIG | 半摊销主动设计；少量在线优化 | [Step-DAD: Semi-Amortized Policy-Based Bayesian Experimental Design](https://proceedings.mlr.press/v267/hedman25a.html)；Marcel Hedman; Desi R. Ivanova; Cong Guan; Tom Rainforth；2025；ICML 2025, PMLR 267:22904–22923；正式会议论文 | 纯离线策略面对异常实验轨迹/训练不足可能效率差 | 间歇后验推断与策略微调，按当前后验优化剩余实验 EIG | 总 EIG 的按历史分解（命题3.1）支持部署期间针对剩余预算再优化 | 可用后验推断/生成模型；允许在线计算与策略变化；计算预算和观测预算均需计入 | 作者源定位实验：10000步预训练+2500步微调在τ>3时可匹配/超过50000步DAD，约5倍更少训练步；局部结果非普适保证 | 部署微调增加时延；后验推断有误差；未解决结构模型整体错设；不适合直接替代冻结支持序列实验；F 全文关键章节/定向核验 | 推断：B级后续主动观测储备；先证明固定支持下可辨识与校准，再比较在线观测效率 |
| X51；用目标/校准协变量密度比加权分数分布，并给待测样本的无限分数权重 | 加权共形；协变量偏移 | [Conformal Prediction Under Covariate Shift](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)；Ryan J. Tibshirani; Rina Foygel Barber; Emmanuel J. Candès; Aaditya Ramdas；2019；NeurIPS 2019；正式会议论文 | 测试输入分布不同导致普通共形覆盖失效 | 用目标/校准协变量密度比加权分数分布，并给待测样本的无限分数权重 | 已知正确密度比与 P_target(Y\|X)=P_cal(Y\|X) 条件下加权交换性提供有限样本边缘覆盖 | 纯协变量偏移、绝对连续性、已知/正确密度比；估计权重需要额外误差分析；基础训练与校准分离 | 作者 Airfoil N=1503、5000次实验、目标90%：普通共形无偏移90.2%、有偏移82.2%，oracle加权90.8% | 不保证条件机制漂移、结构外支持域、每个输入点的条件覆盖；极端权重使区间变宽/无穷；F 全文关键章节/定向核验 | 推断：当前结构OOD可能同时改变P(Y\|X)，不可直接宣称加权CP有效；可作为受控 covariate-shift 专项基线 |
| X52；按新近度等权重校准，并控制非对称拟合/非交换性造成的覆盖损失 | 非交换共形；漂移覆盖误差 | [Conformal prediction beyond exchangeability](https://doi.org/10.1214/23-AOS2276)；Rina Foygel Barber; Emmanuel J. Candès; Aaditya Ramdas; Ryan J. Tibshirani；2023；The Annals of Statistics 51(2):816–845；正式期刊论文 | 相关或漂移数据不满足经典交换性 | 按新近度等权重校准，并控制非对称拟合/非交换性造成的覆盖损失 | 定理2：覆盖≥1−α−Σ_i w̃_i TV(R(Z),R(Z^swap_i))；TV项量化偏离交换性的代价 | 仍需界定可控的分布差异；权重/拟合构造满足论文规则；未知TV并不会自动可估 | 作者仿真表1：90%目标下，变化点 CP+LS .835、NexCP+WLS .906；平滑漂移 .838与.907；200次平均 | 不是任意漂移仍精确90%的保证；相关空间场的TV界可能松/未知；需同时考虑区间宽度；F 全文关键章节/定向核验 | 推断：使用“覆盖差额与偏移量有关”的严谨表达；空间相关与安装异质性分别建模，不能仅加权掩盖假设缺口 |
| X53；按组拆分训练/校准，先对组等权、再对组内观测等权构造 HCP；HCP² 进一步控制条件误覆盖二阶矩 | 分组共形；层级抽样；HCP/HCP² | [Distribution-free inference with hierarchical data](https://doi.org/10.1145/3786352)；Yonghoon Lee; Rina Foygel Barber; Rebecca Willett；2026；ACM Journal of Data Science（online 2026-03-19）；正式在线发表2026；全文阅读版本为作者2025-08-02 v4，初稿2023 | 同一对象的重复测量不能当普通 i.i.d. 行校准 | 按组拆分训练/校准，先对组等权、再对组内观测等权构造 HCP；HCP² 进一步控制条件误覆盖二阶矩 | 组交换性和组内交换性下 HCP 新组边缘覆盖≥1−α；有限组数给离散粒度；HCP²需特定重复观测结构，控制E[条件误覆盖²]而非逐输入条件覆盖 | 完整独立组数量比总行数关键；固定网格空间相关数据不自动满足其组内交换性。Remark1允许等组规模、对称分数构造下使用测试组少量观测，不能声称完全不能用support | 作者含仿真、真实数据及 Lorenz96重复动力系统实验；模型更难预测时 HCP² 区间明显变宽，体现更强控制代价；不把特定仿真宽度换算本项目 | 组大小/支持采样改变需重新审查交换性；HCP²重复条件独立假设与同场跨q相关不相同；正式在线最终版内容未逐字比对；F 全文关键章节/定向核验 | 推断：S级阅读，定义独立校准单位首要参考。按安装或更高结构簇聚合分数可借鉴，但需要证明/检验相应部署抽样假设 |
| X54；用有效影响函数、交叉拟合、协变量/缺失概率/条件分布估计，选择可迁移来源以构造目标域区间 | 多数据域迁移；缺失结局；半参数共形 | [Multi-Source Conformal Inference Under Distribution Shift](https://proceedings.mlr.press/v235/liu24ag.html)；Yi Liu; Alexander W. Levis; Sharon-Lise Normand; Larry Han；2024；ICML 2024, PMLR 235:31344–31382；正式会议论文 | 多个医院数据源条件异质、目标域结局不全时高效区间推断 | 用有效影响函数、交叉拟合、协变量/缺失概率/条件分布估计，选择可迁移来源以构造目标域区间 | CCOD（给定X结局与站点无关）及MAR/正性下，覆盖误差 O_p(n^-1/2+ nuisance误差乘积)；是渐近保证；放松到部分来源可迁移需选择规则条件 | 样本为独立受试者；缺失的是 Y 不是任意 X；MAR、重叠性、至少一部分可迁移条件分布及足够 nuisance收敛速度 | 作者：多站点合成协变量/结局漂移实验及美国儿科住院时长案例；本次未摘取图中未核实精确数值 | multi-source 指医院/数据来源，不是 G/E/R 因果误差分量；不保证任意条件漂移或有限样本精确覆盖；来源选择错误有风险；F 全文关键章节/定向核验 | 推断：B级多机器人带部分目标观测的校准储备；不应作为物理误差分解论文计入 P3/P5 |
| X55；选择λ使 n/(n+1)Rhat_n(λ)+B/(n+1)≤α，控制新样本期望有界损失 | 统计风险控制；可信决策 | [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf)；Anastasios N. Angelopoulos; Stephen Bates; Adam Fisch; Lihua Lei; Tal Schuster；2024；ICLR 2024；正式会议论文 | 区间覆盖之外还需控制漏检、错误占比等任务风险 | 选择λ使 n/(n+1)Rhat_n(λ)+B/(n+1)≤α，控制新样本期望有界损失 | 在交换性、L_i(λ)单调非增/右连续、上界B、安全最大λ等条件下 E[L_new(λhat)]≤α；近紧界 O(1/n) | 必须定义符合条件的有界风险及参数方向；校准单位可交换；期望风险与高概率条件风险不同 | 作者含图像分割、多标签分类等；理论给明确样本有限的期望风险保证；非单调反例可使风险达到B | 不能直接对任意拒绝预测策略套公式；平均风险控制不保证每个安装/结构风险；风险/区间越保守可能不可用；F 全文关键章节/定向核验 | 推断：A/S级将位姿超差风险、请求补充测量规则形式化；先固定损失和统计单位再做校准 |
| X56；通过已到达标签的误覆盖反馈调整α_t；聚合多学习率专家以跟踪漂移 | 在线校准；自适应共形；DtACI | [Conformal Inference for Online Prediction with Arbitrary Distribution Shifts](https://jmlr.org/papers/v25/22-1218.html)；Isaac Gibbs; Emmanuel J. Candès；2024；Journal of Machine Learning Research 25(162):1–36；正式期刊论文 | 漂移速度未知时固定步长ACI调整不足或过振 | 通过已到达标签的误覆盖反馈调整α_t；聚合多学习率专家以跟踪漂移 | 动态/区间遗憾界取决于比较序列变化量；目标是在线覆盖频率/分位损失表现，不是每步条件覆盖 | 预测后获得真实反馈；顺序协议成立；允许更新阈值；对无标签静态zero-shot不适用 | 作者：合成平稳/突变实验，平稳场景某些竞争方法略优，非平稳时 DtACI 可调整步长；股票波动/COVID真实时序实验 | 标题 arbitrary 不代表任意时刻条件覆盖；只靠测试输入不能在线修正误覆盖；宽度仍有代价；F 全文关键章节/定向核验 | 推断：B级长期在线部署储备；当前有限支持预算中标签取得成本必须计入，不能将query真值偷偷回流 |
| X57；y=H y_bottom，投影/MinT/WLS协调到线性一致子空间，再做分量区间或联合椭球共形 | 输出线性一致性；协调预测；联合区间 | [Conformal Prediction for Hierarchical Data](https://arxiv.org/abs/2411.13479)；Guillaume Principato; Gilles Stoltz; Yvenn Amara-Ouali; Yannig Goude; Bachir Hamrouche; Jean-Michel Poggi；2026；Transactions on Machine Learning Research, May 2026；正式期刊论文2026；初稿2024，已读v4 2026-05-27首页注明TMLR | 预测输出有求和关系时利用约束减少区间体积 | y=H y_bottom，投影/MinT/WLS协调到线性一致子空间，再做分量区间或联合椭球共形 | 投影PH=H；i.i.d.校准下覆盖；更小联合体积可证明；分量效率比较需椭圆分布/有限二阶矩等条件；oracle协方差MinT有最优性 | 数据拆分让投影估计与校准独立；已知精确线性约束；有限样本协方差估计可能不稳 | 作者最终版合成实验：6种层级、16–1801节点；WLS 总区间长度相对直接法减15–65%；MinT在最大两个层级可劣于直接法，真实数据实验未见 | hierarchical这里是输出求和层级，不是独立安装的分组采样；一致性不证明物理分解正确；已硬闭合的输出无需重复投影；F 全文关键章节/定向核验 | 推断：A/B级总误差与G/E/R联合置信集约束；须在同一左平凡化chart中审查线性闭合，不能把Cartesian加法和SE(3)混同 |
| X58；比较算法A与参考A*，用稳定性裕量β补偿期望风险；讨论bootstrap估计β | 非单调风险控制；算法稳定性 | [Conformal risk control for non-monotonic losses](https://doi.org/10.1098/rsta.2025.0068)；Anastasios N. Angelopoulos；2026；Philosophical Transactions of the Royal Society A 384(2327):20250068；正式在线2026-08-27；本地全文为2026-02作者预印本；正式题录和定理公开页面核对 | 阈值/多个超参数下风险不单调，经典CRC不适用 | 比较算法A与参考A*，用稳定性裕量β补偿期望风险；讨论bootstrap估计β | 交换性、对称性及满足所定义稳定性界时，参考风险≤α−β可推出目标算法期望风险≤α | 关键是稳定性界真实有效；经验bootstrap估计β尚缺一般有限样本证明 | 作者：ImageNet选择分类、肿瘤分割FDR/IoU、COMPAS分组风险案例；论文将bootstrap理论证明列为未来工作 | 经验bootstrap版不能自动称分布无关严格保证；与LTT高概率风险目标不同；不能跨任意分布偏移；F 全文关键章节/定向核验 | 推断：B级复杂拒绝/补测决策候选；应优先能满足单调条件的简洁CRC，再考虑非单调扩展 |
| X59；使用新组o条观测局部适配，随机 donor 组规模与对称切分，使校准/新组角色可交换；按组加权共形 | 新组少量支持；组规模不匹配；GHCP | [Generalized Hierarchical Conformal Prediction](https://arxiv.org/abs/2608.15500)；Soham Mallick; Eric Tchetgen Tchetgen; Edgar Dobriban; Yonghoon Lee；2026；arXiv；预印本2026-08-16 v1；未核实正式接收 | 新安装支持样本少于训练安装，直接池化/标准分组规则不能照搬 | 使用新组o条观测局部适配，随机 donor 组规模与对称切分，使校准/新组角色可交换；按组加权共形 | 定理2.1在A1组特征/生成律交换、A2参考组样本数可交换且对生成律无信息、A3条件组内i.i.d.与跨组独立下有限样本新组边缘覆盖 | 组大小非信息性；条件组内i.i.d.比HCP组内交换性更强；同一固定q网格的空间相关R不自动满足。目标结构簇OOD也可能破坏组交换性 | 作者表4：K=20,N=21,α=.1,o=20时加权GHCP宽13.57、非加权26.68，覆盖.893(.010)/.892(.010)；1000次ACS实验中少量新组观测可缩短区间；均非机器人 | 预印本；理论不直接覆盖空间随机场/主动选择q/结构OOD；近似条件不能当已证明；n=3重复不等于大量独立组；F 全文关键章节/定向核验 | 推断：A级最新理论阅读但本项目直接应用B；值得研究“同场支持条件化后按独立安装校准”的专门构造，先证明对称性与交换性 |

## 表8：可辨识性研究专题

| 层次/检验 | 数学对象与必要说明 | 可借鉴依据 | 当前项目的研究动作（待验证，不改代码） |
|---|---|---|---|
| 结构可辨识性 | 明确观测算子与等价类后，理想无噪声充分观测是否唯一确定参数；局部满秩不等于全局唯一 | X01、X05 | 对每个mask/预算、每种几何建立观测算子；明列坐标、基座、零位和未知分量的gauge |
| 统计可辨识性 | 对允许参数族，若所有可用条件下观测分布相同，是否仅相差允许等价变换；随机噪声可具有自身可辨识参数 | X02–X09 | 分开辨识G/E均值、R协方差/分布参数；为物理名称和单位规定锚点 |
| 实际可估计性 | 有限支持点、重复数、噪声水平下是否能稳定恢复；方差、病态条件数和先验依赖会恶化 | X01；X08的10^5样本/环境与本项目低预算差异 | 分预算报告Fisher/Gram谱、剖面似然、区间宽度、多初始化恢复和误分配矩阵 |
| 物理归因正确性 | 唯一数值分解还可能对应错误机制；需独立标签、校准参数或受控干预 | X03、X06、X07 | 在合成标签上验证分量；真实只见总量时只能证实总量/干预响应，不能宣布真实各源标签正确 |
| 预测可辨识 vs 参数可辨识 | 不同参数可产生相同观测与当前查询预测，但在未激励构型分歧；须明确关心的函数而非一律要求全部参数唯一 | X01、X05（一般辨识理论启发） | 区分“参数不唯一但目标函数唯一”和“分解也不唯一”，报告可辨识组合/范围 |
| 线性ICA | 满列秩线性混合、独立非高斯源，只到尺度/排列；源向量总和通常观测维不足 | X02 | C级直接架构，A级反例/边界参照；不能用去相关损失替代物理依据 |
| 非线性ICA / iVAE | 可逆/单射混合、条件独立、辅助分布充分变化；定理中的辅助条件数量不是样本复杂度 | X04、X05 | S级条件检查；单个机器人ID或负载ID不等于充分辅助信息，需观测/激励论证 |
| 因果表示 | 未干预机制不变、可逆混合、干预类型和覆盖满足各自定理；真实随机重复不等于保持外生噪声的配对干预 | X06–X08 | A级受控机制实验；不将普通预测任务包装成因果发现 |
| 局部稀疏参数识别 | 存在参数到观测的单射及足够变化，局部依赖图能区分每个参数 | X09 | 理论A级、直接网络B/C级；须证明静态多构型对应条件，不能引用轨迹定理充当证明 |

为给审查提供可操作表达，以下公式是本调研对项目的数学化，不是声称原文已证明机器人 G/E/R 可辨识。

$$O=Mh_{T_0}\!\left(g(\theta_G,\theta_E;x)+e(\theta_G,\theta_E;x)+R\right)+\epsilon_m,\qquad J=\frac{\partial\mathbb E[O\mid\theta,\mathcal I]}{\partial\theta}.$$

| 符号/条件 | 定义或结论 | 对实验的含义 |
|---|---|---|
| x、M | x含机械正向模型所需条件；隐藏量不属可用信息，须推断。h将左图转为实际TCP位置/姿态观测，M再选择可见维度；仅位置不是直接选ρ前三维 | mask不同意味着不同观测算子；G/E共依赖几何与柔顺参数；非线性时E[h(Y)]一般不等于h(E[Y]) |
| J及gauge | J是均值对待估参数的局部导数；需先消除已知坐标/参数冗余，才能谈满列秩；非零最小奇异值仍仅局部条件 | 对V8“安装偏航并入J1有效偏置”的固定规范要保留，不能重新混入不可区分自由度 |
| 自由残差不唯一性 | 对任意允许函数h，G′=G+h、E′=E−h可保持总和；若μ_R也任意灵活，更可吸收两者 | 仅总量拟合和和约束不足；要约束函数族/施加独立标签或响应锚点，并研究错误约束的偏差 |
| 随机重复的作用 | 独立新重复能提高均值/协方差精度；在重复位置相同且响应算子相同时不会增加机械参数的结构秩 | 区分“增重复”和“增构型/负载激励”；相同预算不等于相同信息量 |
| G/E激励 | 负载变化可提供额外识别激励，但底层几何参数固定不代表Shapley G标签不随载荷变化；同q/k负载差分消R后仍须按几何—弹性交互联合解释 | 不能把相关性自动称排除限制或因果干预，需用模拟机制开关与真实受控测量检验 |
| 先验与辨识 | 正则化可选择唯一数值解，但这可能是先验选择而非数据辨识 | 做先验敏感性、自由残差容量敏感性与反例构造；区间不能虚假收缩 |

$$p_\theta(Y_{obs}\mid X,M)=p_{\theta'}(Y_{obs}\mid X,M)\ \forall (X,M)\in\mathcal D\quad\Longrightarrow\quad \theta\sim\theta'.$$

| 上式解释 | 需明确的边界 |
|---|---|
| θ~θ′ | 预先允许的等价类，如坐标规范、排列或尺度；物理分量输出要求的等价类比潜变量恢复通常更窄 |
| 𝒟 | 实际可用激励条件的支持集；不能用理论上不可取得的完整观测代替现场信息预算 |
| 数据需求 | 一般不存在“几次重复/多少支持点对所有方法均够”的固定答案；还依赖函数族维数、激励谱、噪声和目标精度 |

### 表8b：多任务和结构化学习：与辨识/物理一致性的兼容边界

| 项目 | 结论/证据 | 推荐验证 |
|---|---|---|
| 总量闭合 | 加性切空间中总量=分量和可硬满足；闭合仅消除代数不一致，不消除G↔E自由度 | 保留独立的总量误差和分量误差指标；评估总量相近但分量不同的解 |
| 标签/任务冲突 | 合成源标签、真实仅总量标签、概率损失可能约束不同对象；先统一“条件均值/单次观测/分量定义”，否则优化算法掩盖目标冲突 | 检查V8 NPZ均值标签与CSV单次unknown的差异，再讨论梯度算法 |
| 固定权重 vs 自适应 | PCGrad/CAGrad/Nash/FAMO解决优化折中，不能制造观测信息或赋予物理含义（X10–X13） | 与固定权重、独立训练对照；同数据、同算力、相同搜索预算，报告所有任务胜负 |
| 损失量纲 | 位置mm、旋转rad及NLL数值不同；Nash尺度不变性并不免除目标定义，FAMO的log损失要求正值（X12–X13） | 明确姿态换算长度仅为训练尺度，不混写物理姿态误差；NLL可能负值时先审查理论 |
| ConFIG可行性 | A d=1可能秩不相容；伪逆最小二乘不等于总存在正内积方向（X14附录A.3） | 记录秩与每个任务的内积，报告无可行共同严格下降方向的频率 |
| 实际更新 | g_iᵀa≥0不能推出g_iᵀu≥0，u是Adam等实际建议更新；动量/坐标缩放会改变方向（X17） | 同时记录raw梯度、聚合方向、优化器建议与应用更新的冲突率，而非只测聚合方向 |
| 2026方法差异 | GUA把u投影至所有任务半空间交集；Cautious ConFIG仅向锚方向象限筛选。后者经验改善不是普遍逐任务保证（X17/X18） | 保持真实证据等级；GUA代价/状态超参数与mask方法的低成本分别报告 |
| 有限步边界 | g_iᵀd=0只消除一阶升高，有限步仍可能有二阶损失增加；局部几何保证不等于全局最优/泛化（X17命题2） | 记录实际一步和最终任务损失，不将“无冲突”写成所有任务单调下降 |
| 共享适宜性 | 多任务共享是否有益依赖物理机制和数据；梯度负内积只是局部信号 | 分支独立/共享、软/硬物理约束、各源容量的消融；比较分量负迁移而非单总量 |

$$\mathcal C=\{d:G^\top d\geq0\},\quad G=[\nabla L_1,\ldots,\nabla L_K],\qquad
p=\arg\min_{d\in\mathcal C}\tfrac12(d-u)^\top W(d-u),\quad W\succ0.$$

上述投影式对应X17的核心思想；它不会解决G/E/R标签歧义，且零更新总可满足非负约束，因此“可行”本身不保证有有效学习进展。

### 表8c：几何结构泛化与因果机制：不能混成一个域变量

| 变化轴 | 文献支持到何处 | 项目所需区别 |
|---|---|---|
| 几何数值变化 | X15共享局部消息传递在系统参数变动下有实证；无任意域保证 | 固定拓扑、改变连杆/轴线/安装与不同误差谱分别留出 |
| 拓扑/自由度变化 | X15不同Swimmer连杆数量外推有退化；不是静态精度任务证据 | 现有项目若全部6轴，应称几何结构参数变化；不能未经实验称可变自由度泛化 |
| 对称变换 | X16正确形态对称可提高学习，错误S4等变约束的消融反而差 | 串联臂不自动有四足对称；安装/载荷/非对称误差可能破坏名义对称 |
| 误差机制变化 | CRL常假设非干预机制和混合映射不变（X06–X08） | 机器人几何变化可能改变观测映射，未知R谱变化改变统计机制；应做正交因子留出/交叉测试 |
| target support | V8/V9支持集推断属于有目标域观测适应，不是纯零样本跨域预测 | 分别标出support budget=0是否存在和8–256档；query标签不能参与适应 |
| 因果解释 | 有干预设计及可验证假设才可谈机制；域不变预测特征也可能是捷径 | 必须检查机器人ID/几何签名/负载ID捷径和受控源开关响应 |
| 有害强约束 | 错误物理模型/对称群可减小方差同时增加偏差；残差过自由又可毁分解 | 研究物理模型失配—残差自由度—分量可信度的折中，而非无条件加强物理约束 |

| 层次 | 数学检查 | 对本项目的含义 |
|---|---|---|
| 结构/全局 | $p_\theta(O)=p_{\theta'}(O)$是否蕴含规约后的$\theta=\theta'$ | 必须先消基座、工具、零偏等规范自由度；若仍有等效类则报告可辨组合 |
| 统计 | 分布模型及干预环境是否足以区分参数/潜变量，允许怎样的置换/单调变换 | 非线性ICA恢复到可逆逐分量变换仍不赋予G/E物理单位与名称 |
| 局部 | $H=\partial E[O\mid\theta]/\partial\theta$的列秩；加入掩码/观测选择矩阵后重新计算 | 对p个自由参数、每条d_obs个标量观测，$bd_{obs}\ge p$仅为必要计数条件；不能保证激励方向独立 |
| 有限样本可估计 | 噪声加权奇异值、剖面似然、后验相关和置信区间 | 同样满秩仍可极病态；先验正则提高稳定性，不等于数据辨识充分 |
| 半参数混淆 | 若允许任意h，则$(G+h,E,R-h)$与$(G,E,R)$同总量 | 闭合不足；需要来源标签、机械结构、干预、重复或辅助变量等可检验约束 |
| 观测数 | 不存在脱离模型类、噪声、激励、缺失机制的统一最小样本量 | 不从“30个标定点足够”推出所有型号/预算/来源可恢复；近邻空间记录也非独立样本 |

## 表9：分布偏移、跨域泛化与有限观测专题

| 方法/文献 | 数学对象与证据 | 前提 | 作者结果/边界 | 本项目价值与优先级 |
|---|---|---|---|---|
| [X41 Invariant Risk Minimization](https://arxiv.org/abs/1907.02893) | IRM：最小化各域风险，并约束同一分类器在所有训练域的表示上均最优；IRMv1 用梯度惩罚近似；线性结构模型下，足够多且处于一般位置的环境可约束不变解；IRMv1 是可计算替代而非原约束等价的普适保证 | 训练环境要暴露伪相关变化；存在可用的不变信号；定理限定线性模型、噪声和环境一般位置等条件 | 作者：Colored MNIST 表1，IRM 测试准确率66.9±2.5%，ERM17.1±0.6%，灰度 oracle73.0±0.4%；属于人为相关性反转实验；非凸优化/表示坍缩/不充分环境；不能保证未知 G/E/R 机制变化或任意几何外推；人工图像实验不能换算机器人精度 | 推断：可用于界定“哪些物理关系应不变”，不应将不同结构的所有表示强行对齐；研究候选 B |
| [X42 In Search of Lost Domain Generalization](https://openreview.net/forum?id=lQdXeXDoWtI) | DomainBed：统一实现、数据划分、超参数预算与模型选择，比较 ERM 和域泛化算法；经验性基准研究，不是任意 OOD 理论保证；将模型选择视作完整算法组成 | 相同骨干、训练预算、域划分、选择协议；oracle 测试域选择必须与部署可用信息分开 | 作者（本地v1）：7个数据集、9个当时纳入算法、20组超参数搜索、3次重复；公平调参后 ERM 很强，未见算法平均提升超过1个百分点。最终版算法数量有变化，本报告不混合版本；主要图像分类；不能证明所有 DG 无效；最终正式全文因访问挑战未获取，定量描述严格归属于v1 | 推断：跨结构留出、源域验证、等预算强 ERM 必须先建立；优先级 S |
| [X43 Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization](https://arxiv.org/abs/1911.08731) | min_theta max_g E_g[loss]，结合更强 L2、早停和组规模修正；给出凸情形随机算法收敛分析；深网中必须控制组内泛化误差 | 训练组标签可得；各组样本足以估计风险；测试变化与已有组或其混合有关 | 作者摘要及实验：两个图像任务及一个自然语言任务，配合正则化的 group DRO 将最差组准确率改善10–40个百分点；不将该区间作统一机器人预期收益；小组过拟合；组划分影响结论；已观测组稳健不等于新结构/新误差机制稳健；凸优化保证不等于深网全局保证 | 推断：按结构簇/安装/工作区报告最差组风险；可比较组均衡 ERM 与 group DRO，不能按高度相关的每行当独立组 |
| [X44 Tent: Fully Test-Time Adaptation by Entropy Minimization](https://openreview.net/forum?id=uXl3bZLkr3c) | 以测试批分类熵最小化更新归一化统计与通道仿射参数；经验性方法；低熵预测并不等于正确预测，无任意漂移保证 | 分类任务、可用测试批次、允许测试时修改参数、归一化层可适应；对相关批次和错误高置信预测敏感 | 作者表3：SVHN→MNIST 错误率18.2%→10.0%；反向 MNIST→SVHN 从71.3%恶化到79.8%，明确存在负迁移；原方法分类熵不适合直接搬到连续位姿分布；最小化回归分布熵可能压缩方差；改变冻结权重实验协议 | 推断：当前仅技术储备 C；先明确是否允许在线更新、有何标签/反馈与失败回滚，再研究针对概率回归的适应 |
| [X45 Fishr: Invariant Gradient Variances for Out-of-Distribution Generalization](https://proceedings.mlr.press/v162/rame22a.html) | 匹配各域逐样本损失梯度的方差；对分类头计算，EMA 稳定方差并 warm-up；梯度方差与 Fisher/Hessian 的联系；局部二次近似说明风险相似性的作用，不是任意域外最优保证 | 有多个域标签、足够每域样本；局部近似/模型假设；λ过大可欠拟合 | 作者表4：DomainBed 平均准确率 Fishr70.8%、ERM68.7%，但采用 Test-domain 模型选择（oracle）；不能当无目标域条件收益。PACS 实现训练时间+2.7%、显存+0.2%，配置与硬件见p8；图像分类为主；逐样本梯度成本；实验最优选择使用目标域验证需单独标识；统计匹配不证明 G/E 物理不变性 | 推断：作为 B 级 DG 消融；应源域验证并按独立安装取样梯度，避免重复行使方差估计虚高置信 |

### 表9b：信息缺失、支持预算、主动观测专题

| 文献 | 处理的缺失/预算 | 理论和适用条件 | 结果与限制 | 项目映射 |
|---|---|---|---|---|
| [X46 NeuMiss networks: differentiable programming for supervised learning with missing values](https://proceedings.neurips.cc/paper/2020/hash/42ae1544956fbe6e09242e6cd752444c-Abstract.html) | 输入维度缺失时避免为每种模式独立训练；直接预测而非必须恢复每个缺失值；利用缺失掩码乘法与 Neumann 逆矩阵级数近似，学习不同缺失模式的预测函数 | 线性响应/高斯协变量情形可推导 Bayes 预测器；谱半径条件下 Neumann 近似收敛；讨论 MAR 与自掩码 MNAR；所证模型具有高斯/线性等结构；缺失模式需要训练支持；MNAR 讨论不等于一般 MNAR 可辨识 | 作者实验：n=100000、d=10时 NeuMiss 接近 Bayes R²（差距<1%）；更高维/小样本设置可过拟合；自掩码MNAR有实验；不识别任意缺失机制；训练测试缺失机制变化可破坏预测；准确预测并不证明完整输入重建正确 | 推断：输入可见性掩码与支持预算应分开编码/评价；当前网络输入定义不修改，只作为后续缺失信息方法依据 |
| [X47 Robust prediction under missingness shifts](https://arxiv.org/abs/2406.16484) | 训练/部署缺失率或缺失机制不同；分析不同缺失机制下 Bayes 预测器变化；NeuMISE 对缺失坐标迭代填补并保留已观测坐标 | 完整数据联合分布固定时，源/目标均可忽略的缺失变化可保持按模式条件 Bayes 预测器不变；非可忽略改变可能造成预测器变化；必须区分完整数据分布变化与掩码机制变化；MNAR无普适保证；缺失模式支持/正性仍重要 | 作者：100000训练、10000验证、10000测试、10次重复；部分“缺失变少”情境 NeuMiss 退化，NeuMISE 更稳健；半合成 LBIDD 多方法相近，不存在全面领先；预印本；多为模拟/半合成；Y依赖缺失时原域捷径会跨域失效；不解决一般 MNAR识别 | 推断：预算档位改变与元数据缺失机制改变应分别设实验；评估“信息更多反而更差”及掩码捷径，A |
| [X48 Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html) | 有限支持观测下快速产生预测，无需为新任务梯度更新；置换不变 context 聚合并按 query 输出条件高斯均值/方差；标准 CNP 使用各 query 条件因子的乘积 | 集合函数与条件密度学习；作者明确不保证对应某个连贯先验随机过程的精确贝叶斯后验；元训练任务分布代表测试任务；原 CNP decoder 按query条件独立；通常高斯边缘 | 作者：回归、图像补全等支持集条件化实验；复杂度 O(n_context+n_query)；本次不摘取未核实图中精度数值；仅有各点方差无法表达同一次场实现跨 q 联合协方差；边缘概率可靠性仍需校准；任务外结构无保证 | 推断：固定权重支持条件化是重要基线 A；与 R 同场插值目标兼容，但若要完整随机场还需显式联合结构 |
| [X49 Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design](https://proceedings.mlr.press/v139/foster21a.html) | 在线逐次求解贝叶斯实验设计成本高；离线学习 history→下一设计的策略，以序贯对比估计优化总期望信息增益(EIG) | sPCE 是总 EIG 下界，在相应假设下随对比样本数 L 收敛，偏差 O(1/L)；可模拟生成模型和先验、可评估似然/合适梯度估计；设计/目标参数明确；先验或模型错配有风险 | 作者时间折扣20问实验：DAD 部署0.0901秒、Badapted25.2679秒；EIG界分别5.021–5.123和4.454–4.536；不是机器人数据；离线训练有成本；信息增益依赖模型，未必等于误差预测收益；零信息方向不能靠优化凭空辨识 | 推断：优先研究物理参数 Fisher/敏感度与EIG，区分更多构型、更多负载、更多独立重复的价值；冻结预算基准之后再比较主动采样 |
| [X50 Step-DAD: Semi-Amortized Policy-Based Bayesian Experimental Design](https://proceedings.mlr.press/v267/hedman25a.html) | 纯离线策略面对异常实验轨迹/训练不足可能效率差；间歇后验推断与策略微调，按当前后验优化剩余实验 EIG | 总 EIG 的按历史分解（命题3.1）支持部署期间针对剩余预算再优化；可用后验推断/生成模型；允许在线计算与策略变化；计算预算和观测预算均需计入 | 作者源定位实验：10000步预训练+2500步微调在τ>3时可匹配/超过50000步DAD，约5倍更少训练步；局部结果非普适保证；部署微调增加时延；后验推断有误差；未解决结构模型整体错设；不适合直接替代冻结支持序列实验 | 推断：B级后续主动观测储备；先证明固定支持下可辨识与校准，再比较在线观测效率 |

## 表10：不确定性量化与统计校准专题

| 方法/目标 | 代表文献 | 可以量化什么 | 理论前提/保证对象 | 数据与成本 | 对本项目的边界 |
|---|---|---|---|---|---|
| 异方差概率回归 | [X27](https://openreview.net/forum?id=aPOpXlnV1T)、[X28](https://proceedings.mlr.press/v206/stirn23a.html) | 给定可见输入的条件均值/方差 | 指定分布族；faithful只保证匹配均值训练，不保证所有分组覆盖 | 可用单次观测训练但需跨样本结构共享；重复有利辨别噪声 | G/E估计误差与仪器误差可污染R方差 |
| 多输出GP/随机场 | [X20](https://gaussianprocess.org/gpml/)、[X21](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf) | 同场条件均值、跨构型/输出协方差 | 核及噪声模型正确下的模型后验；不是分布无关保证 | 当前400构型可作精确参照；多输出可分离节约计算 | 条件场方差与未知模型参数的不确定性需分别命名 |
| 深度集成/MC dropout | [X24](https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf)、[X25](https://proceedings.neurips.cc/paper/2017/hash/2650d6089a6d640c5e85b2b88265dc2b-Abstract.html)、[X26](https://proceedings.mlr.press/v48/gal16.html) | 条件预测混合、模型间均值差异 | 近似及经验校准；不保证任意OOD | 多模型训练或多次前向 | 更多同偏置模型不能消除结构失配 |
| 方差参数贝叶斯化 | [X22](https://doi.org/10.1080/10618600.2018.1458625)、[X37](https://arxiv.org/abs/2507.07815v2) | 方差自身估计的不确定性 | 方差先验、独立噪声或相应联合模型；MCMC收敛 | 小重复借层级共享；采样成本 | 独立噪声hetGP不能直接替代当前整场R |
| 证据网络 | [X32](https://papers.nips.cc/paper_files/paper/2024/hash/c3177be226ee12e34d6ba3b5e6fe6a5b-Abstract-Conference.html) | 某些方法输出单次前向元分布 | 主文证明部分EDL目标的认知语义不可靠，不是一切EDL否定定理 | 快速但需要额外校准与语义验证 | 不因输出aleatoric/epistemic名字就认可物理分解 |
| 经典split conformal | [X51](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)、[X52](https://doi.org/10.1214/23-AOS2276)、[X53](https://doi.org/10.1145/3786352)；V9现有实现 | 指定评分下的新样本边际覆盖 | 训练与校准独立，校准分数与目标可交换；分位数索引$\lceil(n_{cal}+1)(1-\alpha)\rceil$，超样本长度时取无穷阈值 | 校准安装数决定离散分辨率，不是原始行数 | 任意mask/型号条件覆盖及整场同时覆盖并非自动获得 |
| 加权/非交换共形 | [X51](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)、[X52](https://doi.org/10.1214/23-AOS2276) | 指定协变量偏移或交换性偏离下的覆盖/误差界 | 密度比正确、条件机制稳定，或对非交换性作量化假设 | 权重估计、支持重叠与有效样本量 | 不处理任意G/E/R机制变化；权重极端可使区间很宽 |
| 分组/层级采样共形 | [X53](https://doi.org/10.1145/3786352)、[X59](https://arxiv.org/abs/2608.15500) | 来自新安装/新群组的查询或指定聚合对象 | 组间与组内对称性须按定理核查；某些支持条件化版本要求组内iid | 需要多个独立安装/簇；2026新预印本另列 | 当前固定网格空间相关场不自动满足组内iid；先以每安装预定义一个聚合分数研究；同安装的折/预算/episode不重复算独立单位。仍需组级分数交换性，结构OOD及信息性支持选择不自动满足 |
| 线性层级输出协调 | [X57](https://arxiv.org/abs/2411.13479) | 保持多个输出的线性求和一致及联合区域 | 输出线性层级、相应共形条件 | 与多输出区域构造有关 | 这是输出结构，不是安装层级抽样；一致性也不能保证源可辨 |
| 风险控制与选择性预测 | [X55](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf)、[X58](https://doi.org/10.1098/rsta.2025.0068) | 指定损失的平均风险，或选择性预测风险 | 损失有界、采样/单调等条件取决于方法；2026扩展不消除所有条件 | 独立校准及预设风险目标 | 平均风险保证不等于每机器人安全；阈值需独立选择/验证 |
| 空间可信性评分 | [X29](https://doi.org/10.1198/016214506000001437)、[X30](https://doi.org/10.1175/MWR-D-14-00269.1) | 检查边际、相关、覆盖与锐度 | 适当评分是期望性质；空间观测需正确抽样评估 | 各场联合样本或密度，按安装聚类 | 逐点覆盖和整场覆盖单列；有限采样误差不可忽略 |

### 表10b：覆盖保证、条件与论文实证

| 文献 | 保证对象 | 必要条件 | 验证及不保证内容 | 项目映射 |
|---|---|---|---|---|
| [X51 Conformal Prediction Under Covariate Shift](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html) | 用目标/校准协变量密度比加权分数分布，并给待测样本的无限分数权重；已知正确密度比与 P_target(Y\|X)=P_cal(Y\|X) 条件下加权交换性提供有限样本边缘覆盖 | 纯协变量偏移、绝对连续性、已知/正确密度比；估计权重需要额外误差分析；基础训练与校准分离 | 作者 Airfoil N=1503、5000次实验、目标90%：普通共形无偏移90.2%、有偏移82.2%，oracle加权90.8%；不保证条件机制漂移、结构外支持域、每个输入点的条件覆盖；极端权重使区间变宽/无穷 | 推断：当前结构OOD可能同时改变P(Y\|X)，不可直接宣称加权CP有效；可作为受控 covariate-shift 专项基线 |
| [X52 Conformal prediction beyond exchangeability](https://doi.org/10.1214/23-AOS2276) | 按新近度等权重校准，并控制非对称拟合/非交换性造成的覆盖损失；定理2：覆盖≥1−α−Σ_i w̃_i TV(R(Z),R(Z^swap_i))；TV项量化偏离交换性的代价 | 仍需界定可控的分布差异；权重/拟合构造满足论文规则；未知TV并不会自动可估 | 作者仿真表1：90%目标下，变化点 CP+LS .835、NexCP+WLS .906；平滑漂移 .838与.907；200次平均；不是任意漂移仍精确90%的保证；相关空间场的TV界可能松/未知；需同时考虑区间宽度 | 推断：使用“覆盖差额与偏移量有关”的严谨表达；空间相关与安装异质性分别建模，不能仅加权掩盖假设缺口 |
| [X53 Distribution-free inference with hierarchical data](https://doi.org/10.1145/3786352) | 按组拆分训练/校准，先对组等权、再对组内观测等权构造 HCP；HCP² 进一步控制条件误覆盖二阶矩；组交换性和组内交换性下 HCP 新组边缘覆盖≥1−α；有限组数给离散粒度；HCP²需特定重复观测结构，控制E[条件误覆盖²]而非逐输入条件覆盖 | 完整独立组数量比总行数关键；固定网格空间相关数据不自动满足其组内交换性。Remark1允许等组规模、对称分数构造下使用测试组少量观测，不能声称完全不能用support | 作者含仿真、真实数据及 Lorenz96重复动力系统实验；模型更难预测时 HCP² 区间明显变宽，体现更强控制代价；不把特定仿真宽度换算本项目；组大小/支持采样改变需重新审查交换性；HCP²重复条件独立假设与同场跨q相关不相同；正式在线最终版内容未逐字比对 | 推断：S级阅读，定义独立校准单位首要参考。按安装或更高结构簇聚合分数可借鉴，但需要证明/检验相应部署抽样假设 |
| [X54 Multi-Source Conformal Inference Under Distribution Shift](https://proceedings.mlr.press/v235/liu24ag.html) | 用有效影响函数、交叉拟合、协变量/缺失概率/条件分布估计，选择可迁移来源以构造目标域区间；CCOD（给定X结局与站点无关）及MAR/正性下，覆盖误差 O_p(n^-1/2+ nuisance误差乘积)；是渐近保证；放松到部分来源可迁移需选择规则条件 | 样本为独立受试者；缺失的是 Y 不是任意 X；MAR、重叠性、至少一部分可迁移条件分布及足够 nuisance收敛速度 | 作者：多站点合成协变量/结局漂移实验及美国儿科住院时长案例；本次未摘取图中未核实精确数值；multi-source 指医院/数据来源，不是 G/E/R 因果误差分量；不保证任意条件漂移或有限样本精确覆盖；来源选择错误有风险 | 推断：B级多机器人带部分目标观测的校准储备；不应作为物理误差分解论文计入 P3/P5 |
| [X55 Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf) | 选择λ使 n/(n+1)Rhat_n(λ)+B/(n+1)≤α，控制新样本期望有界损失；在交换性、L_i(λ)单调非增/右连续、上界B、安全最大λ等条件下 E[L_new(λhat)]≤α；近紧界 O(1/n) | 必须定义符合条件的有界风险及参数方向；校准单位可交换；期望风险与高概率条件风险不同 | 作者含图像分割、多标签分类等；理论给明确样本有限的期望风险保证；非单调反例可使风险达到B；不能直接对任意拒绝预测策略套公式；平均风险控制不保证每个安装/结构风险；风险/区间越保守可能不可用 | 推断：A/S级将位姿超差风险、请求补充测量规则形式化；先固定损失和统计单位再做校准 |
| [X56 Conformal Inference for Online Prediction with Arbitrary Distribution Shifts](https://jmlr.org/papers/v25/22-1218.html) | 通过已到达标签的误覆盖反馈调整α_t；聚合多学习率专家以跟踪漂移；动态/区间遗憾界取决于比较序列变化量；目标是在线覆盖频率/分位损失表现，不是每步条件覆盖 | 预测后获得真实反馈；顺序协议成立；允许更新阈值；对无标签静态zero-shot不适用 | 作者：合成平稳/突变实验，平稳场景某些竞争方法略优，非平稳时 DtACI 可调整步长；股票波动/COVID真实时序实验；标题 arbitrary 不代表任意时刻条件覆盖；只靠测试输入不能在线修正误覆盖；宽度仍有代价 | 推断：B级长期在线部署储备；当前有限支持预算中标签取得成本必须计入，不能将query真值偷偷回流 |
| [X57 Conformal Prediction for Hierarchical Data](https://arxiv.org/abs/2411.13479) | y=H y_bottom，投影/MinT/WLS协调到线性一致子空间，再做分量区间或联合椭球共形；投影PH=H；i.i.d.校准下覆盖；更小联合体积可证明；分量效率比较需椭圆分布/有限二阶矩等条件；oracle协方差MinT有最优性 | 数据拆分让投影估计与校准独立；已知精确线性约束；有限样本协方差估计可能不稳 | 作者最终版合成实验：6种层级、16–1801节点；WLS 总区间长度相对直接法减15–65%；MinT在最大两个层级可劣于直接法，真实数据实验未见；hierarchical这里是输出求和层级，不是独立安装的分组采样；一致性不证明物理分解正确；已硬闭合的输出无需重复投影 | 推断：A/B级总误差与G/E/R联合置信集约束；须在同一左平凡化chart中审查线性闭合，不能把Cartesian加法和SE(3)混同 |
| [X58 Conformal risk control for non-monotonic losses](https://doi.org/10.1098/rsta.2025.0068) | 比较算法A与参考A*，用稳定性裕量β补偿期望风险；讨论bootstrap估计β；交换性、对称性及满足所定义稳定性界时，参考风险≤α−β可推出目标算法期望风险≤α | 关键是稳定性界真实有效；经验bootstrap估计β尚缺一般有限样本证明 | 作者：ImageNet选择分类、肿瘤分割FDR/IoU、COMPAS分组风险案例；论文将bootstrap理论证明列为未来工作；经验bootstrap版不能自动称分布无关严格保证；与LTT高概率风险目标不同；不能跨任意分布偏移 | 推断：B级复杂拒绝/补测决策候选；应优先能满足单调条件的简洁CRC，再考虑非单调扩展 |
| [X59 Generalized Hierarchical Conformal Prediction](https://arxiv.org/abs/2608.15500) | 使用新组o条观测局部适配，随机 donor 组规模与对称切分，使校准/新组角色可交换；按组加权共形；定理2.1在A1组特征/生成律交换、A2参考组样本数可交换且对生成律无信息、A3条件组内i.i.d.与跨组独立下有限样本新组边缘覆盖 | 组大小非信息性；条件组内i.i.d.比HCP组内交换性更强；同一固定q网格的空间相关R不自动满足。目标结构簇OOD也可能破坏组交换性 | 作者表4：K=20,N=21,α=.1,o=20时加权GHCP宽13.57、非加权26.68，覆盖.893(.010)/.892(.010)；1000次ACS实验中少量新组观测可缩短区间；均非机器人；预印本；理论不直接覆盖空间随机场/主动选择q/结构OOD；近似条件不能当已证明；n=3重复不等于大量独立组 | 推断：A级最新理论阅读但本项目直接应用B；值得研究“同场支持条件化后按独立安装校准”的专门构造，先证明对称性与交换性 |

### 表10c：三种容易混淆的“层级”

| 文献 | 层级含义 | 是否利用新组support | 不可直接搬用之处 |
|---|---|---|---|
| X53 HCP/HCP² | 组→组内重复测量；例如患者/实验对象 | Remark1允许等组大小和对称规则下利用新组部分观测；不是一律不能用 | 交换性与特定重复结构；当前固定q+相关场不能按行校准 |
| X59 GHCP | 允许新组已观测样本数与参考组不同 | 核心即利用o条新组观测，donor/对称切分处理不匹配 | A3条件组内iid；A2样本数量非信息性；主动挑q和固定空间网格需新论证 |
| X57 线性输出协调 | 输出满足 y=H y_bottom，如总量=分量和 | 与支持采样问题不同 | 在输出子空间内校准，不产生物理源的可辨识性；已经硬闭合则投影可能无增益 |

### 表10d：方法兼容性与失效边界

| 组合 | 是否相容 | 必要条件/验证 | 不应如何解释 |
|---|---|---|---|
| 物理分解+概率回归 | 相容；可在既定来源均值和总量关系下定义联合概率 | 总量/来源随机变量同坐标同信息集；测量噪声单列；联合后验保留来源相关 | 分别给G/E/R方差后相加不自动正确 |
| 随机场+深度学习 | 相容；核参数/共享表示可学习，或学习函数分布 [X21](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf)、[X31](https://proceedings.mlr.press/v202/dutordoir23a.html)、[X33](https://arxiv.org/abs/2602.16146v2) | 核半正定、关节拓扑、跨查询联合一致性、核错设压力测试 | 神经网络输出各点方差不等于随机场 |
| 可辨识约束+多任务优化 | 目标兼容，解决不同层次问题 [X05](https://proceedings.mlr.press/v108/khemakhem20a.html)、[X10](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)、[X11](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html)、[X12](https://proceedings.mlr.press/v162/navon22a.html)、[X13](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b2fe1ee8d936ac08dd26f2ff58986c8f-Abstract.html)、[X14](https://proceedings.iclr.cc/paper_files/paper/2025/hash/94e85561a342de88b559b72c9b29f638-Abstract-Conference.html) | 先限定可辨参数组合，再处理共享梯度；硬约束与梯度投影顺序需验证 | 优化无冲突不代表物理可辨识或所有测试任务都改善 |
| UQ+跨域泛化 | 可以联合，但保证依赖假设 [X24](https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf)、[X42](https://openreview.net/forum?id=lQdXeXDoWtI)、[X51](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)、[X52](https://doi.org/10.1214/23-AOS2276) | 域/机制变化明确，校准集与目标部署关系可审计 | ensemble、Bayesian或conformal名称不是未知OOD担保 |
| 物理约束+跨结构 | 正确几何/静力约束有价值 [X15](https://proceedings.mlr.press/v80/sanchez-gonzalez18a.html)、[X16](https://proceedings.mlr.press/v283/xie25a.html) | 每机器人真实适用的轴布局、负载、对称性；检查模型失配 | 给所有六轴强加同一对称群或固定柔顺机制会妨碍泛化 |
| 任务相关实验设计+预算协议 | 能提高信息效率，但必须公平计成本 [D14](https://arxiv.org/abs/1211.6101)、[D27](https://arxiv.org/abs/2409.10802) | 以实际观测行、唯一构型/负载/场计费；主动选点需改变校准论证 | 最优选点不补救零激励参数；额外全工作空间标定不能藏在少样本预算之外 |
| 因果表示+Shapley来源标签 | 可作分析工具，但概念不等价 [X06](https://proceedings.neurips.cc/paper_files/paper/2022/hash/fa567e2b2c870f8f09a87b6e73370869-Abstract-Conference.html)、[X07](https://papers.neurips.cc/paper_files/paper/2023/hash/97fe251c25b6f99a2a23b330a75b11d4-Abstract-Conference.html)、[X08](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ca70528fb11dc8086c6a623da9f3fee6-Abstract-Conference.html)、[X09](https://proceedings.mlr.press/v323/baumgartner26a.html) | 干预与图假设明确；Shapley只规定相互作用分配 | 不将统计独立、特征贡献、物理源贡献、因果效应混写 |

### 表10e：概率优化与校准不能混同

$$
\ell_{\mathcal N}=\tfrac12\{\log\det\Sigma+(y-\mu)^\mathsf T\Sigma^{-1}(y-\mu)+d\log(2\pi)\}.
$$

| 现象 | 解释与依据 | 后续研究检查 |
|---|---|---|
| 方差无限增大是否总能降低NLL | 不能，logdet项会惩罚；但一维固定错误均值时，期望NLL的最优$v=\operatorname{Var}(Y\mid x)+(E[Y\mid x]-\mu)^2$，会把偏差吸入方差 | 同时检查均值误差与噪声方差恢复，不把低NLL单独视为分解正确 |
| 为什么仍会均值不准 | NLL均值梯度为$(\mu-y)/\sigma^2$，大估计方差会减弱困难点学习信号 [X27](https://openreview.net/forum?id=aPOpXlnV1T)、[X28](https://proceedings.mlr.press/v206/stirn23a.html) | 标准NLL、β-NLL、faithful与相同容量均值-only基线 |
| 怎样约束协方差 | Cholesky/低秩加正对角等确保PSD；尺度下界与正则在开发集选择 | 检查下界敏感性；不要人为扩大方差求覆盖，也不要数值nugget误称物理白噪声 |
| 为什么不能只报PICP | 无限宽区间轻易覆盖；覆盖需与宽度/体积、适当评分及子组风险并列 [X29](https://doi.org/10.1198/016214506000001437)、[X30](https://doi.org/10.1175/MWR-D-14-00269.1) | 比较同覆盖的宽度与同宽度的覆盖，保留欠覆盖与退化条件 |

## 表11：随机误差建模 A—H 数学比较

下列公式是针对已核实项目机制的推导；不是替换既有接口的实施方案。所有条件期望都必须写清可用信息。

| 符号 | 定义与条件 |
|---|---|
| $a,i,q,l,k$ | 机器人名义结构、安装、六轴指令、负载条件、独立重复场编号；同一安装内 $k$ 标识整张场，不是每个构型独立的白噪声索引 |
| $\mathcal I=(x_{obs},k,M,S,\mathcal D)$ | 查询时允许的信息：公开名义结构、q及仅可见工况组成的$x_{obs}$（隐藏负载/机械状态须积分或估计）、公开查询场编号k及与支持的配对关系、可见性掩码 $M$、支持观测 $S$、训练数据 $\mathcal D$；不含查询测量、来源真值、种子、安装私有参数 |
| $G,E,R,Y$ | 同一个六维左图坐标中的来源与总误差，$Y=G+E+R$；另用 $\Delta p$ 表示实际 TCP 位置差，不能将其与 $Y_{1:3}$ 混用 |
| $\theta,\psi$ | 安装机械参数与随机场/学习模型参数；若现场未知，应在后验中积分或评估其估计误差 |
| $n,b,K,d,m$ | 每场构型数、支持观测行预算、独立重复场数、输出维数 $d=6$、稀疏 GP 诱导点数；当前 $n=400,K=3$，$b=8\ldots512$ |

### 表11a：目标、假设和数据需求

| 方案 | 数学目标 | 成立前提 | 重复/空间数据需求 | 输入与独立 R 标签 | 当前适配判断 |
|---|---|---|---|---|---|
| A 单次确定性预测 | $\widehat r=f(\mathcal I)$，以单次 $r$ 做平方损失 | 若声称精确恢复实现，必须有与该实现相关的信息；平方损失的总体最优解本来就是 $E[R\mid\mathcal I]$ | 同场支持密集时能插值；全新独立场增加训练量也不能消除其创新随机性 | 同场编号和支持有价值；合成 R 标签可监督，但不能创造可预测信息 | 可作为点估计基线；不宜把新重复实现的逐轴恢复当唯一目标。问题在目标解释，不是“用单次样本训练必然错误” |
| B 条件均值 | $m_R(\mathcal I)=E[R\mid\mathcal I]$ | 二阶矩存在；非高斯同样适用 | 新独立场零均值可直接作基线；同场需足够空间覆盖；均值标签可由重复估计但小 K 有误差 | 不必须有 R 真值；仅总量时需要可辨识机械模型/干预或层级约束 | 必须保留研究；与概率输出兼容，不足以描述单次误差风险 |
| C 条件方差/异方差 | $V_R(\mathcal I)=\operatorname{Cov}(R\mid\mathcal I)$；简化只取对角 | 方差只是二阶统计；单高斯似然另加分布假设 | K=3 的局部6D样本协方差秩≤2；须跨构型/安装共享、收缩或更多重复 | 需要区分残差中的 G/E 不确定性和仪器噪声；不必独立标签但无标签更难辨识 | 图坐标先验边际方差当前对 q 恒定；应先比较常方差。条件后验或实际 TCP 坐标可随 q 变化 |
| D 完整条件分布 | $p(r\mid\mathcal I)$；如 $\sum_{h=1}^H\pi_h\mathcal N(\mu_h,\Sigma_h)$、Student-t、条件流 | 模型族和样本量支持尾部/多峰；分量不等于物理 G/E/R | 多峰和尾部需要大量独立重复/可迁移跨安装信息；3重复不能逐点非参数识别 | 不必独立 R 标签，若仅总误差则分解需额外约束；不能用全信息训练、缺失输入部署而忽略机制 | 高斯是当前生成机制的正确起点；非高斯作机制偏移候选，未发现需要即不增加复杂度 [X34](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/) |
| E 跨构型协方差 | $C_{uv}=\operatorname{Cov}(R(q_u),R(q_v)\mid\mathcal I)$ | 完整块矩阵必须半正定；仅逐对预测相关系数不够 | 需要整场对应、距离覆盖；密集单场不能替代无限独立场 | 同场对齐是必要元数据；可由合成真值评估 | 对本项目必要；仅预测每点6D协方差仍缺跨 q 依赖 [X21](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf) |
| F 随机场 | $R_k(\cdot)\sim\mathcal{GP}(m,C)$，或其他一致随机过程 | GP 要求有限维联合高斯；核须尊重关节周期/工作窗；平稳/可分离均需检查 | 当前400构型、3场允许在强结构假设下估计/检验核，不保证各核参数分别可靠；训练安装可共享先验；同场支持用于后验 | 必须知道支持是否同一场；R 标签可建立oracle，部署不可输入 | 首选研究基线：与当前可分离 Matérn 机制直接匹配；真实适配仍待检验 [X20](https://gaussianprocess.org/gpml/)、[X21](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf) |
| G 贝叶斯认知不确定性 | $p(y\mid\mathcal I)=\int p(y\mid\theta,\psi,\mathcal I)p(\theta,\psi\mid\mathcal I)d\theta d\psi$ | 先验/似然和近似质量决定结论；多次前向本身不是可信保证 | 跨安装训练、支持量递增与机制偏移实验；不要求每点大K，但不解除R分布估计困难 | 不必须单独不确定性标签；需独立验证预测分布和参数覆盖 | A级研究；先机械后验/小集成，暂不要求整个网络贝叶斯化 [X24](https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf)、[X25](https://proceedings.neurips.cc/paper/2017/hash/2650d6089a6d640c5e85b2b88265dc2b-Abstract.html)、[X26](https://proceedings.mlr.press/v48/gal16.html) |
| H 组合 | 系统性参数后验 + 同场条件随机场 + 新重复创新 + 独立校准 | 同一不确定性不得在残差方差、GP核和集成方差重复计数；联合模型保留交叉项 | 单独验证各层和组合的新增收益；校准按独立安装/结构留出 | 可用现有合成标签做可辨识性审计；实际仍只条件化可见支持 | 最值得储备的是最小充分组合，而非立即融合全部先进方法；具体网络待下一阶段 |

### 表11b：能力、成本与验证

| 方案 | 空间相关 / aleatoric–epistemic 分开 | 典型计算成本 | 偏移下表现边界 | 推荐评价 | 主要风险 |
|---|---|---|---|---|---|
| A | 点预测不表示协方差；不分两类 | 单次网络前向 $C_f$；若现场拟合另计 | 在新场上趋向均值，不获得实现信息 | 同场与新场分开RMSE；对均值oracle的超额风险 | 记忆安装/种子、把实现噪声归到G/E；只报总量可掩盖错误归因 |
| B | 可利用空间支持但只返回均值；不分两类 | $C_f$ 或GP条件化成本 | 均值机制变动会失效 | 均值RMSE、单次RMSE及不可约项 | 均值好不代表尾部/区间好 |
| C | 单点方差不够；6×6也不等于跨构型协方差；需另建认知项 | 对角输出 $O(d)$；满协方差输出 $O(d^2)$，似然分解一般 $O(d^3)$ | 高方差可来自模型失配，不能当真实重复性 | NLL、方差比例、覆盖-宽度、均值保持 | NLL下大方差抑制均值学习；faithful与β-NLL比较 [X27](https://openreview.net/forum?id=aPOpXlnV1T)、[X28](https://proceedings.mlr.press/v206/stirn23a.html) |
| D | 逐点分布没有自动空间联合；混合可表非高斯 | H分量满协方差约 $O(Hd^3)$；流/扩散依模型；采样再乘次数 | 柔性分布也不保证OOD校准 | CRPS/能量分数、NLL、PIT、尾部超限率 | 少样本虚假多峰、混合分量坍塌、过宽区间 |
| E | 能表达空间及位置姿态依赖；自身不说明来源 | 无结构Nd联合协方差内存 $O((nd)^2)$、求解 $O((nd)^3)$ | 核迁移失效时相关性和覆盖均可错 | 块协方差误差、变差函数、联合NLL/变差分数 | 逐点覆盖正确而整场覆盖错误 |
| F | GP条件分布保留空间；先验场是随机性，未观测同场的条件不确定性可被支持减少 | 当前可分离全网格因子 $O(n^3+d^3)$；采样 $O(n^2d+nd^2)$；任意缺失掩码不保证仍可完整Kronecker求逆 | 核假设并不提供任意新结构保证 | 同场/新场两种预测、核错设压力测试 | 将GP后验方差全部称为“模型认知”会混淆未知场实现与未知参数 |
| G | 全协方差的全概率公式可分条件随机性与参数后验项 | M个集成约M倍训练/推理；MCMC更贵；dropout多次前向 | 同样偏置的成员可能一致且错误 | 覆盖、NLL、风险-保留率、随数据量的认知收缩 | ensemble spread不等于严格贝叶斯后验；EDL单头标签不足 [X32](https://papers.nips.cc/paper_files/paper/2024/hash/c3177be226ee12e34d6ba3b5e6fe6a5b-Abstract-Conference.html) |
| H | 能区分但依赖模型假设与数据 | 各层之和；400点先保留精确GP参照，大规模才研究稀疏近似 [X23](https://proceedings.mlr.press/v5/titsias09a.html)、[X36](https://proceedings.mlr.press/v267/titsias25a.html)、[X37](https://arxiv.org/abs/2507.07815v2) | 校准只在指定交换性/偏移假设下成立 | 各层消融、最差结构/预算风险、成本收益 | 重复计数、不可解释后验、用校准掩盖错误机制 |

### 11.1 期望、协方差和非高斯情形

下式仅要求二阶矩存在，不要求 G/E/R 独立、零均值或高斯：

$$
\mu_Y=\mathbb E[Y\mid\mathcal I]=\mu_G+\mu_E+\mu_R,
\qquad C_{AB}=\operatorname{Cov}(A,B\mid\mathcal I),
$$

$$
\Sigma_Y=C_{GG}+C_{EE}+C_{RR}
+C_{GE}+C_{GE}^{\mathsf T}+C_{GR}+C_{GR}^{\mathsf T}+C_{ER}+C_{ER}^{\mathsf T}.
$$

$$
\Sigma_Y=\mathbb E_{\theta,\psi\mid\mathcal I}[\operatorname{Cov}(Y\mid\theta,\psi,\mathcal I)]
+\operatorname{Cov}_{\theta,\psi\mid\mathcal I}\big(\mathbb E[Y\mid\theta,\psi,\mathcal I]\big).
$$

| 条件 | 正确解释 | 不允许的简化 |
|---|---|---|
| 给定完整安装机械参数、构型及负载，预测新重复 | G/E为常量，当前生成器使 $\mu_R=0$、$\Sigma_Y=\Sigma_R$（均在左图坐标）；空间联合用核扩展 | 现场机械参数未知时不能仍把它们当零方差常量 |
| 仅知道名义结构/部分参数 | G/E具有参数后验不确定性；两者共享四态交互，$C_{GE}$需保留 | 原始几何/刚度随机流独立不意味着来源标签独立 |
| 读取总量支持后 | 条件化总量通常耦合G/E/R后验；例如G增大可能由R减小抵消 | 不能把先验独立延用到后验，并把各方差机械相加 |
| R均值非零 | 写 $R=m_R(\mathcal I)+\eta$，$E[\eta\mid\mathcal I]=0$；总均值加上 $m_R$。必须说明它是未知系统偏差、场条件均值还是总体偏移 | 若h同时落在允许的来源函数族且不违反锚定约束，可令 $G'=G+h,R'=R-h$ 保持总量；此时不能仅凭拟合确定均值属于哪个来源 |
| R非高斯 | 可建联合条件密度、混合、Student-t或过程采样；条件分位数仅给边际，完整联合还需依赖模型；前两矩仍成立，独立才允许密度卷积 | 不可由方差或边际直方图推出联合高斯；型号混合本来可能非高斯 |
| 测量噪声 $\epsilon_m$ | 若将仪器误差定义为同一chart中的残差，可写 $Y_{obs}=Y_{robot}+\epsilon_m$；若来自SE(3)复合，须先推前或声明BCH/小误差近似；协方差依仪器证据，当前GER合成未另生成仪器噪声 | 无独立测量链证据时不能把R说成已扣除仪器噪声的机器人重复性 |
| 贝叶斯/集成分解 | 第二项表示所选模型、先验和条件信息下的认知项；第一项也可能包含未知同场实现的条件剩余波动 | “不可约”是相对信息集而言；增加同场观测会降低场实现的不确定性，新增独立重复不会揭示未来场 |

一般非高斯总量分布是联合后验的推前：

$$
p_Y(y\mid\mathcal I)=\iiint \delta\!\left(y-g-e-r\right)p(g,e,r\mid\mathcal I)\,dg\,de\,dr.
$$

### 11.2 空间相关、同场与新场

当前冻结机制在固定型号下满足：

$$
R_{ik}(Q)=L_{K_a(Q,Q)}Z_{ik}L_{\Sigma_a}^{\mathsf T},\quad
\operatorname{Cov}\{R_{ik}(q),R_{ik'}(q')\mid a\}
=\mathbf1_{k=k'}k_a(q,q')\Sigma_a.
$$

$$
k_a(q,q')=(1+\sqrt3\,d_a)e^{-\sqrt3d_a},\qquad
\Sigma_a=\operatorname{diag}(\sigma_{p,a}^2I_3,10^{-8}I_3).
$$

$Z_{ik}\in\mathbb R^{400\times6}$ 的元素独立服从标准正态，不同安装/重复独立。当前六轴均为有限工作窗；令 $\tilde q_j=(q_j-q_{j,min})/(q_{j,max}-q_{j,min})$，则 $d_a^2=\sum_{j=1}^6[(\tilde q_j-\tilde q_j′)/\ell_j]^2$，$\ell=[.30,.36,.42,.48,.54,.60]$。

| 对象 | 同场已有支持 | 全新独立重复 |
|---|---|---|
| 点预测 | 一般非零 $E[R_Q\mid S]$；空间相关信息允许恢复部分实现 | 当前零均值机制下为0；若真实存在非零均值，另估该均值 |
| 联合分布 | 场内条件协方差缩小且跨查询相关；支持含未知GE时须联合推断 | 保留新场完整创新协方差；可从历史支持估计超参数但不能恢复新随机种子 |
| 当前任务关系 | 实验A正是此条件；每个查询场编号都在支持出现 | 是有必要另设的科学对照，不是声称现有协议已经含有该实验 |
| 实验公平性 | 支持/查询构型隔离不消除合法场相关；同场条件是明确任务信息 | 不把训练时同场对应关系偷偷用于真实缺少对应的部署 |

在同场、核已知、支持已转换为同一chart中的线性R观测（例如拥有完整可转换位姿）、已知并扣除真实G/E且该坐标下支持噪声模型正确时，令支持残差 $z_S$、观测噪声协方差 $V$，高斯条件化给出：

$$
\mu_{R,Q\mid S}=\mu_Q+C_{QS}(C_{SS}+V)^{-1}(z_S-\mu_S),\qquad
C_{Q\mid S}=C_{QQ}-C_{QS}(C_{SS}+V)^{-1}C_{SQ}.
$$

这是 oracle/机制参照公式 [X20](https://gaussianprocess.org/gpml/)、[X21](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf)，逆矩阵形式要求 $C_{SS}+V$ 可逆。当前无额外测量噪声、同 $(q,k)$ 的六负载共享R，扣除真实G/E后应合并这些重复R观测；否则协方差可能奇异，需在一致观测条件下用广义逆。不得为求逆偷偷加入物理白噪声。仅TCP位置可见时，即使G/E已知也不能靠XYZ相减得到完整6D chart R；应使用非线性观测模型或说明线性化近似。实际未知 G/E 时用联合后验或传播其不确定性，不能将机械点残差直接视为无误差的 R 标签。

### 11.3 三次重复能说明什么

$$
\bar R_K=K^{-1}\sum_kR_k,\quad
\operatorname{Cov}(\bar R_K)=K^{-2}\sum_{k,k'}\operatorname{Cov}(R_k,R_{k'}).
$$

| 问题 | 数学结果/研究建议 |
|---|---|
| 当前独立同分布重复 | 上式化为 $C/K$；同构型六负载副本不能把K乘6；各预算重复计分不能增加独立样本 |
| 6D协方差 | 中心化样本协方差秩≤min(6,K−1)，K=3最多秩2。K≥7仅是一般满秩必要门槛，不是可靠估计的保证；尾部样本量另需功效设计 |
| 标量方差稳定性 | 正态独立重复下 $\operatorname{Var}(s^2)=2\sigma^4/(K-1)$；K=3时标准差等于真方差，逐点方差监督很不稳定 |
| 全场协方差 | 若无结构，400×6=2400维联合协方差远不可凭3张场自由估计；先使用核/低维参数/分层共享，报告其假设误差 |
| 跨构型信息 | 平稳/可分离模型可以汇聚距离对；这些对相关，不能按独立对数计算置信区间。核参数能否分别可靠估计须检查似然平坦方向与有限样本置信区间，不能只靠点对数量判断 |
| 可借鉴技术 | hetGP说明重复统计汇聚与计算节约 [X22](https://doi.org/10.1080/10618600.2018.1458625)；其独立观测噪声假设不同于当前整场相关R，不能原封不动套用；贝叶斯方差积分/稀疏化为后续储备 [X37](https://arxiv.org/abs/2507.07815v2) |
| 避免误归因 | 以固定机械参数跨独立场重复、同q跨负载配对、源关闭反事实、部分机械真值和6D观测作锚定；同时比较总量与来源后验；不强制投影R来制造可辨识性 |

### 11.4 点预测目标和位姿坐标

令 $\widehat\mu$ 是 $\mathcal I$ 可测预测、$W\succeq0$ 是预登记的单位归一化权重，则

$$
\mathbb E[\|Y-\widehat\mu\|_W^2\mid\mathcal I]
=\|\mu_Y-\widehat\mu\|_W^2+\operatorname{tr}(W\Sigma_Y).
$$

| 判别 | 对报告/实验的要求 |
|---|---|
| 系统性均值与单次总误差 | 分别评价均值标签和单次观测；后者有不可约项。只有同一信息集和同一条件分布才可比较“噪声下限” |
| 仅预测G+E | 新场且零均值时是总均值；同场给支持后还缺 $\mu_{R\mid S}$，不能一概认为G+E就是最优总量 |
| 位置与姿态联合 | 当前左图R的先验交叉协方差是0，但实际TCP坐标、参数后验及真实数据可能产生交叉项；应保留联合分析能力，先验证再决定是否学习自由6×6 |
| SE(3)坐标转换 | 令 $\xi=(\rho,\phi)$、$T_{obs}=\operatorname{Exp}(\widehat\xi)T_0$，则 $\Delta p=(\operatorname{Exp}(\widehat\phi)-I)p_0+J_l(\phi)\rho$；统一使用mm。故前3维$\rho$一般不等于$\Delta p$ |
| 统计传播 | 非线性映射 $h(\xi)$ 一般有 $E[h(\xi)]\ne h(E[\xi])$；小扰动可用 $J_h\Sigma_\xi J_h^{\mathsf T}$ 一阶传播并注明近似，较大偏移需后验采样推前 |
| 分量物理意义 | 现有Shapley标签是明确的交互分摊约定；闭合恒等式是构造属性，不是各物理参数全局唯一可辨识的证明 |

## 表12：评价指标推荐

所有统计先按安装聚类，结构/型号等权与原始观测加权同时报告；位置、姿态分开，任何混合标量都预登记量纲尺度。跨论文数值不作简单排名。

| 任务 | 指标与数学定义 | 使用场景 | 注意事项 |
|---|---|---|---|
| 总位置点预测 | $\mathrm{RMSE}_{3D}=\sqrt{N^{-1}\sum_i\|\hat e_i-e_i\|_2^2}$；逐轴MAE $N^{-1}\sum_i\vert \hat e_{ij}-e_{ij}\vert $ | 总均值与单次总量各列一套 | 3D RMS、逐坐标RMSE、平均欧氏距离三者不同；不得混表 |
| 总姿态 | $d_R=\|\operatorname{Log}(\hat R R_{true}^{\mathsf T})\|_2$；另保留旧旋转向量RMSE | SO(3)真实角误差 | rad/deg明确；欧拉角差不适用 |
| 图坐标任务 | 逐维误差及 $\|W^{1/2}(\hat\xi-\xi)\|$ | 当前GER监督 | 不把平移twist误差命名为TCP位置误差 |
| 分解准确性 | 各源RMSE/MAE；$\mathrm{NRMSE}_s=\sqrt{\sum\|\hat e_s-e_s\|^2/\sum\|e_s\|^2}$ | 有仿真独立标签 | 分母近零来源单列绝对误差；报告每源，不能仅平均 |
| 组合闭合 | $\max_i\|\hat Y_i-\sum_s\hat e_{s,i}\|$ | 硬/软物理一致性 | 闭合可在完全错误归因下为0，不能代替分解验证 |
| 干预归因 | $L_{ab}=\mathrm{RMS}(\Delta\hat e_b-\Delta e_b)$；源a干预对各b形成矩阵 | 同指令源开关/负载/几何反事实 | 物理交互允许其他源标签按约定变化，须比较真实反事实差，不能强令非目标源全不变 |
| 结构可辨识 | 观测映射Jacobian $H$ 的秩/零空间、规范约束；固定、参数无关高斯协方差下均值Fisher $H^{\mathsf T}V^{-1}H$ | 参数组合/预算是否足以区分 | 满秩仅局部线性条件；若协方差也依赖参数，需加 $\frac12\operatorname{tr}(V^{-1}V_{,a}V^{-1}V_{,b})$ 项；重复观测先约化；正则不等于物理可辨识 |
| 实际可估计性 | 最小奇异值、profile likelihood、后验相关、参数/来源区间覆盖、扰动敏感性 | 有限噪声与小预算 | 先验收缩可稳定估计但不制造数据证据；多种初值/等效解检查 |
| 条件随机均值 | $\mathrm{RMS}(\hat m_R-m_R^{oracle})$，同场与新场分开 | 检查是否保留可预测部分 | 当前新场先验均值0；同场oracle须依据支持条件化 |
| 单点方差 | 相对方差误差及对角/相关矩阵误差；报告估计不确定性 | 合成真协方差已知 | 不把3重复样本方差当无噪声真值；测量噪声单列 |
| 空间结构 | 核/协方差归一Frobenius误差；$\gamma(h)=\frac12E\|R(q+h)-R(q)\|^2$ | 不同距离/方向/轴/结构 | 先用相同单位或尺度；相关点对不独立；图坐标与笛卡尔坐标分开 |
| 概率密度 | $\mathrm{NLL}=-N^{-1}\sum_i\log p(y_i\mid\mathcal I_i)$；整场使用联合密度 | 有显式密度的分布/GP | 坐标变换有Jacobian、不同量纲不可直接比较；只有边际NLL可漏检空间错误 |
| 单变量概率 | $\mathrm{CRPS}(F,y)=\int(F(t)-\mathbf1\{y\le t\})^2dt$ | 每轴分布 [X29](https://doi.org/10.1198/016214506000001437) | 不诊断跨轴/跨构型依赖 |
| 多变量概率 | $\mathrm{ES}(F,y)=E\|X-y\|-\frac12E\|X-X'\|$ | 分布采样或联合分布 [X29](https://doi.org/10.1198/016214506000001437) | 尺度归一；高维对相关错误敏感性有限 |
| 空间联合评分 | $\mathrm{VS}_p=\sum_{u,v}w_{uv}(\vert y_u-y_v\vert ^p-E\vert X_u-X_v\vert ^p)^2$ | 跨构型/输出依赖 [X30](https://doi.org/10.1175/MWR-D-14-00269.1) | 变差分数不是严格适当评分，且不能检测所有共同平移偏差；与ES/均值评分联合 |
| 分位数 | $\rho_\tau(u)=u(\tau-\mathbf1\{u<0\})$ | 分位数回归 [X35](https://doi.org/10.2307/1913643) | 防分位数交叉；逐轴分位数不组成联合覆盖保证 |
| 区间覆盖 | $\widehat C=N^{-1}\sum_i\mathbf1\{y_i\in C_\alpha(x_i)}$；宽度/体积同时报 | 边际、XYZ联合、6D联合、整场联合分别定义 | 90%逐轴不是90%联合；随机一条query覆盖不是全查询同时覆盖 |
| 区间质量 | $IS_\alpha=(u-l)+\frac2\alpha(l-y)\mathbf1_{y<l}+\frac2\alpha(y-u)\mathbf1_{y>u}$ | 覆盖与锐度平衡 [X29](https://doi.org/10.1198/016214506000001437) | 不可只用加宽区间换覆盖；不同维度先归一 |
| 校准诊断 | PIT $F_i(y_i)$直方图、覆盖曲线、按结构/预算/mask分组覆盖 | 分布可信性 | 边际校准不等于条件校准；按安装bootstrap，若目标是新结构则按结构簇作最高抽样单位 |
| OOD泛化 | $\Delta R=R_{OOD}-R_{ID}$、最坏结构风险 $\max_gR_g$、覆盖缺口 $(1-\alpha)-\hat C_g$ | 结构、安装、机制、缺失机制分别偏移 | 不以单一ID/OOD均值掩盖某些结构退化；严格保持测试集用于评价 |
| 选择性预测 | $\mathrm{Risk}(t)=E[\ell\mid u(x)\le t]$，保留率 $P(u\le t)$；风险-保留率曲线 | 拒绝预测/请求更多观测 | 阈值在开发/校准集确定；不能用测试标签选阈值 |
| 观测效率 | 固定总行预算的风险曲线/曲线面积；另报唯一q数、负载数、场数 | R1/R2/R3与主动设计 | 不同重复策略覆盖范围变化；预算前缀与查询固定；新增观测必须按真实成本计 |
| 计算成本 | 训练GPU/CPU小时、每安装支持适配时间、每查询延迟、峰值内存、参数量、概率样本数 | 决定复杂方法是否有净收益 | 给硬件、batch、精度、支持大小；不跨设备直接排名 |

## 表13：值得重点关注的代表性论文

优先级按科学问题价值，不按引用数或年份；进一步读代码不等于现在实施。

| 论文 | 优先级 | 为何关注/关键问题与可借鉴部分 | 项目环节 | 进一步阅读/代码与补充材料 |
| --- | --- | --- | --- | --- |
| [Compensation of Geometric, Backlash, and Thermal Drift Errors Using a Universal Industrial Robot Model](https://doi.org/10.1109/TASE.2023.3328835)；Pirmin Sigron; Ivo Aschwanden; Markus Bambach；2024；IEEE Transactions on Automation Science and Engineering 21:6615-6627；2023-11-06在线；正式卷期2024-10，TASE21(4):6615–6627 | S | 最接近的已发表物理多源模型；几何/回差/热漂移结构与可识别参数处理 | 已有真正多物理源联合模型，必须作为创新边界基准 | §模型、标定、分量消融及补充材料；先核实参数辨识与来源预测的边界；已读：§II—IV模型/标定/实验；Discussion/Conclusion |
| [A Unified Calibration Framework for High-Accuracy Articulated Robot Kinematics](https://arxiv.org/abs/2601.16638)；Philip Tobuschat; Simon Duenser; Markus Bambach; Ivo Aschwanden；2026；arXiv:2601.16638v1；2026-01-23 v1预印本；截至本轮未核实正式期刊发表 | S | 最接近的2026统一标定，并明确归因不唯一；辨识限制、正则与物理归因区别 | 优先S：既是强近邻，也直接显示分解可辨识性不能由总误差小自动推出 | §III–V、附录、表I/消融；先核代码如何处置等效解；仅预印本；已读：§I—VII，§III-D正则、§V验证、§VI结果、§VII-C局限 |
| [Simultaneous compensation of geometric and compliance errors for robotics with consideration of variable payload effects](https://www.sciencedirect.com/science/article/pii/S095741582400093X)；Hung-Ming Li; Chien-Kuan Liu; Yong-Chun Yang; Meng-Shiun Tsai；2024；Mechatronics 102:103228；正式发表；截至2026-12-02核验 | A | 几何与柔顺顺序辨识的直接先例；载荷差异激励与两阶段混淆 | 负载变化可为G/E区分提供额外激励，是否足够取决于观测秩；也可由其他独立物理测量提供约束；不能据此断言负载激励是一般必要条件。 | 目前部分正文；优先获取完整方法/实验，再据此推荐具体算法；已读：公开Abstract、Introduction及章节概览 |
| [A Comprehensive On-Load Calibration Method for Industrial Robots Based on a Unified Kinetostatic Error Model and Gaussian Process Regression](https://ieeexplore.ieee.org/document/10462209/)；Yaohua Zhou; Chin-Yin Chen; Ye Tang; Hongyu Wan; Jingbo Luo; Guilin Yang; Chi Zhang；2024；IEEE Transactions on Instrumentation and Measurement 73:1003611；正式发表；截至2026-12-02核验 | A | 负载下统一力静态与GP；物理均值与剩余误差组合 | G/E机理联合识别+残差的近邻；优先获取全文 | 目前仅摘要；阅读全文是进入实现候选的前提；已读：摘要/题录 |
| [Quantification of uncertainty in robot pose errors and calibration of reliable compensation values](https://www.sciencedirect.com/science/article/pii/S0736584524000516)；Teng Zhang; Fangyu Peng; Rong Yan; Xiaowei Tang; Runpeng Deng; Jiangmiao Yuan；2024；Robotics and Computer-Integrated Manufacturing 89:102765；正式发表；截至2026-12-02核验 | S | 直接机器人6D点区间及补偿实证；区间宽度/覆盖与均值性能一起评价 | 点区间联合预测与补偿评价的直接基线；不能作为真实误差源分解证据 | §3–4及Appendix B；复核Euler坐标、ANFIS与ensemble消融；已读：§2—5；§4.2.3消融；Appendix B误差定义 |
| [Efficiently Improving and Quantifying Robot Accuracy In Situ](https://www.nist.gov/publications/efficiently-improving-and-quantifying-robot-accuracy-situ)；Karl Van Wyk; Joe Falco; Geraldine Cheok；2019；NIST/PMC作者稿登记IEEE Transactions on Automation Science and Engineering（正式卷期未核实）；2019作者稿；NIST/PMC登记TASE，但未核实IEEE正式卷期与DOI；PMC所列DOI实际为arXiv DOI | A | 机器人参数后验与测量链；贝叶斯校准与绝对/相对测量区别 | 区分参数认知误差、残差与测量链；校准只能降低可解释系统项 | 方法、MCMC与验证；正式卷期未核实，不将作者稿当已确认期刊版本；已读：§II—VII；后验、三种精度与独立验证 |
| [Bayesian Optimal Experimental Design for Robot Kinematic Calibration](https://arxiv.org/abs/2409.10802)；Ersin Daş; Thomas Touma; Joel W. Burdick；2025；2025 IEEE International Conference on Robotics and Automation (ICRA) :1-7；ICRA2025正式会议；2024预印本，v3更新2025-03-05 | A | 任务几何与主动观测直接相关；有效姿态核、贝叶斯实验设计 | S/A：姿态核与预算设计；当前小误差切空间与全SO3建模应区分 | 方法、核合法性与机器人实验；需要复查代码/采样成本；已读：§I—VI；核正定性反例、方法、仿真/实机、结论 |
| [Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood](https://doi.org/10.1093/bioinformatics/btp358)；Andreas Raue; Clemens Kreutz; Thomas Maiwald; Julie Bachmann; Marcel Schilling; Ursula Klingmüller; Jens Timmer；2009；Bioinformatics 25(15):1923–1929；正式发表 | S | 区别结构与实际可辨识性；剖面似然/平坦方向 | [推断] 对各support预算/观测mask分别做秩、条件数及剖面似然；重复次数增加不能消除结构零空间。 | 当前仅公开摘要及索引；阅读全文后再选数值实现；已读：公开摘要；全文索引中的讨论及结果表1 |
| [Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://proceedings.mlr.press/v97/locatello19a.html)；Francesco Locatello; Stefan Bauer; Mario Lucic; Gunnar Rätsch; Sylvain Gelly; Bernhard Schölkopf; Olivier Bachem；2019；ICML; PMLR 97:4114–4124；正式发表 | S | 防止把重建或解耦指标当物理真值；无额外结构的一般不可辨识反例 | [推断] 总误差闭合、潜变量互不相关或重建好都不足证明G/E物理正确；必须补标签、锚点、结构或干预证据。 | 定理及大规模实证；关注假设范围而非复现所有视觉实验；已读：Introduction；理论部分；Experiments；Discussion |
| [Variational Autoencoders and Nonlinear ICA: A Unifying Framework](https://proceedings.mlr.press/v108/khemakhem20a.html)；Ilyes Khemakhem; Diederik P. Kingma; Ricardo Pio Monti; Aapo Hyvärinen；2020；AISTATS; PMLR 108:2207–2217；正式发表 | S | 明确辅助变量可辨识条件；单射、充分变化、允许等价类 | [推断] S级理论审查：逐项验证单射/激励/等价类；iVAE结构只列备选，不能代替物理可观测性。 | 定理1–3、附录与合成恢复；代码仅在假设匹配时研究；已读：定理1–4；实验；附录讨论 |
| [Nonlinear blind source separation exploiting spatial nonstationarity](https://doi.org/10.1016/j.ins.2024.120365)；Mika Sipilä; Klaus Nordhausen; Sara Taskinen；2024；Information Sciences 665:120365；正式发表2024-04；本次实际阅读的是项目已有arXiv v2（2023-12-20），不是最终期刊排版PDF | A | 空间非平稳与可辨识性直接相邻；分区方差变化的spatial iVAE | [推断] 空间随机场与可辨潜表示的直接桥梁，A级理论/边界阅读、B级待验证方法；当前R平稳同核且位置各轴等方差，不提供本文所需空间方差变化，潜场也不是GE物理标签。SHAP贡献不同于项目基于真实物理机制开关的Shapley标签。 | 方法/定理、合成与地化实验；不能把当前平稳R视为满足假设；已读：§1–3假设与iVAE；§4 scaled MASHAP；§5六模拟；§6真实地化/10折；§7–8结论局限 |
| [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/)；Carl Edward Rasmussen; Christopher K. I. Williams；2006；MIT Press；正式发表 | S | 当前R机制的精确概率参照；联合高斯条件化与核参数不确定性 | R同场后验与新场先验的基线 | 第2章及核章节；无须先上复杂深度模型；已读：第2章PDF pp.1–12，§2.1–2.4 |
| [Multi-task Gaussian Process Prediction](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf)；Edwin V. Bonilla; Kian Ming A. Chai; Christopher K. I. Williams；2007；NIPS 20；正式发表 | S | 跨轴与跨构型协方差的区别；多任务可分离核与迁移消失条件 | 6D R与跨构型联合，不能将latent因子命名为物理来源 | 模型、autokrigeability分析与实验；同网格无噪声时跨输出收益可能消失；已读：PDF pp.2–4 §2–3；p7 Fig1/Table1 |
| [Practical Heteroscedastic Gaussian Process Modeling for Large Simulation Experiments](https://doi.org/10.1080/10618600.2018.1458625)；Mickaël Binois; Robert B. Gramacy; Mike Ludkovski；2018；Journal of Computational and Graphical Statistics 27(4):808–821；正式发表 | A | 重复测量统计共享与噪声学习；压缩重复统计、异方差GP | 借鉴重复汇聚，不能照搬独立噪声似然 | 似然/Woodbury与重复实验；必须先改写相关场似然，不能直接套独立噪声；已读：arXiv PDF pp.3–4,9,18,20,23；§2–5 |
| [Faithful Heteroscedastic Regression with Neural Networks](https://proceedings.mlr.press/v206/stirn23a.html)；Andrew Stirn; Hans-Hermann Wessels; Megan Schertzer; Laura Pereira; Neville E. Sanjana; David A. Knowles；2023；AISTATS; PMLR 206:5593–5613；正式发表 | S | 均值与方差联合学习的真实失败机制；faithful训练的明确均值保证 | 概率扩展的均值保全基线；对总量/分量分别检查 | 定理1/2及消融；与标准NLL和β-NLL同容量比较，非校准保证；已读：PDF pp.1–6；Definition1–2, Theorem1, Eq5, §3.1–3.2 |
| [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437)；Tilmann Gneiting; Adrian E. Raftery；2007；Journal of the American Statistical Association 102(477):359–378；正式发表 | S | 概率目标与评价的理论依据；严格适当评分、CRPS/能量分数 | NLL/CRPS/ES/区间评分基础 | 定义、适当性定理与多变量评分；理论方法可直接作为评价储备；已读：PDF p7 §4.1及全文公式定向核查 |
| [Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities](https://doi.org/10.1175/MWR-D-14-00269.1)；Michael Scheuerer; Thomas M. Hamill；2015；Monthly Weather Review 143(4):1321–1334；正式发表 | A | 边际分布好却空间依赖错误的诊断；变差分数 | R空间依赖专门评分，避免仅逐点PICP | 理论限制及相关错误实验；必须同均值/ES联合使用；已读：PDF pp.3,5；Eq3–4和§3 |
| [In Search of Lost Domain Generalization](https://openreview.net/forum?id=lQdXeXDoWtI)；Ishaan Gulrajani; David Lopez-Paz；2021；ICLR 2021；正式会议论文；本地全文为2020 arXiv v1，最终会议版题录独立核验 | S | 防止以不公平模型选择制造泛化收益；域留出、等预算超参选择与强ERM | 推断：跨结构留出、源域验证、等预算强 ERM 必须先建立；优先级 S | 实验协议和模型选择；先复核本项目划分，再选DG算法；已读：Introduction；模型选择规则；实验协议；结果与讨论；v1附录 |
| [Robust prediction under missingness shifts](https://arxiv.org/abs/2406.16484)；Patrick Rockenschaub; Zhicong Xian; Alireza Zamanian; Marta Piperno; Octavia-Andreea Ciora; Elisabeth Pachl; Narges Ahmidi；2024；arXiv；预印本；未核实正式接收；不能将匿名under-review稿当ICLR发表 | A | 区分缺失数量和缺失机制偏移；NeuMISE及缺失机制假设 | 推断：预算档位改变与元数据缺失机制改变应分别设实验；评估“信息更多反而更差”及掩码捷径，A | 理论、MAR/MNAR反例与实验；仅预印本，不能给一般缺失鲁棒保证；已读：Introduction；缺失偏移命题；NeuMISE；模拟与半合成实验；讨论 |
| [Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design](https://proceedings.mlr.press/v139/foster21a.html)；Adam Foster; Desi R. Ivanova; Ilyas Malik; Tom Rainforth；2021；ICML 2021, PMLR 139；正式会议论文 | A | 观测数量之外的信息价值；序贯EIG与摊销设计 | 推断：优先研究物理参数 Fisher/敏感度与EIG，区分更多构型、更多负载、更多独立重复的价值；冻结预算基准之后再比较主动采样 | 定理、模型错配与时间成本；后续支线才能改变冻结支持协议；已读：Introduction；EIG分解；sPCE理论；实验/时延 |
| [Distribution-free inference with hierarchical data](https://doi.org/10.1145/3786352)；Yonghoon Lee; Rina Foygel Barber; Rebecca Willett；2026；ACM Journal of Data Science（online 2026-03-19）；正式在线发表2026；全文阅读版本为作者2025-08-02 v4，初稿2023 | S | 安装/场内相关下的统计单位；HCP/HCP²与新组支持条件 | 推断：S级阅读，定义独立校准单位首要参考。按安装或更高结构簇聚合分数可借鉴，但需要证明/检验相应部署抽样假设 | 定理、Remark1和重复结构；最终期刊版与所读作者稿差异待逐字复核；已读：Introduction；hierarchical exchangeability；HCP定理；Remark1；HCP²；Lorenz96实验 |
| [Conformal Prediction for Hierarchical Data](https://arxiv.org/abs/2411.13479)；Guillaume Principato; Gilles Stoltz; Yvenn Amara-Ouali; Yannig Goude; Bachir Hamrouche; Jean-Michel Poggi；2026；Transactions on Machine Learning Research, May 2026；正式期刊论文2026；初稿2024，已读v4 2026-05-27首页注明TMLR | A | 总量与分量概率区域一致性；线性输出协调及联合区域 | 推断：A/B级总误差与G/E/R联合置信集约束；须在同一左平凡化chart中审查线性闭合，不能把Cartesian加法和SE(3)混同 | 方法及WLS/MinT消融；已硬闭合模型可能无需投影；已读：Introduction；投影方法；覆盖/体积理论；合成实验；估计误差讨论 |
| [Generalized Hierarchical Conformal Prediction](https://arxiv.org/abs/2608.15500)；Soham Mallick; Eric Tchetgen Tchetgen; Edgar Dobriban; Yonghoon Lee；2026；arXiv；预印本2026-08-16 v1；未核实正式接收 | A | 2026支持条件化组级覆盖理论；不等组规模与新组支持的对称构造 | 推断：A级最新理论阅读但本项目直接应用B；值得研究“同场支持条件化后按独立安装校准”的专门构造，先证明对称性与交换性 | 定理2.1 A1–A3及补充；空间相关固定网格不在现成保证内，先研究条件；已读：Introduction；A1–A3；Algorithm1；定理2.1；实验；附录与HCP比较 |
| [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf)；Anastasios N. Angelopoulos; Stephen Bates; Adam Fisch; Lihua Lei; Tal Schuster；2024；ICLR 2024；正式会议论文 | A | 把可信度转成可检验风险目标；有界单调损失的风险控制 | 推断：A/S级将位姿超差风险、请求补充测量规则形式化；先固定损失和统计单位再做校准 | 定理、反例及补测/拒绝规则适配；不要直接套任意选择策略；已读：Introduction；Algorithm1；定理及近紧界；非单调反例；应用 |

## 表14：研究空白与潜在创新点

“尚未找到”限定于本次检索和核验语料，不是全球不存在的证明。

| 问题 | 文献/项目已解决或部分解决 | 仍有不足或待确认 | 可形成的研究问题与证据要求 |
|---|---|---|---|
| 总量与多源联合 | 多源物理标定已有；V8/V9也以分量之和构成总量；见表2/5 | 多物理项共存不等于各来源贡献真实唯一；现场缺分量标签 | 比较总量相近而归因不同的模型，采用独立干预与参数规约验证 |
| 可辨识性 | 运动学冗余消除、局部Jacobian/Fisher、iVAE辅助变量定理各有严格适用域 | 全局结构可辨识、有限样本可估计、神经表征语义是不同层次 | 给出结构/观测预算下可辨参数组合及不可辨方向；不承诺恢复所有隐藏参数 |
| 系统性与随机性 | 概率回归、GP、重复统计与后验积分成熟 | 平滑单场R可吸收G/E；普通残差学习不自动分清来源 | 证明或测量重复/负载干预如何收缩混淆，并保留来源后验相关 |
| 空间相关随机误差 | 空间统计已有成熟理论；当前R生成即该类模型 | 机器人预测论文常只报点误差/逐点区间，缺少独立重复场的联合校准 | 同场条件预测与新场风险量化统一评价；不能把已知核的合成恢复包装为未知机制突破 |
| 跨结构泛化 | 名义几何条件化、结构表示、共享核/模型可提供工具 | 两台机器人各自训练不等于未见结构迁移；关节归一坐标的同距不代表相同物理效应 | 按结构簇留出，区分尺度变化、拓扑/轴布局变化和机制变化；几何表示与纯q/型号ID消融 |
| 不完整观测 | mask学习、集合支持、缺失机制建模已有；项目已定义6档可见条件 | mask不能解除刚度零激励/几何规范；MNAR部署也不由随机mask训练保证 | 研究信息价值与可辨识边界，按预算提供区间或拒绝，而非假装缺失量已知 |
| 分布偏移可信性 | DG/DRO/共形提供受条件约束的理论工具 | 无任意未知机制偏移下同时锐利且分布无关的通用覆盖；V9已有失覆盖实例 | 把偏移类别、支持信息和保证对象写入协议；报告最差结构/机制覆盖与拒绝代价 |
| 真实分量验证 | 机器人标定可借仪器、负载和温度干预；项目真实数据已有总位置锚定 | 当前真实资料没有G/E/R独立真值与完整姿态重复场 | 先提出可实行的测量设计和仿真反证，再谈真实分解可信性 |
| 联合三任务的相似性 | 部分研究覆盖物理多源+总量，部分覆盖总量+UQ | 是否同时实现本项目的结构OOD、预算缺失、可辨来源、空间R联合校准，需逐篇证据；不能由标题推定 | 创新候选是明确条件下的联合推断与评价证据，而不是三头网络本身 |
| 方差优化与多任务冲突 | β-NLL、faithful、梯度冲突方法已说明部分训练问题 [X27](https://openreview.net/forum?id=aPOpXlnV1T)、[X28](https://proceedings.mlr.press/v206/stirn23a.html)；表7 | 修复优化并不修复不可辨识、核错设或缺失机制 | 将优化收益与物理识别收益分开消融，避免方差头通过吞掉系统误差降低NLL |

## 表15：面向本项目的技术储备优先级

S=必须重点研究；A=强烈建议深入；B=有明确触发条件再用；C=暂不作为主线。本表不指定网络层数、分支数或完整算法。

| 研究环节 | 推荐关注技术 | 代表依据 | 推荐原因/能解决的问题 | 预期收益（待验证） | 适用前提 | 潜在风险 | 优先级 |
|---|---|---|---|---|---|---|---|
| 任务目标与坐标 | 条件信息集、SE(3)左图与TCP推前、均值/实现分离 | 实际observations.py；[X20](https://gaussianprocess.org/gpml/)、[X29](https://doi.org/10.1198/016214506000001437)；表1/11 | 明确到底预测什么随机变量 | 评价不再混淆图坐标、位置差与均值 | 保持现有定义和单位 | 偷换标签可产生虚假提升 | S |
| G/E可辨识性 | 最小参数规约、响应秩/零空间、负载及姿态干预、profile/posterior诊断 | 项目v5.1辨识报告；[D24](https://doi.org/10.1109/TASE.2023.3328835)、[D25](https://arxiv.org/abs/2601.16638)、[X01](https://doi.org/10.1093/bioinformatics/btp358)、[X05](https://proceedings.mlr.press/v108/khemakhem20a.html) | 从观测决定能识别哪些组合 | 发现低预算和缺姿态时不可恢复部分 | 足够独立激励与可靠名义几何 | 先验/正则“选一个解”被误称唯一真解 | S |
| R联合概率基线 | 多输出可分离Matérn GP，显式区分同场/新场 | [X20](https://gaussianprocess.org/gpml/)、[X21](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf) | 直接对应当前生成机制 | 可解释均值、边际与跨查询协方差 | 同场对应与核假设可审计 | 用真实核oracle冒充可部署学习；真实机制未验证 | S |
| 总量与分量一致性 | 在既定图坐标约束求和、机械模型与残差联合推断 | V9实际联合机械–GP；[D24](https://doi.org/10.1109/TASE.2023.3328835)、[D25](https://arxiv.org/abs/2601.16638)、[X57](https://arxiv.org/abs/2411.13479) | 把总量与来源联系起来 | 减少自由输出不闭合 | 标签交互分摊约定明确 | 硬闭合仍可能允许在来源函数族/约束内转移贡献 | S |
| 可信评价 | 适当评分+空间变差分数+安装聚类覆盖 | [X29](https://doi.org/10.1198/016214506000001437)、[X30](https://doi.org/10.1175/MWR-D-14-00269.1)、[X53](https://doi.org/10.1145/3786352) | 检测“方差对、相关错”和区间虚宽 | 避免仅RMSE或PICP结论 | 独立安装校准/测试、固定查询 | 高维样本评分不稳定，VS不检测共同偏差 | S |
| 有限支持预算 | 集合条件化/神经过程与物理信息设计，重复-覆盖取舍 | [X48](https://proceedings.mlr.press/v80/garnelo18a.html)、[X49](https://proceedings.mlr.press/v139/foster21a.html)、[X53](https://doi.org/10.1145/3786352)、[X59](https://arxiv.org/abs/2608.15500)；[X22](https://doi.org/10.1080/10618600.2018.1458625) | 多档支持数和缺失下利用证据 | 为“多测一次还是换构型”提供依据 | 按真实行成本与同场关系设计 | 条件独立解码漏掉联合R；主动采样破坏原校准假设 | A |
| 跨结构 | 名义运动学/几何条件化、结构共享表示、结构簇留出 | [X15](https://proceedings.mlr.press/v80/sanchez-gonzalez18a.html)、[X16](https://proceedings.mlr.press/v283/xie25a.html)、[X42](https://openreview.net/forum?id=lQdXeXDoWtI)；项目实际43/65型拆分 | 将结构变化与机制变化拆开 | 减少型号记忆，发现外推边界 | 结构描述确实可用 | 仅q归一化不保证物理等价；过强物理先验也会错设 | A |
| 缺失信息 | 显式mask、NeuMiss/NeuMISE、缺失机制分层评估 | [X46](https://proceedings.neurips.cc/paper/2020/hash/42ae1544956fbe6e09242e6cd752444c-Abstract.html)、[X47](https://arxiv.org/abs/2406.16484) | 避免0负载与未知负载混淆 | 稳定支持条件预测 | 训练覆盖相应缺失机制 | MCAR模拟不能代表MNAR；补全点值需传播不确定性 | A |
| 认知不确定性 | 机械参数后验、小规模deep ensemble、MC dropout作对照 | [X24](https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf)、[X25](https://proceedings.neurips.cc/paper/2017/hash/2650d6089a6d640c5e85b2b88265dc2b-Abstract.html)、[X26](https://proceedings.mlr.press/v48/gal16.html) | 表征数据不足与模型差异 | 支持选择与风险排序 | 似然和训练分组合理 | 共享错设导致假自信；不要求作为新增公开头 | A |
| 方差学习 | 常方差→异方差对照，faithful/β-NLL | [X27](https://openreview.net/forum?id=aPOpXlnV1T)、[X28](https://proceedings.mlr.press/v206/stirn23a.html) | 防均值学习被大方差压制 | 保持总量/分量精度同时建概率 | 先区分图坐标先验与TCP异方差 | 训练修正无OOD覆盖保证；β-NLL权重不是纯似然 | A |
| 分布偏移 | 强ERM/物理基线、GroupDRO、机制分层、风险控制 | [X42](https://openreview.net/forum?id=lQdXeXDoWtI)、[X43](https://arxiv.org/abs/1911.08731)、[X51](https://proceedings.neurips.cc/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)、[X52](https://doi.org/10.1214/23-AOS2276)、[X55](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf) | 先建立明确偏移目标再选工具 | 控制最弱结构/预算表现 | 环境标签/偏移集合有意义 | 强制不变可能删除真实结构和负载效应 | A |
| 统计校准 | 安装层/嵌套数据共形、同时多输出区域、支持条件校准 | [X53](https://doi.org/10.1145/3786352)、[X57](https://arxiv.org/abs/2411.13479)、[X59](https://arxiv.org/abs/2608.15500) | 给指定目标对象的覆盖 | 将模型概率与经验保障分开 | 校准单位交换性或明确替代条件 | 用行级随机切分会虚增样本；不能自动保证任意OOD | S |
| 非高斯与非平稳R | MDN/Student-t、非平稳多输出过程、Neural Diffusion Process | [X31](https://proceedings.mlr.press/v202/dutordoir23a.html)、[X33](https://arxiv.org/abs/2602.16146v2)、[X34](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/) | 真实残差出现厚尾/多峰/非平稳时扩展 | 降低分布错设 | 足够独立场和真实证据 | 当前Gaussian机制不需要；新预印本尚待更多检验 | B |
| 大规模概率推断 | 诱导点、2025更紧变分界、Vecchia+方差积分 | [X23](https://proceedings.mlr.press/v5/titsias09a.html)、[X36](https://proceedings.mlr.press/v267/titsias25a.html)、[X37](https://arxiv.org/abs/2507.07815v2) | 大支持/多安装共享学习的计算瓶颈 | 在校准可接受时降低成本 | 先有精确400点参照并量化近似偏差 | 稀疏化可抬高噪声、损失长相关；MCMC成本 | B |
| 多任务冲突 | PCGrad/CAGrad/Nash-MTL等与无共享对照 | [X10](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)、[X11](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html)、[X12](https://proceedings.mlr.press/v162/navon22a.html)、[X13](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b2fe1ee8d936ac08dd26f2ff58986c8f-Abstract.html)、[X14](https://proceedings.iclr.cc/paper_files/paper/2025/hash/94e85561a342de88b559b72c9b29f638-Abstract-Conference.html)、[X17](https://arxiv.org/abs/2609.01558) | 当确有共享梯度冲突时协调 | 减少某源改善另一源退化 | 先量化每任务梯度/性能冲突 | 梯度冲突与结构不可辨识不同；调参成本 | B |
| 因果机制 | 受控负载/源开关作为干预，识别前提满足再用因果表示 | [X06](https://proceedings.neurips.cc/paper_files/paper/2022/hash/fa567e2b2c870f8f09a87b6e73370869-Abstract-Conference.html)、[X07](https://papers.neurips.cc/paper_files/paper/2023/hash/97fe251c25b6f99a2a23b330a75b11d4-Abstract-Conference.html)、[X08](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ca70528fb11dc8086c6a623da9f3fee6-Abstract-Conference.html)、[X09](https://proceedings.mlr.press/v323/baumgartner26a.html) | 支持“真实来源”而非相关分组 | 强化迁移与归因证据 | 干预定义、独立机制/充分环境等前提 | 不能把Shapley分摊或普通监督包装成因果发现 | B |
| 不作为当前主线 | 无约束隐空间分解、单次新场确定性恢复、全网络证据化、无诊断扩散融合 | [X03](https://proceedings.mlr.press/v97/locatello19a.html)、[X05](https://proceedings.mlr.press/v108/khemakhem20a.html)、[X31](https://proceedings.mlr.press/v202/dutordoir23a.html)、[X32](https://papers.nips.cc/paper_files/paper/2024/hash/c3177be226ee12e34d6ba3b5e6fe6a5b-Abstract-Conference.html) | 这些工具未直接解除当前核心限制 | 节约验证资源 | 将来有明确新证据可重新评估 | 热门名称代替物理意义/理论假设 | C |

## 表16：最终研究建议与待验证假设

| 编号 | 待验证研究假设 | 理论/文献或代码依据 | 所需实验（本任务不执行） | 对方法设计的影响 | 优先级 |
|---|---|---|---|---|---|
| H01 | 新独立重复左图R的最优平方损失点预测为0，但同场支持下通常非零 | 当前zero-mean GP；表11条件期望；[X20](https://gaussianprocess.org/gpml/) | 固定GE、同场/独立场配对；比较0、均值条件化、完整分布oracle | 保留R条件均值，把概率预测作为核心；不取消同场点预测 | S |
| H02 | G/E与R的单场混淆可被重复/负载/姿态信息降低，但结构零方向不能靠更多同类样本解除 | 项目秩35/36、R空间重叠；表8 | 预算×重复策略×负载×姿态mask；SVD、后验相关、源反事实 | 输出/评价可辨参数组合与不确定性，避免过度物理解释 | S |
| H03 | 单纯总量闭合不足以保证来源正确 | $G+h,E-h,R$在允许函数族/约束内可同总量；[D25](https://arxiv.org/abs/2601.16638)、[X03](https://proceedings.mlr.press/v97/locatello19a.html)、[X05](https://proceedings.mlr.press/v108/khemakhem20a.html) | 在等总量精度下比较各源误差、相互抵消与干预矩阵 | 必须保留独立分量监督/反事实审计 | S |
| H04 | 当前图坐标常方差核足以解释基础R，TCP异方差主要可来自几何传播 | 实际冻结对角Σ和SE(3)推前 | 图坐标常方差/自由异方差/物理传播三组；位置姿态联合评分 | 不预设必须有异方差网络头 | S |
| H05 | 仅3重复时自由6×6/非高斯逐点估计不稳定，层级结构或收缩更可靠 | 协方差秩≤2；[X22](https://doi.org/10.1080/10618600.2018.1458625)、[X37](https://arxiv.org/abs/2507.07815v2) | 重复数学习曲线、跨安装共享强度、已知协方差恢复 | 先少参数模型，再证实复杂度收益 | S |
| H06 | 真实R的空间相关、跨负载共享和总体零均值未必同时成立 | 这些仅是当前冻结生成机制的假设 | 独立重复扫场、负载顺序随机化、同q跨载荷、仪器独立重复；测量成本预评估 | 决定同场任务能否在现场成立及核/噪声是否扩展 | S |
| H07 | 位置-姿态联合协方差在真实TCP或后验中有价值，图坐标先验交叉项未必需要 | [X21](https://papers.nips.cc/paper_files/paper/2007/file/66368270ffd51418ec58bd793f2d9b1b-Paper.pdf)与坐标传播 | 对角/满协方差/低秩块对照，含空间联合评分和缺姿态条件 | 保留分析能力，依据证据决定输出参数化 | A |
| H08 | 预测分布联合评分可揭示逐点覆盖遗漏的空间错误 | [X29](https://doi.org/10.1198/016214506000001437)、[X30](https://doi.org/10.1175/MWR-D-14-00269.1) | 保持所有单点边际不变，打乱场相关；比较ES、VS、整场覆盖 | 把联合校准作为可信性核心证据 | S |
| H09 | 物理条件化可改善结构OOD，但不能自动抵抗R机制偏移 | 项目V9谱场/M-800失覆盖；表9 | 结构变化与机制变化独立交叉设计，含同场/新场与固定支持成本 | 区分结构泛化模块与机制不确定性 | S |
| H10 | 显式mask和缺失机制训练比简单均值填补稳定，仍有不可辨边界 | NeuMiss/NeuMISE；表8 | MCAR模拟、结构性缺失、观测依赖缺失分别评估，保持查询隔离 | 先满足现有信息预算，补全需传播不确定性 | A |
| H11 | 方差优化可能吞掉G/E系统误差，faithful有助保持均值但不能代替来源识别 | [X27](https://openreview.net/forum?id=aPOpXlnV1T)、[X28](https://proceedings.mlr.press/v206/stirn23a.html) | 同均值子网络、相同随机种子/训练预算；标准NLL/β-NLL/faithful；来源与UQ同时评价 | 均值不退化作为概率建模验收项 | A |
| H12 | 认知不确定性应随更多独立安装/支持减少，且对机制错设未必可靠 | [X24](https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf)、[X25](https://proceedings.neurips.cc/paper/2017/hash/2650d6089a6d640c5e85b2b88265dc2b-Abstract.html)、[X26](https://proceedings.mlr.press/v48/gal16.html)、[X32](https://papers.nips.cc/paper_files/paper/2024/hash/c3177be226ee12e34d6ba3b5e6fe6a5b-Abstract-Conference.html) | 训练安装量×支持预算、模型集成差异、OOD过度自信、区间覆盖 | 可作诊断/选择指标，不预先承诺单独公共输出 | A |
| H13 | 安装层校准比行级校准更符合本项目目标，新结构仍需额外假设/校准 | 表10分层/非交换共形 | 比较行、安装、结构簇划分；随机query与整场覆盖；校准样本量曲线 | 保证对象写入方法声明，禁止伪独立扩大样本 | S |
| H14 | 固定总成本下，重复次数与空间覆盖存在任务依赖最优取舍 | [X22](https://doi.org/10.1080/10618600.2018.1458625)、R1/R2/R3协议 | 同b同查询，分别测GE均值、同场R与新场风险；统计唯一q/负载/场数量 | 为后续观测选择提供依据，不修改当前冻结预算 | A |
| H15 | 更复杂生成分布/因果表示/测试时训练未必优于物理+GP+校准基线 | [X31](https://proceedings.mlr.press/v202/dutordoir23a.html)、[X33](https://arxiv.org/abs/2602.16146v2)；表8/9 | 逐项增加复杂度，固定数据与计算，做最弱来源/最坏域/成本消融 | 只有解决被确认的缺陷才纳入最终结构 | B |

### 验收问题决策表

| 用户问题 | 本次研究判断 |
|---|---|
| 是否已有高度相似工作 | 有多源物理标定、机制+残差学习和总量UQ的近邻；在本次已核验语料中，尚未确认完整覆盖“结构变化+不完整支持+G/E可辨识+独立重复空间R+OOD校准”的同一研究。不得据此宣称全球首创 |
| 前人如何预测/分解 | 总量用标定物理模型、ANN/SVR/GP或物理残差；真正分解依赖可解释参数化、外部测量、干预/激励或模型约束；多输出、特征重要性和统计分组不自动算物理分解 |
| 是否有总量+分解+随机量化三任务 | 见表3逐篇P5严格统计；即使有多源参数误差条，也需检验是否是随机实现分布及联合空间量化，不能混同 |
| 哪些方法优先 | 物理可辨识性与实验设计、多输出随机场、均值/方差优化、结构条件化、分层校准；优先级见表15 |
| R是否应改概率建模 | 有充分理由研究分布与协方差；不是删掉点均值，更不是认定历史V8/V9预测了单次随机值。新场以均值+分布为目标，同场以条件均值+条件联合分布为目标 |
| 如何处理G/E/R混淆 | 先明确参数规约和标签分摊，再用重复/负载/姿态/部分物理锚定，报告局部秩与后验歧义；不可辨时允许区间/部分识别 |
| 如何跨结构 | 以名义几何与运动学表达条件化，按结构簇留出，分开结构与机制偏移；不能以多机器人分别拟合代替跨结构实验 |
| 如何缺失/OOD | mask机制、支持集合、信息价值诊断与最坏域评估；必要时补测/拒绝。TTA只在目标证据与目标函数可信时研究 |
| 如何评可信 | 合理评分、单点/联合/整场覆盖和宽度、安装/结构聚类不确定性、偏移失效、选择性风险、成本同时报告 |
| 下一步先读什么 | KEY_PAPERS.md中的S级物理近邻、可辨识理论、GP条件化、faithful与分层共形；先建立可被反证的假设，不先定最终网络 |

## 交付核验与研究问题覆盖

| 检查 | 结果/报告位置 |
| --- | --- |
| 项目定义与保护 | 表1按源码/冻结协议分版本；Git新增仅4份本任务文档，未提交推送。 |
| 九条跨领域主线 | 辨识/潜变量X01–X09/X19；概率X22/X27–X35；随机场X20/X21/X23/X31/X33/X36；Bayes X24–X26/X37；DG X41–X45；缺失/预算X46–X50；多任务X10–X18；因果X06–X09；可信X51–X59。 |
| R方案完整性 | 表11a/b按A–H涵盖14维比较，11.1–11.4推导期望、交叉协方差、非高斯、同场/新场、少重复和SE(3)坐标；表16给可证伪假设。 |
| 题录/DOI复核 | 83条ID唯一；35条期刊/会议DOI与Crossref题名匹配，5条arXiv/DataCite DOI只记预印本标识，43条依正式会议/作者原始链接且不编造DOI。完整作者和状态见CSV。 |
| 实验数字 | 仅从已读表格/正文/明确摘要摘录；D01区分ANFIS前后，D08为99%目标区间，D25重复性去热漂移条件，X33两输出95%区间覆盖.95/.92等均保留限制；详见检索日志最终审计。 |
| 证据不足 | 直接文献含6篇部分正文、6篇摘要；X01/X02及X35证据有限。它们能提示研究方向，不能支撑未读定理/消融/新颖性排他断言。 |
| 检索边界 | 复用本地库并多组关键词、前后向引文扩展；没有订阅Web of Science或假称检索全部命中；无完整可导出总体分母，故不伪造PRISMA流量或系统穷尽证明。 |
