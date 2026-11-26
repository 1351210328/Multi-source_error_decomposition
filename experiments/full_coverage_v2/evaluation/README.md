# 全量覆盖阶段的实机开发与历史测试复验

每个候选在同一组真实记录上使用固定权重。UR5、KR210 R2700-2、KR210 R3100、KR240 R3330的开发查询条数依次为109、151、53、34。8、16、32、64条支持记录各抽5组，种子为17、29、41、53、67。上一阶段的真实测试已评分，后续锁定模型再次使用该分区时统一标记为历史基准复验。可追溯的新增独立安装观测目前为零。

## 指标与来源

- 每个机器人和预算分别给出XYZ单轴MAE、三轴宏均值、位置向量RMSE和95%分位。论文原表和同预算GTPN五次支持抽样经过逐份记录核对。
- 64条预算的实机开发资格按研究根目录的 real_selection_rule.md 执行。每机型需同时通过第一篇论文点值的110%和同预算GTPN单初始化及五初始化集成两者较优点值的110%。四台均须满足。
- 每次评估对比同支持GTPN、固定强机理预测器和上一阶段选择的v012。64条支持还比较GTPN五初始化集成，成对区间沿用固定抽样种子和查询姿态组的10,000次重抽。
- 记录安装、关节、负载、未知项相对旧v012的查询级位置向量变化和旋转向量变化。既有实机只有总XYZ真值，所以这些值描述预测分配移动。复验不会生成新的来源真值。
- 原实机划分来自 evaluation/v001/manifest.json，近邻分组阈值为每个关节0.5°，考虑回绕和传递闭包。R3330保留原68条测试，R3100保留原文件分层。R3100另有10条狭窄范围辅助记录和21条隔离记录。现有证据只允许将这些记录视作原采集的一部分。

## 服务器入口

从项目根目录使用实验室 genshin 环境。候选登记复制Python源文件、权重和可选训练证据，生成包含逐文件SHA256的独立快照。默认接口为 SceneModel，替代加载插件可通过 `--loader 文件.py` 声明，需提供 `load(model_dir, checkpoint)`，返回的PyTorch模块接收公开输入并输出 `total[Q,6]`、`parts[Q,4,6]`。每种来源顺序固定为安装、关节、负载、未知。插件的运行依赖需存在于已登记快照或冻结运行环境中。

```bash
E=experiments/full_coverage_v2/evaluation
scripts/network_python "$E/evaluate.py" protocol
scripts/network_python "$E/evaluate.py" register candidate_name \
  --model-dir /path/to/training/code --checkpoint /path/to/training/best.pt \
  --training-proof /path/to/coverage_audit.json
scripts/network_python "$E/evaluate.py" development candidate_name
```

四台机型×四种预算×5个支持种子共80个单元，代码逐单元原子提交并验证内容哈希，支持断点续跑。每个候选的汇总位于 `development/<candidate>/finished.json`。原冻结模型相同输入回放的最大总量和来源数值差均为0，证据位于 `development/original_v012_s41/`。

正式复验前由研究者固定唯一候选，并在研究根目录写入 `selected_real_retest.json`，绑定候选名、权重哈希、登记快照哈希、已完成开发汇总哈希、选择规则哈希和 `confirm_retest=true`。入口逐项检查后才打开历史测试查询，复验只接受一个候选。

```bash
scripts/network_python "$E/evaluate.py" retest candidate_name
```

## 支持姿态稳健对照

`robust_support.py` 可以包裹一个接受公开任务、返回XYZ总位置预测的函数。在每个支持集内，以六轴指令0.5°邻域的连通分量为姿态组，固定四折。对查询计算全支持估计 (f) 和四份删组估计的欧氏几何中位数 (m)，输出 (f+w(m-f))。权重从0、0.25、0.5、0.75、1中选择。对每个外折的留置支持标签，分别使用其余支持组重新构造全估计和内折几何中位数，按姿态组等权最小化阈值0.25 mm的向量Huber损失。少于4个独立支持姿态组时使用全支持估计。折的构造与权重选择只使用已测支持数据。

欧氏几何中位数通过各预测向量间的距离定义。在共同正交旋转或平移下，平滑距离和Huber损失保持相同，输出按相同坐标变换。该性质属于融合步骤，基础预测器的坐标行为需独立验证。模块可单独返回查询校正向量，跨真实来源分配该校正需要虚拟来源实验另行支持。

同预算开发对照位于 `robust_development/summary.json`。64条支持时，原机理→稳健估计的宏MAE分别为UR5 0.19846→0.19849、R2700 0.05632→0.05628、R3100 0.13530→0.13616、R3330 0.13162→0.13197 mm。R3100的配对差95%区间为−0.00037至0.00246 mm，本轮保留该方法为独立比较。可使用 `scripts/network_python "$E/robust_development.py"` 复现。
