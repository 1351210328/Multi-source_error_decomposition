# 设计规范

## 深度学习研究与下一轮实验

**Phase 1 设计封版，可进入 Phase 2 开发。** [模型设计 §§5–7](DEEP_LEARNING_MODEL_DESIGN.md)规定八节点运动链与 X6a 主推理。共用 Train 真场核，按模型和模式独立估计中心误差与场交叉矩，采用统计方案 C 的近似条件高斯预测。X6b 为必做诊断。41 项假设共 42 个执行编号。十项指标、完整 V1 选权与资源门槛见[训练协议](../experiments/DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md)。

- [文献综述](../research/DEEP_LEARNING_LITERATURE_REVIEW.md) · [38 篇文献数据库](../research/DEEP_LEARNING_LITERATURE_DATABASE.csv) · [机器人证据](../research/ROBOT_EVIDENCE.md) · [集合与随机场证据](../research/SET_AND_FIELD_EVIDENCE.md)
- [实现核查与架构选择](DEEP_LEARNING_ARCHITECTURE_SELECTION.md) · [网络与联合概率接口](DEEP_LEARNING_MODEL_DESIGN.md) · [损失设计](DEEP_LEARNING_LOSS_DESIGN.md) · [消融矩阵](DEEP_LEARNING_ABLATION_DESIGN.md)
- [超参数与权重选择](../experiments/DEEP_LEARNING_HYPERPARAMETER_PROTOCOL.md) · [从研究到独立验证的路线图](../experiments/DEEP_LEARNING_DEVELOPMENT_ROADMAP.md)

## 已有设计与实验

- [多架构模型与 Validation 评价](../model_competition/README.md)

冻结设计保留原路径：[v5.3.2](../geu_v5_3_2/README.md)、[v5.3.1](../geu_v5_3_1/README.md)。数学实现保留在原目录。

- [G/E/R 模型方法研究方案](MODEL_METHOD_RESEARCH_PLAN.md) 从完整 V0 基线出发，规划来源分解、随机场联合预测和跨结构验证。
