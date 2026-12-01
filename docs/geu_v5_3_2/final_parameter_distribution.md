# v5.3.2 最终参数分布

外层参数为 `sG=0.75`、`sE=2.25`。因此最终 `alpha=0.00020625`、`beta=0.000075 rad`、`dref=0.002655 rad`。G 仍为 30 维截断标准正态，E 仍为 `T_axis/dref*exp(a+h)`，R 旋转标准差为 `0.0001 rad`。

R 的 65 型实际协方差、目标能量和预期比例见 `r_mapping_design.csv` 与 `generation_parameter_protocol.json`。最终协议由实际选择候选生成，包含协议哈希、基准提交、随机场规则和全部型号映射。
