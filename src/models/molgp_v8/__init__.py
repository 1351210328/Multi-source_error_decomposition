"""MO-LGP (v8)：构型摊销正交李代数高斯过程（Morphology-Amortized Orthogonal Lie-Algebraic GP）。

简洁、去缝合且数学自洽的统一架构：
- 精确的泛克里金（Universal-Kriging）柔度锥一致认知协方差传播（修复缺失的主项 P_qry）。
- 将内禀偶然重复定位协方差 Sigma_rep(q) 与基函数模型失配协方差 Sigma_disc 严格解耦。
- 单遍闭式 / 展开式 SE(3) 拉普拉斯-高斯-牛顿求解器（彻底移除启发式两遍在线经验贝叶斯补丁
  以及有害的小样本无运动学链边界减法补丁）。
- 纯净的单因素消融开关，支持严格的科学归因验证。
"""
from __future__ import annotations

__version__ = "8.0.0"
