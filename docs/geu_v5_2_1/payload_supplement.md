# 额定载荷标量补查和 E 条件尺度

冻结快照中，40 个代表的历史参考载荷有数值，39 个为空。对 39 个空值逐一查厂商手册或产品规格，并核对型号后缀，取得 37 个对应型号的基础额定值。未使用限制工作空间的增强载荷模式。例如 FANUC R-2000iC/270F 取标准 270 kg。Meca500 R4 的 R3/R4 通用额定值为 0.5 kg，虽已补齐载荷标量，当前快照的运动质量审查仍阻断其 E 尺度。原 40 个历史数值保留各自的证据状态。新增资料与合成刚度的证据状态分开。[39 行补查、原文位置及逐轴条件结果](payload_reference_supplement.csv)

| 输入条件 | 代表数 | 计算结果 |
|---|---:|---|
| 完整运动质量、历史快照已有载荷 | 30 | 原服役条件待核实，可按当前数值候选计算 |
| 完整运动质量、此次找到制造商标量 | 35 | 补算六个扭矩上界与中档刚度中心 |
| 完整运动质量、具体变型未绑定 | 1 | Z1 的 AIR、PRO 额定条件不同，保留空值 |
| 运动质量或附件状态有缺口 | 13 | 各型号仍阻断，其中原缺载荷的 3 个中，Meca500 R4 与 xArm 6 已补齐额定标量，JACO² J2N6S300 未绑定特定工况下额定值 |

最终 **65/79** 可计算虚拟条件刚度尺度，**77/79** 有历史或本次补充的标量载荷。对新增 35 个模型，在上界逐轴计算中使用原提案的合成固定工具与偏心工况。令 a_j 为自重与测试固定工具的力矩上界，b_j 为末端每公斤附加质量增加的力矩上界。读自相同 SHA 的 `elastic_precheck_79.csv`，用最大追加质量 0.5p 计算 τ*_j = a_j + 0.5p b_j，K_mid,j = τ*_j / 0.001 rad。这里报告的中档中心为共享及关节级对数因子均为零的值。b_j 已包含候选的最大质心偏移，工具已计入 a_j。逐工况腕部力矩、载荷重心图、附件状态、动态限制、接口版本与是否可执行需要额外核验。补算记录授权范围限于数值参数审查。对 35 项工程估算未执行独立静力仿真或实机校准。[既有质量和扭矩上界](elastic_precheck_79.csv)

例如 UR3 精确匹配 CB 系列 SW3.15 手册 PDF 第 86 页的 3 kg 条目，并与 UR3e 的 500 mm 版本分别核对。Yaskawa NEX4 规格书明确列出序号 YR-N1-06VX4-C00、4 kg。Addverb 同一产品页列出 Syncro 5 和 Syncro 10 两组额定值。Unitree 的 Z1 资料列出 AIR 2 kg 与 PRO ≥3 kg；冻结资产只声明 Z1，在绑定具体变型前不取任一端值。[UR3 手册](https://s3-eu-west-1.amazonaws.com/ur-support-site/105310/99241_UR3_User_Manual_en_Global.pdf) · [UR3e 技术规格](https://www.universal-robots.com/manuals/EN/HTML/SW5_20/Content/prod-usr-man/complianceUR3e/H_g5_sections/appendix_g5/tech_spec_data.htm) · [NEX4 规格书](https://www.yaskawa.eu.com/Global%20Assets/Downloads/Brochures_Catalogues/Robotics/MOTOMAN_Robots/nex-series/Yas_2S_NEX4_E_Floor.pdf) · [Syncro 双型号规格](https://addverb.ai/collaborative-robot-syncro) · [Z1 两个变型](https://www.unitree.com/z1/)

复现命令为 `python docs/geu_v5_2_1/payload_supplement.py OUT/payload_reference_supplement.csv`。在重算 `elastic_precheck_79.csv` 与资产测量表之后执行，保留名义 FK、根资产 SHA 和可追溯的独立计算列。

