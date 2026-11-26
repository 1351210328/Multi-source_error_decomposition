# 实机开发集比较

同一固定场景的64条支持记录，五种子宏轴 MAE，单位 mm。历史文稿均值和现行同预算 GTPN 各自独立报告。该表比较开发候选。

| 方法 | UR5 | KR210 R2700-2 | KR210 R3100 | KR240 R3330 |
|---|---:|---:|---:|---:|
| 第一篇各轴正均值的均值 | 0.1866 | 0.3979 | 0.1229 | 0.1512 |
| affine_link_prior_untrained | 0.1985 | 0.0563 | 0.1353 | 0.1316 |
| geometric_ridge | 0.2547 | — | — | — |
| gtpn_five_initializations | 0.3491 | 0.8758 | 0.1661 | 0.1912 |
| gtpn_same_budget | 0.3753 | 0.8858 | 0.1689 | 0.1977 |
| hybrid_ridge | 0.2274 | — | — | — |
| kernel_ridge | 0.2809 | 0.1245 | 0.1580 | 0.1647 |
| linear_ridge | 0.3069 | 0.1643 | 0.1416 | 0.1494 |
| link_prior_untrained | 0.2054 | 0.0609 | 0.1349 | 0.1286 |
| mean | 0.7475 | 3.4202 | 0.2468 | 0.6418 |
| pilot_ablation_direct_set_total_s29_dev | 0.8044 | 3.4378 | 0.3025 | 0.7378 |
| pilot_ablation_joint_full_s29_dev | 0.2082 | 0.0738 | 0.1379 | 0.1282 |
| pilot_ablation_joint_without_component_signal_s29_dev | 0.2070 | 0.0640 | 0.1341 | 0.1282 |
| site_mlp | 0.2637 | 0.3039 | 0.1356 | 0.1417 |
| strict1_v006_fixed_s41_adaptation_scratch_conditional | 0.1996 | 0.0575 | 0.1349 | 0.1297 |
| strict1_v006_fixed_s41_adaptation_virtual_finetuned | 0.1985 | 0.0563 | 0.1333 | 0.1331 |
| strict1_v006_fixed_s41_dev | 0.1985 | 0.0563 | 0.1335 | 0.1327 |
| strict1_v006_joint_s41_adaptation_scratch_conditional | 0.1996 | 0.0575 | 0.1349 | 0.1297 |
| strict1_v006_joint_s41_adaptation_virtual_finetuned | 0.1987 | 0.0564 | 0.1331 | 0.1320 |
| strict1_v006_joint_s41_dev | 0.1987 | 0.0564 | 0.1329 | 0.1316 |
| strict1_v008_pose_kernel_s41_dev | 0.1985 | 0.0563 | 0.1341 | 0.1357 |
| v002_counterfactual_genshin_seed29_dev | 0.3187 | 0.5000 | 0.4644 | 1.0263 |
| v003_evidence_seed71_dev | 0.3105 | 0.1843 | 0.1988 | 0.2026 |
| v004_multirobot_scene_seed71_dev | 0.2459 | 0.1073 | 0.2282 | 0.2005 |
| v004_support_adaptation_scratch_conditional | 0.2014 | 0.0607 | 0.1335 | 0.1339 |
| v004_support_adaptation_virtual_finetuned | 0.2422 | 0.0909 | 0.1993 | 0.1938 |
| v005_joint_genshin_seed71_dev | 0.2888 | 0.6745 | 0.2619 | 0.3254 |
| zero | 1.1564 | 3.5088 | 0.3825 | 1.0285 |

各轴MAE、向量RMSE、范数P95、所有预算及成对区间见 `summary.csv`。种子级结果见 `seed_level.csv`。区间描述同一实测安装实例内的支持抽样与姿态组变化。
