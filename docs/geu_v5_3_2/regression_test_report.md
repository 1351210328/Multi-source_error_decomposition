# v5.3.2 回归测试报告

| 检查 | 状态 | 说明 |
|---|---|---|
| explicit r_length propagation | PASS | [0.3, 0.36, 0.42, 0.48, 0.54, 0.6] |
| 65 covariance entries | PASS | 65 |
| actual candidate search | PASS | 80 actual UR5 candidates, all solver PASS |
| parameter sensitivity | PASS | actual RMS changes across sG/sE candidates |
| real target changes selection | PASS | real loss differs across candidates |
| direct frozen manifest | PASS | split_manifest_v531 used directly |
| expanded validation coverage | PASS | 65/65, 260/260 |
| equal model R ratio | PASS | 0.1918479363635734 |
| model R cap | PASS | LR Mate 200iD/7L=0.2607890342573109 |
| UR5 real metrics | PASS | selected candidate within 20% |
| production remains gated | PASS | formal generation not started |
