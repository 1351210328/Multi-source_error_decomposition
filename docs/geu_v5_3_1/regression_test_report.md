# v5.3.1 回归测试报告

| 检查 | 状态 | 说明 |
|---|---|---|
| explicit protocol fields | PASS | [] |
| matern long correlation | PASS | [0.3, 0.36, 0.42, 0.48, 0.54, 0.6] |
| E scaling direction | PASS | dref increase raises compliance proxy |
| real loss is target-sensitive | PASS | independent target perturbation changes loss |
| asset freeze 65/57 and 53/12 | PASS | {"ID": 53, "OOD": 12} |
| expanded validation coverage | PASS | 65/65 models, 260/260 installs |
| R model cap | FAIL | max=0.6013874097455078 model=UR3 limit=0.275 |
| production remains blocked | PASS | full generation was not started |

参数缺失、非法或不一致时由 `parameterized_cases.load_protocol` 明确抛出异常。来源比例门禁失败，因此生产状态保持 BLOCKED。
