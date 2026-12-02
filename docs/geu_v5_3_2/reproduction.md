# v5.3.2 复现方法

```powershell
E:\1\MyPaper\第二项工作\.research_venv\Scripts\python.exe joint_optimizer_v532.py
E:\1\MyPaper\第二项工作\.research_venv\Scripts\python.exe expanded_validation_v532.py
E:\1\MyPaper\第二项工作\.research_venv\Scripts\python.exe regression_tests_v532.py
```

优化器读取 v5.3.1 冻结清单和实际生成接口，保存全部候选及异常。扩大验证直接读取 `split_manifest_v531.json` 并校验 FK 签名和结构签名，未启动 13,000 安装正式生产。
