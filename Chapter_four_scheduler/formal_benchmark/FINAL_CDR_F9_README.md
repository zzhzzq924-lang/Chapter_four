# F9冻结测试集三种MLF规则补充实验

基线PR #38 / `476dbf1aa6f7eb32414e8f2122c1fab4692a3cac`，F6来源PR #28 / `3c545117409c4b7a4efade78ea2e858c4885e272`。

```powershell
python -m pytest tests/test_final_cdr_f9.py -q
python -m formal_benchmark.run_final_cdr_f9 --all
# 可分别 --prepare / --evaluate / --report
```

正式结果在`reports/P4_C04_FINAL_CDR_F9_HOLDOUT/`：comparison.csv、per_instance.csv、stage_records.csv、summary.json、protocol.json、中文报告，以及cases下36份完整gzip JSON排程。每份包括订单分厂、阶段记录、事件、资源占用、逐步决策和真实Cmax。

配置在`configs/final_cdr_f9.json`。不修改旧dispatching_rules.py或其共享DEFINITIONS：importlib独立加载同一源文件到专属命名空间，只覆盖该副本的独立规则配置。CDR1/2与F6完全相同；新版CDR3为MLF+MWKR+ECT，旧CDR3仍为ECF+MWKR+ECT。原文件SHA与PR #28文本已经核对。

仅运行三种规则；未加载模型进行推断，也没有训练。模型文件只作SHA完整性检查。原EventEnv和独立一致性检查器实际执行并验收36/36条排程。三项专项测试通过（3 passed in 4.51s），覆盖旧规则等价性、配置隔离、MLF分厂及确定性；Python语法检查通过。

后续重复--all只核验并跳过现有排程，不产生新算法运行，已实际验证。CDR_COMPLETED.json锁定当前结果文件SHA，原七算法目录的保护SHA也在协议中，不能把补充结果写回旧冻结目录。归档提交直接包含全部36份排程文件，无需解压分片。测试实例仍从原F9文件读取，SHA沿用PR #38协议，不生成或改写测试实例。
