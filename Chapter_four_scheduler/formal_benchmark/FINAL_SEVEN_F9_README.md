# 原始七算法最终冻结结果

基线PR #37 / `ee381178782ef994d4461edc211503f30519dace`。没有训练、改算法或生成新测试集。PPO–MAPPO固定F4上层与RP4下层；F8/RP3/F9不进入本表。

```powershell
python -m formal_benchmark.run_final_seven_f9 --prepare
python -m formal_benchmark.run_final_seven_f9 --evaluate
python -m formal_benchmark.run_final_seven_f9 --report
# 或 --all；已核验记录直接跳过
python -m formal_benchmark.final_seven_archive --package
python -m formal_benchmark.final_seven_archive --restore .
```

正式目录：`reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT/`。论文表格/作图直接读取该目录的CSV/JSON。结束后`FORMAL_SEVEN_COMPLETED.json`锁定全部记录、图表和协议SHA；不得重新选模或改写。修正只能创建新目录/版本，保留本版本。

F9的GA、DE、F4共72条与CDR3额外12条通过原文件SHA直接引用，没有重跑；四个F2算法各新运行24条，七算法共168条，CDR3单独12条。归档包含引用的原始排程、12个实例及20份选定上下层权重，逐成员SHA可验证，恢复器拒绝覆盖不同内容。

F2历史权重不含显式feature_version。通过既有selection.json与best_sha256.csv、method/layer、严格张量形状、固定特征名及源代码SHA共同验证，没有捏造版本标签；直接使用原F2 system(training=False)且epsilon=0，不引入评测适配器。

进程意外终止后，已完整提交的记录会验证SHA并跳过。锁文件或未登记的原始排程代表未完成事务，程序会明确报错并保留文件，需要人工检查，不能悄悄覆盖或当作已完成。并发运行同一案例由独占锁拒绝。完成验收后任何缺失或变更都会报错。

配对统计以12个实例的两个种子均值为单位，使用双侧精确符号翻转置换检验及六次比较的Holm校正；不将24条相关运行当作24个独立实例。运行时间保留“F9历史”与“本轮新推断”的来源，不据混合计时宣称精确加速比。
