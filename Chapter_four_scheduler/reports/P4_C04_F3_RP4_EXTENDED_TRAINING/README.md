# P4-C04-F3-RP4

本目录保存 20268411、20268413 两个随机种子的 12,000 真实物理步扩展训练、验证检查点和 48 条测试排程。

## 复现命令

在 `Chapter_four_scheduler` 根目录、`.venv-u1` 环境中运行：

```powershell
.\.venv-u1\Scripts\python.exe -m formal_benchmark.f3_rp4_run --train
.\.venv-u1\Scripts\python.exe -m formal_benchmark.f3_rp4_run --evaluate
.\.venv-u1\Scripts\python.exe -m formal_benchmark.f3_rp4_run --report
.\.venv-u1\Scripts\python.exe -m pytest -q
```

训练从 `reports/P4_C04_F3_RP2_RELEASE_GA/pretraining/<seed>/best.pt` 开始。RP3 未保存优化器、随机数和实例游标状态，因此本轮是完整重新训练，而非伪造的 6000→12000 连续续训。测试集沿用 RP2 冻结测试集，仅作阶段性诊断，不作为新的泛化结论。

主要输出：`training/<seed>/complete.json`、`validation_curves.json`、`update_metrics.csv`、`training_episode_metrics.csv`、`pairwise_comparison.csv`、`summary.csv`、`per_instance_results.csv` 和 `F3_RP4_扩展训练与收敛性验证报告.md`。
