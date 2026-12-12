# P4-C04-F3-RP3

本目录保存 RP2 结果基础上的根因诊断和三种子完整 MAPPO 训练。RP2 的实例、教师轨迹、GA 和历史模型均只读使用，未被覆盖。

复现命令（项目根目录）：

```powershell
python -m formal_benchmark.f3_rp3_run --diagnose
python -m formal_benchmark.f3_rp3_run --train
python -m formal_benchmark.f3_rp3_run --evaluate
python -m formal_benchmark.f3_rp3_run --report
python -m pytest tests -q
```

训练从 `reports/P4_C04_F3_RP2_RELEASE_GA/pretraining/<seed>/best.pt` 初始化，采用 v2 36 维局部特征、原 MAPPO PPO 更新和终局 `-Cmax/reward_scale` 奖励；物理步数为 START 数量加真实时间推进次数，PASS 不计入。三个种子实际达到 6043、6030、6025 步，均覆盖 58 个厂内训练实例。

主要文件：`root_cause_report.md`、`bottleneck_diagnostics.csv`、`active_wait_diagnostics.csv`、`mode_switch_diagnostics.csv`、`counterfactual_results.json`、`training_history.csv`、`validation_results.csv`、`checkpoint_selection.json`、`summary.csv`、`per_instance_results.csv` 和 `F3_RP3_根因诊断与强化学习验证报告.md`。

RP3 测试为 RP2 冻结的 12 个实例，仅用于在模型选择后统一比较；72 条 RP3 排程和历史 B0/RP2/GA 排程均通过独立一致性检查。
