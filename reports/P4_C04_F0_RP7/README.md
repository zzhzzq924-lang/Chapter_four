# P4-C04-F0-RP7

本目录保存 B0 固定工作站站序与 B2 每轮循环轮换站序的受控继续训练、验证和全新测试。

## 协议

- 基线提交：`96240b1819f53861cb2226e7851e6fd0dd3d3743`（PR #17 分支）。
- B0/B2 共享 RP3 的 31 维 `QualityMAPPO` Actor/Critic、PPO clipped 更新、奖励和 EventEnv；本阶段只改变工作站决策顺序。
- seed：20262111、20262112、20262113；每臂 6000 个真实物理 START/WAIT 步，更新预算 200，验证预算 1000。
- 从同一历史 lower-best 权重初始化，Adam 状态为空；每 12/24 步记录验证，严格按验证集最早最佳点选模型。
- `rp7_data.py` 在训练前生成并冻结 18 个新测试实例（seed 20268000–20268017）；测试成绩在六组训练和选优完成后才开放。

## 运行

```powershell
python -m formal_benchmark.run_rp7_rotating_priority --prepare
python -m formal_benchmark.run_rp7_rotating_priority --zero-equivalence
python -m formal_benchmark.run_rp7_rotating_priority --smoke
python -m formal_benchmark.run_rp7_rotating_priority --train --arm B0 --seed 20262111
python -m formal_benchmark.run_rp7_rotating_priority --freeze-selection
python -m formal_benchmark.run_rp7_rotating_priority --evaluate
python -m formal_benchmark.rp7_report
python -m formal_benchmark.rp7_manifest
python -m pytest -q
```

## 结果

机器可读汇总位于 `analysis/summary.json`，逐记录数据位于 `analysis/test_rows.csv`，报告为 `analysis/RP7_受控训练与测试报告.md`，图为 `analysis/cmax_boxplot.png`。原始事件排程、训练曲线、检查点、验证日志和审计文件保留在 `training/` 与 `test/`。
