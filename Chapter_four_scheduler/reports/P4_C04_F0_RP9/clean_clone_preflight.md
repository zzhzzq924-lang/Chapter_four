# RP9 clean-checkout preflight

基线固定为 PR18 提交 `639f7589db684408e56792d158441140581136fe`，而不是文档任务分支或 main。仓库历史中存在带字面反斜杠的旧报告路径，Windows 干净检出会在这些历史路径处失败；该问题属于基线历史路径问题，不改写历史实验资产。本实验源代码和结果均放在规范的 `Chapter_four_scheduler/` 目录下，入口从该目录运行：

```powershell
.venv-u1\Scripts\python.exe -m formal_benchmark.run_rp9_reward_control --prepare
.venv-u1\Scripts\python.exe -m formal_benchmark.run_rp9_reward_control --telescoping
```

RP9 仅对原 QualityMAPPO 的终局奖励（R0）与事件物理时间增量奖励（R1）作单变量对照，保持 EventEnv、候选、站序、Actor、Critic、PPO 和约束不变。
