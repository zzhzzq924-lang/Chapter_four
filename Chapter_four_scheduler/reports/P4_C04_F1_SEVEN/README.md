# P4-C04-F1 七算法正式运行归档

## 固定协议

- 基线提交：`639f7589db684408e56792d158441140581136fe`（PR #18 的固定代码）。
- 算法：GA、DE、DQN、D3QN、PPO-IPPO、Discrete SAC、PPO-MAPPO。
- 随机种子：20268411、20268412、20268413。
- 数据：12 个训练实例、6 个验证实例、18 个全新测试实例；测试实例在 `instances/`，其 SHA-256 记录在 `data_manifest.json`。
- 正式测试记录：7 × 3 × 18 = 378 条；每条经过 `EventEnv` 和 `validation.consistency.check_schedule`。

运行顺序：

```powershell
python -m formal_benchmark.run_f1_seven_algorithms --prepare
python -m formal_benchmark.run_f1_seven_algorithms --preflight
python -m formal_benchmark.run_f1_seven_algorithms --train-all --seeds 20268411 20268412 20268413
python -m formal_benchmark.run_f1_seven_algorithms --freeze-selection
python -m formal_benchmark.run_f1_seven_algorithms --evaluate-all
python -m formal_benchmark.run_f1_seven_algorithms --report
python -m pytest -q
```

## 实际结果

|算法|记录|平均 Cmax|标准差|合法率|
|---|---:|---:|---:|---:|
|GA|54|74.000|24.515|100%|
|DE|54|76.519|24.992|100%|
|DQN|54|101.759|31.802|100%|
|D3QN|54|90.685|28.503|100%|
|PPO-IPPO|54|120.722|42.445|100%|
|Discrete SAC|54|164.444|60.057|100%|
|PPO-MAPPO|54|117.130|38.656|100%|

完整逐实例结果见 `test/results.jsonl.gz`、`per_instance_seed_results.csv`；计时和评价次数见 `performance_and_timing.csv`。本次搜索实际记录为 GA 27,270 次、DE 27,216 次目标评价（DE 为 54 次搜索 × 504；GA 实现含一次最终复评，为 54 次 × 505），没有将实际次数改写为预期值。

## 算法实现与限制

- GA 使用随机键编码、交叉、变异、精英保留和统一 EventEnv 解码。
- DE 使用已归档 SciPy 差分进化实现和随机键解码器。
- DQN/D3QN 使用 Tianshou 本地快照；D3QN 保留 Double-DQN 与 Dueling 分支。
- PPO-IPPO 使用局部候选 Actor 和局部池化 Critic；Discrete SAC 使用掩码离散 Actor、双 Q、目标网络和自动温度系数。
- PPO-MAPPO 使用已批准的 RP7 B0 下层 QualityMAPPO 检查点（每个种子的 SHA 记录在训练回执），本轮重新训练 H2 上层。

需要明确的验收限制：当前 F1 适配器中 PPO-IPPO 和 Discrete SAC 的**上层订单—工厂分配**仍使用可行性约束下的确定性 `greedy_assignment`，两者本轮只完成了真实厂内下层训练/执行；它们不是完整独立的上层学习器。因此，这两行结果可用于适配和下层诊断，但在补齐独立上层 IPPO/SAC 训练前，不应作为论文中“七种完整分层算法公平比较”的最终结论。PPO-MAPPO 的下层也按任务书明确使用冻结 B0，而不是本轮重新训练的 MAPPO 下层。

## 测试

最终全量回归结果：`379 passed`，记录在 `pytest.txt`。历史源文件冻结检查全部通过；F1 新增测试验证 378 条记录、每算法 54 条、100% 合法率、测试数据解锁顺序以及 DQN/D3QN 训练回执。
