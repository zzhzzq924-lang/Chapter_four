# P4-C04-F0-RP6 复现入口

基线固定为 PR #16 的 `ddd47e9c51bcd851bd7f2daec144ecc11929ccb6`。本目录只收录训练/验证源上的诊断，不使用 RP5 已见测试集选择模型，也不训练或改动任何模型。A/B 权重分别为 RP5 `quality_continue` / `cross_warmstart` 三个 seed 的 `best.json`。历史输入与算法源码的 SHA256 见 `frozen_manifest.json`。

在 `Chapter_four_scheduler` 目录、已安装项目依赖的 Python 3.12 环境中，按顺序执行：

```bash
python -m formal_benchmark.run_rp6_diagnostics --stage prepare
python -m formal_benchmark.run_rp6_diagnostics --stage audit
python -m formal_benchmark.run_rp6_diagnostics --stage action --smoke
python -m formal_benchmark.run_rp6_diagnostics --stage coordination --smoke
python -m formal_benchmark.run_rp6_diagnostics --stage reward --smoke
python -m formal_benchmark.run_rp6_diagnostics --stage summary --smoke
python -m formal_benchmark.run_rp6_diagnostics --stage action
python -m formal_benchmark.run_rp6_diagnostics --stage coordination
python -m formal_benchmark.run_rp6_diagnostics --stage reward
python -m pytest -q
python -m formal_benchmark.run_rp6_diagnostics --stage summary
```

在 Windows 本机可用 `.venv-u1\Scripts\python.exe` 替换 `python`。各阶段拒绝覆盖现存原始结果；复跑应在新检出目录清除**本轮 RP6 输出**后执行，绝不能删改 RP3/RP4/RP5 资产。源数据与 checkpoint SHA 不符即失败。

## 冻结预算

- 训练 6 例 + 验证 6 例；每例 round_robin、seeded_uniform、reverse_round_robin 三种合法分配；A/B 各 3 个相同 seed。
- 对每个真实厂内轨迹，取最早两个资源竞争状态和一个普通状态，再按实例轮询选 100 个竞争 + 50 个普通。没有使用 Cmax 或模型优劣筛状态。
- 同状态合法动作最多枚举 8 个；超过 8 时固定保留 A/B 贪心、PASS、最短工时及其余按候选索引补齐，记录覆盖率。被截断集合的最优仅指**枚举集合**。
- 四种站序 B0 固定、B1 逆序、B2 完整 round 后轮换、B3 每 round 固定种子随机排列。只在诊断包装器生效。
- Critic MC：每类 3 个训练 +2 个验证状态，共 10 状态，A/B 各用 20 个成对 suffix seeds；其他同状态反事实使用冻结 A greedy 续策。
- 不超过 5,000 次完整真实反事实/诊断 rollout 的预注册上限；实际次数见总报告与各 audit。

## 文件索引

- `source_audit.md`：函数行号、奖励/优势/动作协议审计。
- `first_divergence.jsonl.gz`：A/B 公共前缀、同一物理指纹、各自 logits/probs、完整排程。
- `selected_states.jsonl.gz`、`state_details.jsonl.gz`：状态抽样、DAG、资源日历、掩码、候选信息。
- `action_counterfactual.jsonl.gz`、`own_suffix.jsonl.gz`：强制合法动作、统一及自身续策、完整 EventEnv 结果。
- `station_order_comparison.csv`、`station_order_runs.jsonl.gz`：每站序逐厂 Cmax、PASS/WAIT、占用和排程。
- `resource_conflict_cases.jsonl.gz` 与同名目录：共享资源两种合法先后路径及重点完整案例。
- `d3qn_probe.jsonl.gz`：同物理状态的全厂动作覆盖，仅作动作空间诊断。
- `critic_mc.jsonl.gz`、`sampled_advantages.jsonl.gz`、`credit_counterfactual.jsonl.gz`、`reward_credit_audit.json/csv`：MC Critic、真实冻结策略采样优势、离线回报。
- `all_degradations.json`、`summary.json`、`RP6_机制诊断总报告.md`：全部不利结果与分层结论。
- `pytest.txt`、`sha_manifest.json`：完整回归测试和本轮输出 SHA。

所有完整厂内排程通过 `validation/consistency.py`；总报告另独立复核组合后的跨厂完整排程。文件中的资源 trace 是原 EventEnv 实际记录，没有调用新的调度内核。
