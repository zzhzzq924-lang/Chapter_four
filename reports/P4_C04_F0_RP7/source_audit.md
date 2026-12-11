# RP7 source audit

本实验分支以 PR #17 的固定提交 `96240b1819f53861cb2226e7851e6fd0dd3d3743` 为基线。未修改原始开源参考项目、PPO/MAPPO 核心、Critic、奖励函数、EventEnv 或 D3QN。

新增/修改的实验代码：

- `lower/rp7_order_env.py`：仅增加 B2 的轮换站序；B0 返回生产 `QualityStationEnv`，以保证零差异门禁。
- `formal_benchmark/rp7_data.py`：冻结协议、训练/验证银行、新测试实例、分配和哈希门禁。
- `formal_benchmark/run_rp7_rotating_priority.py`：真实训练、验证、选择、EventEnv 测试和审计。
- `formal_benchmark/rp7_report.py`、`rp7_manifest.py`：机器可读汇总、报告、图和 SHA256 清单。
- `tests/test_rp7_rotating_priority.py`：B0 零差异、B2 轮换、PASS 安全、训练更新和测试门禁测试。
- `diagnostics/rp6/replay.py`：仅增加对 `order_history` 的向后兼容读取，不改变 RP6 输出。

三组历史起始权重及 SHA256、六组训练的 initial/best/final checkpoint、optimizer、事件 trace、验证日志和全新测试原始 JSONL 均在本目录保留。所有排程均由 `EventEnv` 执行并通过现有 `check_result`、`check_schedule` 检查。
