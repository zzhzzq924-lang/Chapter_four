# P4-C04-F0-RP7 受控训练与全新测试报告

## 协议与完整性

- 基线：`96240b1819f53861cb2226e7851e6fd0dd3d3743`；仅改变下层工作站站序：B0 固定站序，B2 每轮循环轮换。
- 两臂均使用同一 RP3 31 维 QualityMAPPO、Critic、PPO 裁剪更新、奖励、实例银行、三个随机种子和物理步预算；从同一历史权重复制参数后使用空 Adam 状态继续训练。
- 新测试集：18 个冻结实例、324 条配对记录；测试仅在六组训练和验证选优完成后开放。

## 六组训练与验证选优

| 臂 | seed | 初始验证均值 | 最佳验证均值 | 最佳物理步 | 末物理步 | Actor/Critic更新 | 用时(s) |
|---|---:|---:|---:|---:|---:|---|---:|
| B0 | 20262111 | 87.833 | 85.333 | 6013 | 6013 | True/True | 108.47 |
| B0 | 20262112 | 86.333 | 85.500 | 4005 | 6007 | True/True | 112.83 |
| B0 | 20262113 | 90.000 | 86.000 | 4009 | 6005 | True/True | 112.38 |
| B2 | 20262111 | 87.167 | 85.333 | 3001 | 6002 | True/True | 109.57 |
| B2 | 20262112 | 87.667 | 83.000 | 4004 | 6013 | True/True | 112.70 |
| B2 | 20262113 | 88.333 | 84.833 | 3016 | 6017 | True/True | 111.48 |

## 全新测试集（仅验证最佳检查点）

| 臂 | n | 平均 Cmax | 标准差 | 最小 | 最大 | 可行率 |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 162 | 124.204 | 71.158 | 30 | 378 | 100.0% |
| B2 | 162 | 124.790 | 71.002 | 28 | 368 | 100.0% |

## 配对比较

- B2−B0 平均 Cmax：**0.586**（相对 B0 **0.472%**；负值才表示改善）。
- 逐记录胜/平/负：B2 **48 / 58 / 56**（共 162 条）。
- 以18个实例为独立单位、对三种分配和三种种子取均值的差值 bootstrap 95% 区间：[-1.321, 2.759]。

| seed | B0均值 | B2均值 | B2−B0 |
|---:|---:|---:|---:|
| 20262111 | 121.259 | 121.278 | 0.019 |
| 20262112 | 123.667 | 123.741 | 0.074 |
| 20262113 | 127.685 | 129.352 | 1.667 |

## 结论

- B2 的均值没有超过 B0：全新测试上 B2 略高于 B0，三个种子按平均 Cmax 均未胜出。因此本轮不能把循环轮换站序替换为正式默认站序。
- 六组训练都发生了 Actor 和 Critic 参数更新，且 B2 在验证集上有更低的最佳均值（尤其 seed 20262112），但该验证收益未稳定转移到冻结的新测试集。
- 所有测试排程均通过 EventEnv 与独立记录检查；本轮没有用固定规则替换动作，也没有使用测试集选择检查点。
- 本实验只识别站序控制的总体效果，不能据此断言资源竞争或奖励信用分配的单独因果；后续应保留 B0 正式版本，并将 B2 作为诊断/消融分支。

## 复现

```powershell
python -m formal_benchmark.run_rp7_rotating_priority --prepare
python -m formal_benchmark.run_rp7_rotating_priority --zero-equivalence
python -m formal_benchmark.run_rp7_rotating_priority --smoke
python -m formal_benchmark.run_rp7_rotating_priority --train --arm B0 --seed 20262111
python -m formal_benchmark.run_rp7_rotating_priority --freeze-selection
python -m formal_benchmark.run_rp7_rotating_priority --evaluate
python -m formal_benchmark.rp7_report
```

原始训练日志、检查点、验证记录、事件排程和测试 JSONL 均保存在本目录；`analysis/summary.json` 与 `analysis/test_rows.csv` 为机器可读汇总。