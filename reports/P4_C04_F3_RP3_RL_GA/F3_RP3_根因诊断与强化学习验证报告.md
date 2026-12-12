# P4-C04-F3-RP3 根因诊断与强化学习验证报告

本目录基于 RP2 冻结排程完成诊断，并从 RP2 三个验证选优模仿模型启动原奖励 MAPPO。训练不使用诊断反事实、不改奖励/特征/超参数。

- A-B0: n=36, mean Cmax=123.139, std=41.277, legal=100.0%, HR wait=152.25
- B-RP2-initial: n=36, mean Cmax=123.444, std=41.232, legal=100.0%, HR wait=149.11111111111111
- C-RP2-best: n=36, mean Cmax=122.556, std=41.135, legal=100.0%, HR wait=80.83333333333333
- E-RP3-best: n=36, mean Cmax=122.306, std=42.061, legal=100.0%, HR wait=114.5
- F-RP3-final: n=36, mean Cmax=122.694, std=42.003, legal=100.0%, HR wait=126.33333333333333
- D-GA: n=36, mean Cmax=117.111, std=43.684, legal=100.0%, HR wait=115.38888888888889

## 训练检查点

- seed 20268411: physical=6043, episodes=239, updates=30, coverage=58, best_point=6043, best_score=85.333, train_seconds=1200.68
- seed 20268412: physical=6030, episodes=238, updates=30, coverage=58, best_point=1505, best_score=85.000, train_seconds=1213.11
- seed 20268413: physical=6025, episodes=238, updates=30, coverage=58, best_point=6025, best_score=84.333, train_seconds=1196.32

## 解释边界

若 RP3 最佳模型仍未超过 GA，只报告真实差距；本轮不再自行增加算法机制。
训练严格覆盖58个厂内实例；每个种子达到并超过6000个物理步，PASS不计入物理步。
RP2 B→C 的 HR 等待改善在36个配对中累计2458时间单位；其中原瓶颈工厂1274、非瓶颈工厂1184（约48.17%），不能据此断言非瓶颈改善是唯一原因。
10条真实主动等待反事实全部为厂内Cmax变差或全局Cmax不变；本轮没有可验证的过度资源预留证据。模式切换26次均为H/R之间，未观察到HR→非HR或非HR→HR，因此HR等待下降主要来自共同HR阶段的实际就绪时间变化。

![Cmax](figures/cmax_comparison.png)
![Validation](figures/validation_curve.png)
