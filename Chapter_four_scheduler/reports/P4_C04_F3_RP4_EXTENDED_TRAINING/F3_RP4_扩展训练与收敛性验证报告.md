# P4-C04-F3-RP4 扩展训练与收敛性验证

本轮从冻结 RP2 最佳模仿模型重新进行 12,000 个真实物理步。RP3 仅保存 policy 权重，没有优化器、随机数和游标状态，因此不宣称从 6000 步严格续训。奖励、36 维 v2 特征、释放前瞻、主动等待、EventEnv 与 PPO 更新均未修改。

- B-RP2-initial: n=24, mean Cmax=123.667, std=40.446, legal=100.0%, HR wait=189.25, U_H=0.3450873171310202, U_R=0.3423922651594737
- C-RP2-best: n=24, mean Cmax=122.792, std=41.242, legal=100.0%, HR wait=85.41666666666667, U_H=0.3610551003819393, U_R=0.3501507752567606
- E-RP3-best: n=24, mean Cmax=123.417, std=42.247, legal=100.0%, HR wait=147.91666666666666, U_H=0.3338460182777405, U_R=0.35436629711127293
- F-RP3-final: n=24, mean Cmax=123.417, std=42.247, legal=100.0%, HR wait=147.91666666666666, U_H=0.3338460182777405, U_R=0.35436629711127293
- RP4-best: n=24, mean Cmax=120.083, std=42.205, legal=100.0%, HR wait=82.16666666666667, U_H=0.3417291578801504, U_R=0.3571694634433307
- RP4-final: n=24, mean Cmax=120.750, std=41.717, legal=100.0%, HR wait=166.0, U_H=0.3391078112670587, U_R=0.3562091864797628
- D-GA: n=24, mean Cmax=117.250, std=43.636, legal=100.0%, HR wait=120.625, U_H=0.3709887511552736, U_R=0.3732292825481882

## 训练检查点

- seed 20268411: physical=12017, episodes=481, updates=60, best_point=6000, best_validation=83.333, train_seconds=2295.83
  - validation: 0→88.333 (actual 0), 1500→86.667 (actual 1511), 3000→85.667 (actual 3018), 4500→85.333 (actual 4522), 6000→83.333 (actual 6033), 7500→85.667 (actual 7514), 9000→86.667 (actual 9022), 10500→85.000 (actual 10509), 12000→86.500 (actual 12017)
  - 6000→12000 validation change: 83.333→86.500 (+3.80%)
- seed 20268413: physical=12006, episodes=474, updates=60, best_point=10500, best_validation=85.000, train_seconds=2344.06
  - validation: 0→91.667 (actual 0), 1500→91.000 (actual 1509), 3000→91.833 (actual 3000), 4500→92.167 (actual 4513), 6000→90.667 (actual 6009), 7500→87.333 (actual 7534), 9000→86.667 (actual 9024), 10500→85.000 (actual 10525), 12000→85.000 (actual 12006)
  - 6000→12000 validation change: 90.667→85.000 (-6.25%)
- 配对 RP4-best vs E-RP3-best: 5 胜 / 15 平 / 4 负（共 24）
- 配对 RP4-best vs D-GA: 0 胜 / 14 平 / 10 负（共 24）
- 配对 RP4-final vs D-GA: 0 胜 / 12 平 / 12 负（共 24）
- 诊断边界：RP4-best 平均 Cmax 120.083，较 GA 117.250 高 2.833（约 +2.42%），因此扩展训练改善了 RP3 平均结果，但尚未超过 GA。

## 判断边界

RP2 测试集仅用于阶段性诊断；检查点只依据 6 个验证实例选择。RP4 不重新运行 GA，不修改上层 PPO，不引入 GAE 或奖励塑形。

![validation](figures/validation_curve.png)
![Cmax](figures/cmax_comparison.png)
