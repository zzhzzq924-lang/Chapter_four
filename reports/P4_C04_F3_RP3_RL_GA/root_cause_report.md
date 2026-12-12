# RP3 性能损失根因诊断

诊断直接读取 RP2 的 144 条完整排程；未将诊断轨迹加入训练。
- B→C 配对数量：36；有效反事实：10；主动等待状态：14。
- 反事实结果：{'worse': 10}。只有 `better` 才构成可验证的过度等待证据。
- 瓶颈状态转移统计：{'retained': 34, 'changed': 2, 'left_original_bottleneck': 2}。

- 20268413 / f3_rp2_test_02：Cmax 114→98，HR等待变化 146，原瓶颈 F2，后瓶颈 F2。
- 20268411 / f3_rp2_test_06：Cmax 118→134，HR等待变化 256，原瓶颈 F2，后瓶颈 F2。
- 20268412 / f3_rp2_test_04：Cmax 71→86，HR等待变化 -9，原瓶颈 F1，后瓶颈 F2。

## 口径限制

工厂级 HR 等待由真实阶段记录和技术就绪时刻重算；资源顺序边包含 WORKER、ROBOT、STATION、OBJECT。
主动等待与 PASS 数量分开统计。反事实通过 ReleaseStationEnv 分支重放并重新检查，而不是改写开始时间。
若证据只显示相关性，报告不会将其表述为因果。

## 代表性资源甘特图

- `f3_rp2_test_02` seed 20268413: ![gantt](figures/gantt_f3_rp2_test_02_seed20268413.png)
- `f3_rp2_test_06` seed 20268411: ![gantt](figures/gantt_f3_rp2_test_06_seed20268411.png)
- `f3_rp2_test_04` seed 20268412: ![gantt](figures/gantt_f3_rp2_test_04_seed20268412.png)

## 代表性资源甘特图

- `f3_rp2_test_02` seed 20268413: ![gantt](figures/gantt_f3_rp2_test_02_seed20268413.png)
- `f3_rp2_test_06` seed 20268411: ![gantt](figures/gantt_f3_rp2_test_06_seed20268411.png)
- `f3_rp2_test_04` seed 20268412: ![gantt](figures/gantt_f3_rp2_test_04_seed20268412.png)
