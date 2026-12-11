# P4-C04-F0-RP7：工作站轮换优先权（B2）单变量受控重训与全新实例测试——Codex 执行任务书

> 状态：待实施的工程任务说明；不是实验结论。必须**修改代码、真实训练、真实执行、独立验证、归档所有结果、提交独立 PR**，不能只交付设计文档/占位脚本。

## 0. 基线、工程边界与目标

- GitHub：**zzhzzq924-lang/Chapter_four**；项目根下子目录 **Chapter_four_scheduler/**。
- 最新 RP6：PR #17，分支 **experiment/p4-c04-f0-rp6-mechanism-diagnostics**，commit **96240b1819f53861cb2226e7851e6fd0dd3d3743**。该 PR 尚未合并 main，**本轮代码必须以此固定 commit 创建新开发分支，并以 PR #17 分支为 PR base**。
- 本文所在 **docs/p4-c04-f0-rp7-rotating-station-priority-task** 是只读任务书分支，**不是开发基线，不作为 PR base**。
- 建议新开发分支：**experiment/p4-c04-f0-rp7-rotating-order-controlled-training**。若已存在，不得覆盖，使用新唯一后缀并报告。
- 正式基线依然是 **H2 上层反馈感知 PPO + 31维 QualityMAPPO 下层**。本轮**仅评估下层**：同一合法订单分厂方案下，厂内事件驱动调度，主目标每个完整系统的 global Cmax = max(各工厂 Cmax)，值越低越好。禁止把平均厂内Cmax、总工时、PASS数代替global Cmax。
- **本轮唯一算法干预：改变工作站在每个完整“工作站轮次”中的决策优先权，从 B0 固定排序改为 B2 轮换。**并在 B0 与 B2 下使用完全对称的训练协议重新训练；其余 Actor/Critic、PPO、奖励、候选、约束与资源执行完全冻结不改。
- 目的：验证 RP6 发现的“固定站序条件性协调损失”能否通过**B2轮换优先权+相同受控重训**转化为跨实例、跨种子的可靠收益。**不得预先宣称 B2 有效**；PR6 的 B1/B3 在冻结策略下均有值得注意的收益，但本轮**预注册只比较 B0/B2，不在测试集上事后改选 B1/B3**。

## 1. 必须首先阅读并核对的真实文件

1. [RP6 总报告] Chapter_four_scheduler/reports/P4_C04_F0_RP6/RP6_机制诊断总报告.md，README.md，frozen_manifest.json，summary.json，station_order_comparison.csv，resource_conflict_cases.jsonl.gz、source_audit.md、预算/计时限制。
2. [RP6 原代码] Chapter_four_scheduler/diagnostics/rp6/replay.py （OrderMixin、B2 语义、PASS mask、轮次切换）；coordination.py （站序与共享资源优先权实验）；run_rp6_diagnostics.py；tests/test_rp6_diagnostics.py。
3. [原MAPPO代码] Chapter_four_scheduler/lower/env.py、lower/quality.py、lower/quality_io.py、lower/train.py、lower/variable.py、upper/ppo.py、engine/event_env.py、validation/consistency.py。
4. [RP5受控训练入口] Chapter_four_scheduler/formal_benchmark/run_cross_stage_warmstart.py、cross_stage_data.py、reports/P4_C04_F0_RP5/受控继续训练与独立测试报告.md；[RP3同域数据] formal_benchmark/aligned_data.py 及原训练/验证 bank 实际 manifest。
5. 已冻结的**RP3 对应 seed 的原31维 QualityMAPPO best checkpoint**：基于已知RP5历史路径检查，不能臆造路径或只拿 RP5 B 的40维模型做基线。

审计时必须记录所有源文件、模型、训练/验证实例SHA256，实际函数与仓库路径；发现报告与当前源码不一致先报告差异，不能照字面继续改错路径。

### 1.1 RP6已证据支持但不能夸大的结论

- RP6在训练/验证源上完成4,955真实完整排程；100对共享资源优先路径中40对存在正条件性协调损失，平均 L_coord=2.77。
- 冻结策略站序（完整系统平均 Cmax）：A B0=93.093，A B2=92.231；B B0=92.528，B B2=92.361。它们来自**已有开发源实例**，不是 B2重训后的独立测试增益。
- RP6不证明固定站序是 RP5 性能退化的唯一根因；也未证明稀疏终局奖励导致退化。本轮**不同时改变奖励/Actor**。
- RP6计时归档缺口（选态扫描、诊断采样、C3分支未逐条保存 wall time）是历史局限，本轮要求所有真实训练、验证、评测都有完整计时；不覆盖历史RP6归档。

## 2. B0 / B2 两组的**唯一变量**与实现规则

| 控制项 | 对照 B0 | 实验 B2 |
|---|---|---|
| 工作站轮次 | 按station ID固定升序 | 每完成**一整轮工作站微决策**，将下一轮首站按循环方式右移；具体以RP6 OrderMixin._next_order()当前实际实现为唯一语义基准 |
| 模型 | 原31维 QualityMAPPO，原MLP Actor、集中Critic | **完全同一**模型结构/初始权重/参数量 |
| PPO和优化器 | 原 gamma=1、fixed_active_normalized、原裁剪/熵/价值权重 | 完全相同 |
| 下层奖励 | 原厂内终局 -Cmax_f/Tref | 完全相同 |
| 数据/分厂/候选/掩码/EventEnv | 同一冻结实例、固定合法分厂、完整合法人机组合 | 完全相同 |
| 模型训练 | 相同旧起点、种子、实际物理步训练预算、验证选择规则 | 完全相同 |

**重要：不是在RP5已训练的A模型上只切换B2评测就宣布完成RP7。**必须从同seed同一RP3旧best checkpoint起点（若查证训练起点不同，按真实已归档相同起点），B0和B2均进行新的、实际对等的继续训练。两组的 optimizer 初始状态都一致（例如采用RP5的空Adam重新初始化方案）；模型初始参数 hash、policy_old 同步、初始观测/输出协议按实际记录。

### 2.1 B2轮次语义和安全要求

- **轮次不等于物理事件步**。一个完整轮次中每个工作站最多获得一次微决策，若已有任意START，本轮结束后**不**强制推进物理时钟；若全部PASS，则按EventEnv真实后继事件推进。之后进入新一轮，才轮换优先权。
- B2 的轮换必须与 RP6 的 OrderMixin 一致；**不要**简单把station_ids或候选表重排后当作新站序，否则会改变身份编码与动作索引，破坏单变量隔离。
- PASS安全掩码要使用**当前轮次的后续站序**判断是否仍有合法START；不能出现全部PASS但无未来事件的死锁。每次START之后立即刷新其他站合法候选，使用EventEnv当前状态版本与真实资源日历。
- 机器/人/机器人/工作站/对象冲突组、DAG、释放时间、H/R/H&R、阶段完整性均不变。阶段开始即非抢占。
- 诊断站序包装器可以复用其逻辑，但**正式训练环境必须建立独立文件/类**，建议 lower/rp7_order_env.py（具体设计以真实代码为准）；**不修改原lower/env.py默认行为**。B0诊断包装器与原QualityStationEnv实现逐微决策/排程完全等价。
- 注意原31维Actor只包含工作站身份与round_started等信息，不直接编码全部后续站序。必须记录这个可观察性限制；本轮禁止用“加轮换位置特征”来偷偷补足信息——那会形成第二个变量。若B2学习受影响，将该问题留作后续单独机制研究。

## 3. 真实受控训练：严格冻结训练/验证协议

### 3.1 训练/验证来源

- 建议复用RP5/ RP3已冻结的同域 **58个厂内训练bank +6个验证实例**，优先复用原manifest、合法分厂、内容SHA，不对已看过测试集训练。
- 模型种子固定为 **20262111、20262112、20262113**（与RP5可比）。B0/B2同seed使用**同一原31维checkpoint起点和相同训练源顺序、相同初始采样RNG**；模型开始训练后环境轨迹分化是合法的，不强求后续随机数消耗完全一致。
- 两组都选择 **6000真实物理步** 的参考预算，完整episode尾部可少量超出，沿用RP5在 episode 边界进行更新（建议每200物理步更新）与验证（每1000物理步），实际要用同一个已有计数器；同时记录真实 START/WAIT、微决策、PASS、episode、Adam steps、训练/验证 Wall time，避免“6000物理步”隐藏巨大样本或时间差。
- B0/B2严格同验证协议：以冻结6验证实例的相同合法分厂（原round_robin规则）和**完整系统global Cmax的均值**选best；严格改善时更新best、相同分数保留最早checkpoint、包含0步initial；同时保存final以供诊断，禁止使用新测试结果挑选best。
- 保存 B0/B2 ×3 seed 的 initial/best/final+实际优化器 final 状态、所有轮次历史、epoch/回报/梯度、checkpoint SHA、训练和验证曲线。
- 若实际RP5训练入口的版本/机制不同，请以代码的真实协议为准并清楚标明与这里的偏差，不能悄悄对某一组做额外优化。

### 3.2 零步等价与训练正确性验收（训练前必须过门）

- 在1、2、3工作站实例，B0包装器逐状态核对旧环境的 mask、candidate、Actor logits/probs、Critic V、START/PASS、完整schedule、Cmax，**逐条严格等价**。
- 对B0/B2在一个工作站时应排程语义等价；多站B2检查轮次轮换、后续站PASS安全、动态候选刷新、环境版本。
- 两个训练arm初始参数 SHA 一致；Actor/Critic训练时均有真实梯度、参数发生更新；无意外仅验证/仅占位训练。
- 所有完整episode必须从真实EventEnv执行并通过原独立check_schedule，不允许目标冲突或silent fallback。

## 4. 全新独立测试——**训练前冻结，验证选优后才开封**

### 4.1 生成与隔离

- 使用现有 generate_instance、formal_benchmark/aligned_data.py 的真实生成协议生成 **至少12个（优先18个）新的**多工厂装配实例，训练开始前将实例参数、种子、内容hash、分厂方案冻结；建议新测试 seed 从 **20268000** 开始连续生成，具体与所有历史数据/检查点内容HASH去重后确定。
- 规模覆盖2–3工厂、异构1–3工作站、不同H/R/H&R能力、4–10订单、每订单3–6装配阶段、chain/fork-join/random DAG、已知订单释放。务必覆盖多个共享机器人竞争强度，报告按工厂/工作站/资源竞争程度分层。
- 不能用任何 **RP3/RP4/RP5/RP6** 已看测试集冒充新测试；不得因测试结果不好就更换生成种子、删难例、扩大/缩小采样直到有利。训练前生成SHA manifest，同时将内容测试访问设置为硬门禁，只有全部6组训练 + 验证best选优与权重hash冻结后，评测入口才能读取并产生测试排程。
- 固定每实例3类合法订单分厂：**round_robin / seeded_uniform / reverse_round_robin**（若实际生成器不支持，必须先核实真实函数并以独立方式确定三种合法方案，测试前固定，不能为了收益修改其定义）。
- 逐实例、3分配、3模型seed、B0/B2双方**严格配对**，按best权重作主结果，final权重仅做诊断；重点比较完整**global Cmax**及是否通过合法性校验。

### 4.2 判定标准（预注册，不能事后改）

报告至少有三层结论：

1. **工程有效**：B0逐项等价且B2无死锁、全部完整排程合法；模型参数与学习更新已验证。这不是性能改善。
2. **具有改善迹象**：B2相对B0，在同源验证与独立新测试的按实例配对 mean global Cmax 方向均改善；报告改善/退化/不变、各seed差异、均值/中位数、按独立实例聚类 bootstrap CI，不把同一实例×3分配×3seed当作独立样本。
3. **可替换正式下层**：不仅均值改善，还应有多个种子一致性（建议至少2/3种子在验证及新测试方向都为正）、新测试实例层面没有集中灾难性退化，且置信区间/效应大小能够支持稳定实际收益。若不满足，**明确“不推荐替换”**；不得以best seed选择性报告或在测试上继续调参。

为避免事后更改判定，实验前在protocol.json登记具体“稳定收益门槛”（如全新测试平均global Cmax至少降低2%、验证与测试均至少2/3种子改善、所有实例合法、未出现超出预设严重退化阈值的系统性失败；这些可作为**严格替换门槛**而非统计显著性结论），阈值不因结果更改。高阶统计仅描述证据，不保证小样本下CI显著。

### 4.3 应输出的细项

- 每实例/分配/seed/arm的 Cmax、单厂Cmax、完整stage schedule、工作站轮次历史、人机资源占用、PASS、真正物理WAIT、所选总工时、非最短工时溢价、瓶颈关键路径、主动WAIT、可行性、推断耗时。
- 训练与推断的总耗时，以及**每训练episode、每次验证、每个测试完整排程**墙钟时长。包含失败/超时，不声称绝对计时公平除非硬件和计时范围一致。
- 多种子训练/验证曲线，B0/B2同源配对对比表（global Cmax为主，厂内Cmax仅补充）、资源竞争高/低分层、典型改善与退化的实际排程机制说明。
- 验证和测试中的**真实B2轮换动作**及共享机器人占用优先权变化，尽量把改善与具体资源冲突案例关联，但不宣称唯一因果机制。

## 5. 工程文件与运行入口（具体按现有代码调整，不重复造轮子）

建议：
~~~text
Chapter_four_scheduler/
  lower/rp7_order_env.py
  formal_benchmark/run_rp7_rotating_priority.py
  formal_benchmark/rp7_frozen_data.py        # 仅在已有工具无法复用时新增
  tests/test_rp7_rotating_priority.py
  reports/P4_C04_F0_RP7/
    README.md
    protocol.json
    data_manifest.json
    source_audit.md
    checkpoints/...    # B0/B2 ×3 的 initial,best,final
    training/...       # 真实训练/更新/完整时序
    validation/...     # 全部验证结果、best决定依据
    new_test/...       # 训练完成后开封，逐实例所有结果
    complete_schedules/...
    all_degradations.json
    pytest.txt
    sha_manifest.json
    RP7_受控训练与全新测试报告.md
~~~

一个独立命令入口至少具有 --prepare、--smoke、--arm {B0,B2}、--seed、--evaluate、--report 等能力，**真实实现后**在 README 中给出从安装依赖到完整执行的复制命令。不能覆盖旧RP5/RP6输出。

- smoke：确认能跑完含资源竞争的多工作站 episode、真实采样和梯度更新，完整训练与测试门禁隔离。
- prepare：冻结真实数据、seed、checkpoint/input SHA 与选优阈值；不可见测试只能写入源文件/清单，不能调度求Cmax。
- train：B0/B2配对6组真实继续训练，必须全部完成、存best和final。训练前后源/模型SHA校验。
- evaluate：六组都完成且best冻结后，才允许加载新测试并运行原EventEnv + 独立check_schedule。
- report：以真实结果生成全部表、曲线、典型案例、失败/退化及是否替换的明确判断。

## 6. 测试与验收

必须运行所有历史 **361项pytest** + RP7新增测试（报告最终实际通过数），至少新增：

1. 原B0 vs 诊断B0 vs RP7-B0 零步全轨迹完全一致（1/2/3工作站）。
2. B2从第一个轮次起的顺序与 RP6 的 B2 基准在每一个 round 边界一致，站ID/候选索引/特征版本无改变。
3. PASS禁止无未来事件死锁、START合法性与强制等待正确推进、不重复释放资源。
4. B0/B2的初始化模型权重完全一致且old-policy/optimizer的状态符合冻结协议。
5. 真实更新对Actor和Critic都起作用、步数/微决策/真实事件/训练时间分别计量。
6. validation选best遵守严格改进/最早同分/含initial、独立新测试不可提前访问。
7. 当前训练/验证/test源与RP3-RP6历史源数据内容SHA去重/冻结，模型checkpoint SHA可审计。
8. 所有工厂阶段及组合后的多工厂schedule均通过独立合法性校验。
9. 保存全部训练/验证/测试seed、包括负结果与失败，测试不用于权重/方案选择。
10. 旧代码、RP3-RP6模型/报告/实验结果SHA全程不变。

**如果达不到任何一项，诚实记录 blocker 或“部分完成”；不得声称全部验收。**

## 7. 防止偏离的禁令

- 不改原 Actor 输入31维、不新增RP5的9维、不换FusionActor/GNN/Transformer，不调整 Critic，不修改PPO或奖励/GAE（原PPO实际不是GAE）。
- 不使用反事实oracle作为训练策略、不引入动态仲裁或外部规划器、不同时改上层H2。
- 不在 RP5/RP6 已看测试上选优、不改变正式D3QN能力、不悄悄修改训练数据规模或种子直到B2获胜。
- 不拿冻结策略B1/B3实验成绩当B2重训收益，不直接把不同训练实例批次的均值相减。
- 不以多工作站的PASS次数或平均厂内Cmax改善代替global Cmax，也不把训练后推断与DE完整搜索时耗直接当作公平对照。
- 不合并main、不覆盖任何历史报告/checkpoint、不提交仅方案无实验的完成宣称。

## 8. Codex应实际执行的顺序与最后回复

1. 从 PR17 SHA 建RP7独立代码分支，先核实全部源码、文件SHA、旧实验训练入口与RP6-B2语义。
2. 新增隔离训练用B0/B2环境以及独立运行入口；完成B0精确等价、B2轮次安全、PPO同参数与训练样本/梯度的测试。
3. 训练前生成并冻结训练/验证/18新测试（若实在不可行，至少12新测试）实例、三合法分配、所有模型SHA、唯一变量与**事前性能门槛**。
4. smoke真实 EventEnv 训练，之后 B0/B2 ×3 seeds 真实跑满预算（建议每组至少6000真实物理步，按RP5相同协议）；保留所有文件、计时与失败。
5. 仅根据6验证实例选各seed best，冻结6个best SHA。之后才打开**从未评估的**新测试集；真实运行完整多工厂重组成套调度并独立检查。
6. 对比 B0/B2 的新测试global Cmax、各种子、实例层面稳定性、资源竞争分层及训练/推断时间；保留所有不利结果，明确是否达到事前替换门槛。
7. 生成 Markdown 总报告、README、json/csv、SVG/PNG曲线（如需要）、SHA/pytest/运行命令、数据索引；运行完整回归测试。
8. 提交开发commit、push，从**experiment/p4-c04-f0-rp6-mechanism-diagnostics**开独立 PR（预期PR #18，具体以平台分配为准），不合并。返回 commit、PR、报告路径、6组训练与新测试实际完成量、是否稳定优于B0、下一步是否应该冻结下层并重训上层H2；若未达标则保持原正式下层并提出下一轮**单变量**研究方向。

**最终验收点不是“把B2站序写进代码”，而是冻结同一模型起点、相同训练协议下，经过新实例真正验证B2优先权是否带来可重复的global Cmax收益。**
