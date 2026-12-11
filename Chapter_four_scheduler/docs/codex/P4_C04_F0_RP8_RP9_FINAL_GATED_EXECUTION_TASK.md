# P4-C04-F0-RP8 → RP9：显式跨工作站协调最后尝试 + 奖励机制受控实验（Codex任务书）

**状态：待执行。此文档不代表RP8/RP9已运行。日期：2026-12-11。**

## 0. 核心命令：硬性停止规则

本次**只允许一次显式跨工作站协调机制实验RP8**。若新测试没有达到事前注册的稳定改善门槛，**不再重复改协调模型、不再添加特征、不再换工作站顺序**；直接实施**RP9终局奖励与时间增量奖励单变量对照**。若RP9仍不达标，**结束下层MAPPO调试，冻结原正式B0，立即推进上层H2与D3QN/DE完整正式对比和论文**。不允许无限RP8-b/RP9-b、无休止超参数搜索或挑选测试样本。

仓库：zzhzzq924-lang/Chapter_four。

**代码基线为PR #18固定commit：639f7589db684408e56792d158441140581136fe，分支 experiment/p4-c04-f0-rp7-rotating-order-controlled-training，PR尚未合并main。** 本任务书所在 docs/p4-c04-f0-rp8-rp9-final-coordination-reward-gated-task 仅用于阅读，**不是代码分支base**。

已有证据：RP6在100组合法共享资源优先路径中40组存在正条件性协调损失；RP7在18个全新实例、三个种子下B2固定轮换并未优于B0，B0平均global Cmax=124.204、B2=124.790。当前正式下层保持31维QualityMAPPO + B0固定顺序 + 原Critic/PPO/终局奖励。RP7测试实例**已见**，本轮不能再次作为新测试。

## 1. 首个工程门槛：先修复PR18的实际可复现性

在PR18提交中，RP7新文件曾出现在**仓库根目录** lower/rp7_order_env.py、formal_benchmark/run_rp7_rotating_priority.py、reports/P4_C04_F0_RP7、tests/test_rp7_rotating_priority.py；而原始主工程lower/quality.py、upper/ppo.py、engine/event_env.py位于 Chapter_four_scheduler/ 内。

**不得假设这些文件已在正确目录。** 先在独立干净worktree上检查真实包根、工作目录、PYTHONPATH、模块导入和RP7的zero-equivalence/pytest复现；若目录布局确有问题，先以**最小共享工程修复**处理RP7新增代码的路径，并在两个后续实验中采用一致修复。不得移动或覆盖RP3-RP7已有历史报告、checkpoint和SHA资产。保存clean_clone_preflight.md与复现命令；如果实际环境能够正确运行，应报告实际导入路径与命令而不是无谓改动。

先核对以下真实路径内容：
- Chapter_four_scheduler/lower/env.py、lower/quality.py、lower/quality_io.py、lower/train.py、upper/ppo.py、engine/event_env.py、validation/consistency.py。
- Chapter_four_scheduler/diagnostics/rp6/replay.py、coordination.py、reports/P4_C04_F0_RP6/RP6_机制诊断总报告.md。
- PR18的 formal_benchmark/run_rp7_rotating_priority.py、rp7_data.py、lower/rp7_order_env.py、reports/P4_C04_F0_RP7/analysis/RP7_受控训练与测试报告.md 等（**先发现真实文件位置再读取**）。
- RP3相同种子的原31维QualityMAPPO checkpoint、RP7 B0冻结的best、训练/验证58厂内bank+6验证的原始hash。

不得在错误的工作目录下测试后声称“370 passed”已复现。

## 2. RP8：唯一一次跨工作站显式协调方案

### 2.1 算法机制（不再做多个结构备选试错）

**工作站原Actor生成局部提议 → 在相同物理状态汇总各站提议 → 检查资源共享竞争 → 轻量集中仲裁选择优先START → 同一EventEnv原子提交 → 刷新全部合法动作并重复。**

- 原31维共享工作站Actor保持原样，**默认冻结其权重**，不追加RP5的9维，不修改PPO原奖励、原Critic结构和物理调度约束。
- 在真实EventEnv快照中收集**每个当前可启动工作站**的合法START候选；每站Actor按其站内mask选最多Top-2 START提议，另保存局部PASS倾向。保留每个提议canonical的station_id、stage_id、alternative_id、mode、worker/robot/object资源集、duration、DAG后继负载、站内原始logit与局部概率。**禁止用不同站内softmax概率的大小直接比较各站优先权。**
- 只有存在两个不同站提议会争用同一人/机器人/对象冲突组时才启用协调。没有共享资源竞争时应**严格沿用B0的决策与排程**，通过零差异单元测试证明；若当前环境状态机不能无损挂接，则先记录不可行原因，不能静默采用完全不同的全厂调度器冒充微改动。
- 对冲突候选构造一个**轻量化可训练的仲裁MLP**，输入每候选原31维特征与资源冲突/阶段路径摘要，产生同一候选集合可比的logit并masked categorical选择**具体START提议**；保持原Actor独立生成提议与真实EventEnv执行。该协调层是本轮唯一新增学习模块。训练使用原终局Cmax目标、gamma=1和PPO-style策略更新；须验证选中proposal logprob、old-policy同步、advantage、梯度、参数变化。不得把原状态Critic V(s)错当作动作Q(s,a)。
- 若“冻结Actor+小仲裁器”与旧PPO模型接口不兼容，不允许擅自同时重写Actor与Critic。先记录真实技术阻断，允许在开始观察验证分数**之前**冻结一种最小的**确定性共享资源优先级仲裁**作为替代（例如DAG剩余路径权重与资源机会成本），仍需完整训练/测试预算说明；此时只检验**该单一规则**，不能宣称训练过仲裁网络，也不能再从多套规则选优。
- 一次仲裁只允许在同一物理时刻执行EventEnv当前合法START，必须使用最新state_version并提交后重新计算全部合法候选；绝不通过回滚已启动stage、抢占、非法预留或伪造约束实现。
- PASS是局部不启动、**不是**全厂WAIT；真实时钟只能在原EventEnv允许时推进。若不存在合法WAIT，不能为了协调强行等待；显式提供必选合法START的mask或拒绝当前决策，记录该规则，禁止静默fallback和死锁。
- 每次协调需记录实际原B0将启动的动作、仲裁动作、共享资源冲突集、后续被屏蔽候选和是否真的改变了START优先顺序。若绝大多数没有作用，必须直言机制没有实际起效。
- **动作空间差异**：该机制保留工作站提议/共享Actor，但在冲突时引入跨站仲裁，与D3QN全厂平铺START/WAIT不等价；报告动作范围与计算量差异，不可宣称纯网络结构公平。

### 2.2 RP8固定实验预算

- 三种子：20262111、20262112、20262113。
- 同一RP3/RP7合法训练bank及6验证实例，不使用RP7已见测试进行选优。
- 协调模型最多进行**每种子6000实际物理START/WAIT步**（若采用冻结确定性规则，则明确0训练步与原B0对照训练算力不等价）。可复用RP7已训练B0作为**冻结对照**；若协调模型的Actor使用RP7 B0 best且额外训练仲裁器，明确披露额外训练预算，绝不能宣称同等总训练算力。推荐新训练协调器仅对自己使用的6000步计费，并报告B0已经训练过6000步的来源。不得多试随机起点/训练预算直到改善。
- **训练开始前**冻结**全新18个多工厂实例**（最低12，建议seed区间20268100起，严格对RP3-RP7按内容SHA去重）；每例三种预冻结合法订单分配（round_robin、seeded_uniform、reverse_round_robin）；新测试入口加硬门禁：3seed验证选best和checkpoint SHA冻结之前不能评估。
- 主指标为**完整系统global Cmax=max(厂Cmax)**，不是平均厂Cmax；各随机种子对应相同实例/分配配对。报告逐seed/逐实例收益、合法率、改善/退化/相等、典型共享资源冲突与代价、候选覆盖率、仲裁调用次数、资源等待与完整真实schedule。
- 所有排程由同一EventEnv真实执行，validation/consistency与完整全厂check_result独立校验；保留每条wall time、START、微决策、事件推进和失败/无效记录。

### 2.3 RP8预注册通过条件：全部满足，否则**立即停止协调研究并转RP9**

在第一次正式训练前写入不可修改的rp8_protocol.json：

1. **全新测试global Cmax平均至少降低2%**（相对冻结B0）；
2. 至少**2/3 seed**在验证和新测试上均有平均global Cmax改进；
3. 所有完成排程100%合法、无死锁；
4. 不存在超过**20%**相对退化的单条完整排程；如发生，记录并判定不建议正式替换（这是一条严格风险门槛，不应为了成功修改）；
5. 报告按独立实例聚类的Bootstrap95%区间、负结果和统计不确定性；不把多种子/多分厂的重复相关记录视作独立样本。

所有条件满足：冻结RP8候选下层，不进行RP9，进入H2上层重训/全系统正式实验计划。任一不满足：明确RP8未通过、正式保留B0、**不修订或重训第二版仲裁器、直接执行RP9**。

## 3. RP9：若RP8未通过，直接进行奖励机制唯一一次受控实验

**必须从RP18原B0固定提交（叠加§1的共同工程路径修复）重新创建单独RP9开发分支；绝不能从RP8仲裁器分支继承失败动作机制。**

### 3.1 两组奖励函数，只改变时间分配

对照R0：保持原工作站B0终局奖励（全部非终局0，完成时 -Cmax_f/Tref）。

实验R1：相同真实EventEnv的**物理时间增量奖励**：

r_t = -(EventEnv.now_after - EventEnv.now_before) / Tref

其他全部相同：31维Actor、集中Critic、固定B0站序、真实事件合法掩码、PPO gamma=1、fixed_active_normalized、优化器、种子、训练数据、模型起点、6验证、真实物理步训练预算与各checkpoint选优规则。**Tref必须使用原MAPPO的reward_scale**，不能偷换D3QN不同的scale。

- 仅EventEnv时间确实发生推进的微决策可得非零R1；无真实时间推进的START/PASS仍为0。
- 对任何完整合法厂内排程（从0计时）必须校验 sum(R0)=sum(R1)=-Cmax/Tref；中间状态下R1累计回报与R0只差当前时刻/scale，因为gamma=1。它是**终局目标等价的奖励时序改变**，不是已经证明给每次协调动作更准确的信用分配。
- 不同时加PASS惩罚、关键路径奖励、资源利用率奖励、优势函数新公式、GAE、奖励归一化改法或新网络。
- 重点检查R0/R1回报分布、Critic价值误差、raw/fixed_active_normalized优势、训练梯度、不同阶段有效样本和新测试global Cmax；**仅离线重算旧轨迹不算完成RP9**。

### 3.2 RP9预算、测试、停止条件

- 两奖励臂R0/R1 × 3相同seed，**6组真实训练**，均从同seed RP3原31维checkpoint + 空Adam开始，**每组6000物理步**，原训练bank、6验证、按相同间隔更新/验证。best以验证global Cmax严格改进（含0步，平局选最早）选取；保存initial/best/final、optimizer、完整轨迹、wall time。
- 另外生成**与RP8不同的**18全新实例（最低12），建议seed区间20268200起，训练前freeze SHA + 3固定合法分厂，不能复用RP8或RP7的测试。**RP8测试结果已经用于触发RP9，RP9必须保持全新独立测试。**
- 至少18例×3分配×3seed×2奖励臂=324条完整测试评测（若18例），100%独立合法检查；逐seed/实例/分厂/资源竞争强弱统计，主目标global Cmax。
- **RP9也应用§2.3相同的2%收益、2/3seed、100%合法、>20%单条风险门槛。**若未全部达到，停止下层奖励探索，保留正式B0；不再临时设计R2、改GAE、调奖励权重或继续RP10试错。
- 无收益时严谨写“原终局奖励vs等价时间增量奖励**这一实验**未证明改善”，不能宣称所有奖励函数设计都已被证伪。

## 4. 文件组织、独立入口与真实验收

预计两个独立PR，均相对于RP18分支，而不是在失败RP8上叠加RP9：

RP8分支（PR号由GitHub实际返回）：
experiment/p4-c04-f0-rp8-explicit-cross-station-coordination

RP9分支（仅RP8失败时创建）：
experiment/p4-c04-f0-rp9-incremental-reward-control

在**核实的Python工程根目录**新增独立实验模块与脚本，建议：

~~~text
Chapter_four_scheduler/
  lower/rp8_cross_station_arbitration.py
  formal_benchmark/run_rp8_last_coordination.py
  tests/test_rp8_last_coordination.py
  reports/P4_C04_F0_RP8/
    README.md
    clean_clone_preflight.md
    frozen_protocol.json
    training/
    validation/
    test/
    rp8_gate.json
    RP8_跨工作站显式协调最终测试报告.md

  lower/rp9_time_delta_reward_env.py           # RP8失败后另分支实施
  formal_benchmark/run_rp9_reward_control.py
  tests/test_rp9_reward_control.py
  reports/P4_C04_F0_RP9/
    README.md
    frozen_protocol.json
    reward_telescoping_tests.json
    training/
    validation/
    test/
    rp9_gate.json
    RP9_奖励机制受控实验与研究停止报告.md
~~~

命令入口最少支持prepare、smoke、train（arm+seed）、freeze-selection、evaluate、report、gate；实际README必须列出完整六组训练与单次测试命令和工作目录/PYTHONPATH说明。

**开发必须完成的实际执行：**从固定commit独立分支→导入/干净clone工程预检→实现+unit tests→协议/data/checkpoint HASH预冻结→smoke真实训练/梯度/排程→训练/验证→冻结best→开启新测试→独立合法性→完整统计/置信区间/失败/退化→所有原有至少370项+新增pytest→真实结果报告/原始JSONL+CSV+SHA→commit/push/PR（base=PR18分支），未运行不能报告完成。

每个阶段保存：真实模型权重、optimizer、逐episode/验证/test wall_seconds、更新次数、有效动作、完整EventEnv trace与资源占用、失败样本、原始global Cmax、分层与种子配对、评估门槛逐项true/false及未证实问题。不得覆盖RP3–RP7的模型和报告。若历史文件路径因为§1修复产生新位置，建立旧路径映射与sha证明。

## 5. Codex在本次任务中应直接执行的门禁流程

1. **立即执行RP8完整开发与正式实验**，不能只生成任务书。
2. 生成不可事后改动的rp8_gate.json并提交独立RP8 PR。只有确实通过所有门槛才能停止并冻结RP8候选。
3. RP8**任一门槛失败**：不等用户再次指令、不做RP8第二次调参，从RP18清洁基线新建RP9分支，**实际完成**奖励R0/R1六组训练和独立新测试，生成rp9_gate.json，提交独立RP9 PR。
4. 若RP9不达标，**立即终止所有下层进一步算法试错**，明确建议进入H2上层训练和D3QN/DE全系统对照；不擅自重训H2（属于下一项正式工作），但须给出可执行入口/冻结对象和后续步骤。
5. 返回每一实际执行阶段的PR URL、分支、commit、报告路径、实际训练次数/物理步、全新测试数、真实global Cmax对照、每seed效果、合法率、门禁结论、是否保留B0。若因工具/算力/代码接口阻断不能完成，详细列明真实完成与未完成事项，禁止造数和“后台继续”等说法。

**研究目标：协调最后一次；不行就奖励一次；仍不行则结束下层试错，推进第四章完整实验。**
