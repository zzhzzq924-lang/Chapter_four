# P4-C04-F0-RP6：下层 MAPPO 动作选择、跨工作站协调与奖励信用分配机制诊断——Codex 可执行任务书

> 版本：2026-12-11 / RP6 诊断优先版。本文为**待执行任务指令**，不是已完成实验报告。严格执行真实代码审计、真实 EventEnv 重放与独立验证，不得仅生成方案或占位报告。

## 0. 任务定位与不可更改的基线

- 仓库：**zzhzzq924-lang/Chapter_four**，代码工程子目录 **Chapter_four_scheduler/**。
- 原始代码基线：PR #16，分支 **experiment/p4-c04-f0-rp5-controlled-warmstart**；固定 commit **ddd47e9c51bcd851bd7f2daec144ecc11929ccb6**。
- 本任务书所在分支：**docs/p4-c04-f0-rp6-mechanism-diagnostics-task**。**任务书分支仅用于读取说明，不是算法开发分支，也不作为 RP6 PR 的 base**。
- 新建独立实验分支：**experiment/p4-c04-f0-rp6-mechanism-diagnostics**，必须从上述固定 commit 创建；开发 PR 的 base 必须是 **experiment/p4-c04-f0-rp5-controlled-warmstart**，不得 base main。
- 当前正式主线仍是 **H2 上层反馈 PPO + 原 QualityMAPPO 下层**。RP5 的 cross_warmstart 仅作为受控 B 模型参与诊断，没有取得替换正式框架的性能证据。
- 优化评价指标：对每个**完整合法排程**，全局 Cmax = max(各工厂 Cmax)。本轮下层固定分厂诊断使用每个工厂实际 Cmax，跨厂对照额外报告 global Cmax；绝不以工时总和、PASS 数或工厂平均 Cmax 替代主指标。
- **本轮 RP6 不训练新模型，不调参选模型，不修改正式 Actor、Critic、Reward、PPO 更新、DAG/资源约束、EventEnv 语义、实例生成器及默认站序；只增加只读诊断工具、隔离的实验包装器、独立测试与报告。**任何站序变化仅允许在诊断用拷贝/包装器内，保证原入口和原模型完全不变。

### 0.1 必须先核对的历史证据

请先读取 PR #16 的描述、完整 report 和审计资料：

1. Chapter_four_scheduler/reports/P4_C04_F0_RP5/受控继续训练与独立测试报告.md
2. Chapter_four_scheduler/reports/P4_C04_F0_RP5/源码审计与特征定义.md
3. 同目录 README、manifest、paired_diagnostics、逐阶段/工厂 trace、模型与数据 SHA 清单；如果文件名与此描述不同，先**列出真实文件路径**再读取，禁止臆造。
4. PR #15（RP4）和 PR #14（RP3）的固定分厂训练/验证对照依据。
5. RP5 A/B 同种子的 best checkpoint、原始 31 维与新增 40 维观测的实际加载路径。

已知结果只用于校验入口，不作为本轮挑选模型的依据：RP5 A（旧 QualityMAPPO 继续训练）best 平均 Cmax=107.0926，B（阶段感知 warmstart）best=107.4352；27 改善、37 退化、44 相同；测试是 12 新例×3 分配×3 种子相关配对单元，**不等于108个独立样本**。RP5 对新测试已作分析，故 RP5 的测试集今后不得用于训练或模型选择。

### 0.2 关键源码事实（先复核，发现差异需记入报告）

- lower/env.py：StationEnv.station_ids = sorted 站 ID，cursor 依次轮换；单站的 START 会立即提交 EventEnv；PASS 只表示本轮该站不启动。若整轮没有 START 才有真实时钟推进；掩码存在防止无未来事件时无效 PASS 的安全规则。
- lower/quality.py：QualityMAPPO，工作站共享 Actor、集中 Critic；QualityMemory 保存终局奖励、有效决策及状态。
- lower/cross_stage_features.py 与 lower/cross_warmstart.py：RP5 新 9 维、31→40 维权重精确继承；A/B best 参数均已训练，保持冻结。
- upper/ppo.py：**不要假设它用了 GAE。**实际采用回合折扣回报、旧 Critic 的冻结价值估计及 fixed_active_normalized 优势；gamma=1；具有多个合法动作的 active 样本才用于 actor 有效决策 loss。
- lower/env.py：下层奖励主要在完整厂内调度结束时给出 -Cmax_f/reward_scale，非终局通常为0；reward_scale 需按实际实例记录。
- formal_benchmark/decoders/d3qn_env.py：D3QN 全厂合法 START/WAIT，单厂单智能体，奖励为 -真实物理时钟增量/scale；scale 与 MAPPO 未必相同。**PASS 不等于 D3QN WAIT，概率与 Q 值也不能跨模型直接比数值**。
- engine/event_env.py：资源占用、DAG、合法动作、状态版本、事件推进、snapshot、完整 schedule 与 trace 是反事实执行的真实依据。
- validation/consistency.py：所有完整排程必须经过独立合法性验证。

## 1. RP6 的三个科学问题

**Q1：动作判断能力。**给定同一个状态及合法候选，A/B Actor 是否偏好错误人机组合、非关键阶段、无收益的 PASS，或者不肯让出共享机器人？

**Q2：动作协调结构。**固定站序、先站 START 立即占用资源、后站候选随之被掩码屏蔽，是否系统性损害共享资源的全厂优先级协调？它与 D3QN 全厂动作候选范围的差异是什么？

**Q3：奖励/信用分配。**当前完整回合终局 Cmax 奖励、Critic 回报拟合、fixed_active_normalized 优势，是否在重要竞争状态下低估有益 PASS/改派或鼓励有害资源占用？D3QN 的时间增量回报与 MAPPO 的不同是否仅为奖励重分配，不能直接解释为更好的信用分配？

区分**证实的代码事实、排程相关现象、受控反事实支持的条件性因果、未验证假说**。不得在报告中跳过这个证据层级。

## 2. 实验协议、数据门禁与公平控制

### 2.1 冻结输入

- 首先用 RP5 的**训练和验证**源实例建立本轮诊断集；建议 6 训练 + 6 验证、固定 3 种合法分厂方案、A/B 的 3 个 seed（20262111/12/13），如果实际实例/分配源无法支持该数量，必须从真实 manifest 查证并明确写出可用数，不能创造来源。
- 可使用 RP5 测试实例做**事后描述性复核**，但必须单独标注“已见测试/事后诊断”，严禁据此选模型、改规则或宣称新测试收益。
- 诊断实例、分配、模型 checkpoint、配置、随机数种子、代码 commit SHA、完整文件 SHA 在运行前写入 frozen_manifest.json；复用 RP5 原 checkpoint 和源数据 SHA，任何不一致立即失败。
- 原始每组完整 episode 在同一实例/固定分配/确定性贪心策略下重放；使用同一 START 候选定义、资源合法性、执行环境和独立验证器。统计不依赖重复拷贝样本的“独立性”假设。
- 按**事先冻结且与结果无关**的规则选诊断状态：优先真实同时有两站共享稀缺资源的状态、A/B 首次分歧状态，并有非竞争状态对照。目标 >=100 竞争状态、>=50 普通状态；若可用状态不足，记录实际可用和原因，不能人为补造。
- 默认单动作反事实采用 **相同后续策略映射**（例如固定原 QualityMAPPO greedy 或预先固定的确定性可行调度规则）；不同分支后续状态自然不同，不能声称“相同完整后续动作序列”。另设 A 自身续行/B 自身续行作敏感性比较，明确与前者的结论边界。
- 先用小规模 smoke 验证完整链路，再执行冻结预算；记录每次完整 rollout 的真实 Wall time、物理事件步、微决策步和后续策略。

### 2.2 强制实现的“同状态”定义

不能只比较同一调度时刻或相同数组索引。可比状态至少包括：完整实例 ID/分配与 SHA、EventEnv.now、stage statuses/已完成集合/DAG、全部在加工记录、每个 worker/robot/station/object 冲突组的资源日历、待释放订单、合法 START/WAIT、EventEnv state_version、工作站 cursor/round_started/round_index、候选表及当前掩码、所有策略相关特征。

- 优先从真实 Episode **公共前缀**重放至首次**非强制**动作分歧（effective decision：mask合法动作数 > 1）；每一前缀步核对上述状态指纹、同一动作的 canonical (kind, stage_id, alternative_id, station_id)，而非仅比较整数 action index。
- 为比较不同模型特征版本，**环境真实状态完全相同**，允许 A 读取31维、B 读取40维各自兼容观测；不能把 B 的40维填充到 A 当作原生动作输入。
- EventEnv 有状态版本 token，强制分支动作前应根据克隆后的当前环境重新构造合法 START token，禁止复用旧 version 的 StartAction。
- 快照克隆必须包括资源日历、trace、已开始/完工记录及 StationEnv 游标；如果 snapshot() 不能原生恢复，允许**从 reset + 规范化动作公共前缀重放**重建，推荐优先采用这个可审计办法。
- 复制同一前缀得到的两份真实环境必须有完全相同的指纹和合法候选集合，之后才允许在不同分支施加动作。

## 3. 第一组：RP6-A Actor 动作选择质量审计

### A1. 实际建立首次分歧数据集

针对三 seed × 固定分配 × 训练/验证实例重放 A/B greedy：找到公共前缀下第一处不同非强制 START/PASS，并保存：

- 当前时间、工厂/工作站、完整动作 mask、每个合法候选的 stage/alternative/station/worker/robot/mode/duration/object_conflict_group、资源占用、DAG 前驱及后继最长路径估计；
- A/B 对其**各自当前站合法候选**的 logits、probs、argmax，是否属于强制决策；不共享一个假 mask；
- 该动作前后的其他工作站合法 START 变化、阻塞的 stage 个数、是否有更慢加工组合和无益真实 WAIT；
- 最终合法 schedule、Cmax、各 stage START/END、PASS/WAIT、资源占用、关键瓶颈。

若两条 rollout 没有可对齐公共非强制分歧，记录为“未找到”，不凭最终 Cmax 差推测首动作。

### A2. 完整合法候选反事实

对选中的同状态决策枚举当前**工作站的全部合法 START/PASS**；不要让 Actor 选择原掩码以外的动作。对每个动作：

1. 从相同前缀重建真实 EventEnv + StationEnv；
2. 强制提交被检查动作，验证其合法；
3. 记录动作即时造成的资源/合法候选差异；
4. 用统一、冻结、预先指定的后续策略完成整个厂内真实排程；
5. 用 validation/consistency.py 独立校验，再记录 Cmax 与完整 trace。
6. 对关键样本另外用 A 各自后续策略、B 各自后续策略跑对照，明确不同续策条件下不能把 Cmax 全归因于首动作。

比较实际选择与所枚举候选中最好的真实 Cmax：

L_act(s) = Cmax(s, a_policy; continuation) - min_{a∈Legal(s)} Cmax(s, a; same_continuation)

指标：conditional action regret、optimal/tie hit、Top-3 hit（仅当合法候选数>=3）、概率排序与负 Cmax 关联、错误组合/错误排序/过度 PASS 分组；报告同种子/实例聚类后的汇总，不把一个工厂同一轨迹中的几十个状态当独立样本。

### A3. 具体机制案例

至少给出有益让出与有害让出、资源组合更慢、关键阶段顺序失当的**实际可复核**例子；某类别不存在时明确“未观测到”。至少保存一个较大退化和一个较大改善的完整前缀 + 动作 + 后续排程对照，不能只展示平均数。

## 4. 第二组：RP6-B 固定站序与跨工作站协调诊断

### B1. 站序的隔离实验（冻结模型）

在诊断用 wrapper 中实现四种工作站先后顺序：

- B0：原固定排序；
- B1：固定逆序；
- B2：完整 round 后循环轮换首站；
- B3：完整 round 后使用冻结 seed 的随机排列。

所有组相同实例、分配、checkpoint；独立执行 EventEnv START、合法掩码、安全 PASS 和真正时钟推进。不得直接修改生产版 StationEnv 默认 station_ids。若要调整诊断 wrapper 的“后续工作站合法 START 检查”，必须按当前诊断顺序计算，确保 PASS 不会制造无事件死锁。

**控制要求**：站序是本组唯一人为操控因素；候选 id、站 ID、Actor 的特征编码和 checkpoint 不随编号重排被破坏。固定随机序必须记录每轮顺序。特别说明站序改变后模型的观测分布可能偏移，故 B1-B3 属于**冻结策略的诊断性反事实**，不能直接视为训练后新算法表现。

输出每组同实例配对的完整 Cmax、合法率、active WAIT 时间、PASS、机器人利用率、站序第一优先权及关键路径延误的变化。保留变差案例。

### B2. 共享资源优先权对照

在一个物理时刻至少两个工作站拥有共享同一工人/机器人且互相冲突的合法 START 时，重建该状态，比较 K1-first / K2-first 的真实序贯动作执行及统一后续策略。若先站 START 使后站候选被屏蔽，明确记录屏蔽的真实 alternative_id/stage_id、资源占用持续时间、后续排程和 Cmax。

定义条件性协调损失：

L_coord(s) = Cmax(original-first; fixed_suffix_policy) - min_k Cmax(k-first; fixed_suffix_policy)

这里 k-first 必须是经同一 EventEnv 合法执行的**具体动作路径**，不能绕过前站决策、不能强行非法启动；必要时前站执行合法 PASS。记录状态可达性、轮次和事件边界。

### B3. D3QN 同状态动作比较（支持但不强行推断）

先确认 PR12-14 D3QN checkpoint、实例及特征协议是否能在同一实例/分配/物理 EventEnv 状态下有效加载，并核对当前可用版本。若不能，明确报告阻断原因，不得虚构 D3QN 动作。

可以比较同一物理状态下 MAPPO 首站合法集与 D3QN 的全厂 START/WAIT 合法集的覆盖和所选真实 action（以 canonical stage/alternative 为准）。用相同固定后续策略得到可比条件性 Cmax。

**不可比较**：两模型网络 logits/probs 与 Q 值数值绝对大小；MAPPO 的局部 PASS 与 D3QN 的全厂 WAIT 视为同一个动作；在 D3QN 训练域与 MAPPO 不一致时直接以原 checkpoint 性能做算法优劣因果解释。

本节应判断“协调机会是否受结构限制”，而非宣称 D3QN 网络架构天然优于 MAPPO。

## 5. 第三组：RP6-C 终局奖励、Critic 与实际 PPO 优势机制审计

### C0. 源码确认门槛

实际核查 upper/ppo.py、lower/env.py、lower/quality.py 和 D3QN 奖励；汇总 gamma、reward scale、active mask、Return、old Critic V、fixed_active_normalized、Adam 更新时机及 episode boundary。**不要写 GAE，除非实际代码确实实现了**。审计真实 PPO update 中的优势值，不能凭教学教材推测。

### C1. 奖励稀疏度与时间结构

从真实完整 trajectory 统计非零 reward 比例、完整微决策长度、物理时钟推进次数、各次 PASS 是否产生真实时间推进、有益协同动作距离终局的微决策步数与物理时间跨度，以及每模型 reward scale。

对比 MAPPO 与 D3QN 时统一成原始 Cmax 和各自公式解释，不可拿不同 scale 下的 raw reward 数值比较训练质量。

### C2. Critic 估值误差

对预先选定的竞争/非竞争状态，冻结 Actor，分别从**相同状态**进行 N 次随机续行（固定、成对可复现 seeds），用真实合法完整轨迹计算回报 G；估计 Monte Carlo V_hat(s) 并与保存的旧 Critic V(s) 比较。

报告 MAE、RMSE、explained variance（若样本方差过低则标为不适用）、按 early/mid/late 与 conflict/nonconflict 分层误差、置信区间或基于实例聚类的分布。避免把单次采样回报称为精确真值。

### C3. 当前训练优势 vs 同状态反事实 Q/Advantage

对每个有多个合法动作的代表状态，按**相同的冻结后续策略协议**对每个合法动作重放完成排程，得到

Q_CF(s,a) = mean[-Cmax(s,a; suffix_seed)/Tref]，
V_CF(s) = sum_a policy(a|s) Q_CF(s,a)，
A_CF(s,a) = Q_CF(s,a)-V_CF(s)。

使用该策略对应的自身合法 mask 和 scale。与**真实 PPO rollout 中实际选中动作**的 raw advantage = G - old_V、fixed_active_normalized 优势进行匹配；仅对实际采样过的动作存在真实训练优势。未采样动作不得凭空填写 PPO advantage；如需比较，必须另作受控随机采样、多次续行并明确标为“诊断估计”。

输出相关性、方向一致率、false positive（有害行动获正向训练信号）、false negative（有益 PASS 获负向信号）、归一化前后符号变化；应给出足够样本和置信范围，不根据单个 action 判断奖励失效。注意 Critic 的 V(s) 是状态价值，不等于每个动作的 Q(s,a)。

### C4. 替代奖励的**离线**重算，不训练

在**完全同一条已执行轨迹**上离线对比：

- C0：原终局 -Cmax/Tref；
- C1：物理时间增量 -Delta_t/Tref；
- C2：势函数型塑形 r'_t = r_t + gamma*Phi(s_{t+1}) - Phi(s_t)（仅在定义合理、terminal Phi=0、检验和证明端点不引入非预期目标改变后进行；否则标记未执行）。

gamma=1 时，对于时钟起点0的完整调度，sum(C1)=-Cmax/Tref；对在时刻 tau 的中间状态，后续 return(C1)=-(Cmax-tau)/Tref。原终局回报则是 -Cmax/Tref，因此同状态相差 tau/Tref（行动无关常数）。**这不意味着时间增量奖励天生改善 Actor 正确排序；它可能改变 Critic 学习的数值特征，但若没有重新训练，不能宣称奖励改善带来性能提升**。

只检查终局总和一致、每步非零占比、值目标的阶段分布/方差及安全性；正式“奖励是否提升 Cmax”的验证推迟至 RP7 单变量重训。

## 6. 运行预算与可复现性

先按既有训练/验证源，固定三 seed、三种合法分配、A/B 两组进行预检和重放。基于真实数量预算，建议：

- 诊断状态：力争 >=100 个跨站共享资源竞争状态、>=50 个非竞争状态；不足如实报告。
- 同状态枚举：优先枚举全部合法站内 START/PASS；动作过多时，冻结固定采样算法并记录覆盖率，至少涵盖 Actor argmax、主要替代资源组合和合法 PASS。
- 每状态/动作最少一次**确定性共同续策**；对最关键且有随机性的不超过20个代表状态/动作使用20个固定成对种子估计 MC，先小规模 preflight 检查运行成本。
- 若运行预算超过可用资源，在冻结结果之前明确写出 cap（建议最多 5,000 次真实完整反事实 rollout）和状态/动作均匀采样方法，不能悄悄只保留有利结果。超过预算后记录未完成数、失败及理由。
- **每个完整排程都通过独立校验**，真实实例约束包括订单归属、DAG、H/R/H&R 资格及工作站/工人/机器人/对象组冲突、释放时间、非抢占和排程完整性。
- 输出运行命令、随机种子、系统/库版本、输入/输出 hash、每模型 actual inference/rollout time，以及无效、不可重放、超时、模型不兼容等所有失败案例。
- 统计用实例/分配/种子层级分析，不能把同一轨迹内部的多个状态或重复种子当独立样本做显著性宣称。

## 7. 实际工程实施与独立入口

在现有 Chapter_four_scheduler 工程内添加诊断模块，推荐但不强制机械照搬如下命名；必须先看仓库已有结构后确定最终路径：

~~~text
Chapter_four_scheduler/
  diagnostics/rp6/
    source_audit.py
    replay_state.py
    first_divergence.py
    action_counterfactual.py
    station_order_probe.py
    conflict_probe.py
    d3qn_probe.py
    reward_credit_probe.py
    summarize.py
  formal_benchmark/run_rp6_diagnostics.py
  tests/test_rp6_*.py
  reports/P4_C04_F0_RP6/
~~~

一个统一 Python -m 独立入口至少支持 prepare/audit/action/coordination/reward/summary（可用 --stage 参数），以及 smoke 和完整运行。命令示例（**由 Codex 实现并在 README 列出真实完整参数**）：

~~~bash
cd Chapter_four_scheduler
python -m formal_benchmark.run_rp6_diagnostics --stage prepare
python -m formal_benchmark.run_rp6_diagnostics --stage audit
python -m formal_benchmark.run_rp6_diagnostics --stage action
python -m formal_benchmark.run_rp6_diagnostics --stage coordination
python -m formal_benchmark.run_rp6_diagnostics --stage reward
python -m formal_benchmark.run_rp6_diagnostics --stage summary
~~~

允许复用现有现成 API、checkpoint 加载器、记录和 validators；不要从头开发一个新的调度器或完整CP-SAT。隔离 wrapper 必须对原正式实现无副作用。诊断入口禁止意外调用训练；缺文件、SHA 不一致、非法动作、不完整排程都必须显式失败或登记，禁止 silent fallback。

## 8. 测试与验收（不可只写报告）

至少覆盖：

1. 与冻结 RP5 原始贪心排程的**完整零改动等价**：同实例、同输入、同 checkpoint、同原站序下，新增日志/诊断 wrapper 不改变原排程和 Cmax；
2. checkpoint SHA 与 31/40 维模型加载、Actor logits/probs 和合法 mask 一致；
3. 公共前缀回放在相同 state_version、资源占用、cursor、legal actions 下完全一致；旧 token 重新构造；
4. 任意强制动作必须在真实掩码内；PASS/WAIT 语义分别正确；
5. 站序变化只发生在诊断 wrapper，保留下一站 PASS 安全、时钟推进、完整合法排程；
6. MAPPO gamma=1 的回报、冻结 old-V 优势、active mask 与原 PPO 代码数值一致，明确非 GAE；
7. 不同的 MAPPO/D3QN reward scale 与微决策步数被正确隔离；完整 Cmax 与独立验证一致；
8. A/B 差异、无法对齐的分歧、回放失败、无效样本、无益 PASS、改善/退化案例全部归档；
9. 保留 RP5 既有342项 pytest 通过，新增 RP6 测试不能破坏既有测试；
10. 诊断过程中原RP3/RP4/RP5数据、模型、代码与历史归档的 SHA 不得被覆盖。

RP6 **不设“必须优于D3QN/必须降低Cmax”的指标门槛**，因为只做机制诊断；实际验收在可复现的首动作分歧、合法反事实、站序对照、Critic/优势分析与负结果完整性。

## 9. 最终交付（全部执行后提交独立PR）

目录 Chapter_four_scheduler/reports/P4_C04_F0_RP6/ 应至少包含：

- README.md（完整原生运行命令、输入与版本、预算、输出索引）；
- source_audit.md（文件/函数/行号、奖励与动作机制真实性、与原先假设的差异）；
- frozen_manifest.json（数据、checkpoint、分配、seed、sha 和抽样门禁）；
- first_divergence.jsonl / csv（每例公共前缀与首次非强制分歧）；
- action_counterfactual.csv/jsonl（候选、logits/probs、反事实 Cmax、条件性 regret、非法/失败）；
- station_order_comparison.csv（B0-B3 配对结果）、resource_conflict_cases/（完整重点案例）；
- reward_credit_audit.csv/json（终局/增量回报、Critic MC、raw/fixed 优势、方向一致率与异常）；
- 独立排程校验摘要、全量失败与退化、pytest.txt、sha_manifest.json；
- **RP6_机制诊断总报告.md**：摘要结论表明确逐项区分“已证实/反事实条件下支持/仍未知”，按证据强弱建议下一轮 RP7 只修改哪个机制，并给出最小改动文件和新的受控训练方案；不得宣称 RP7 已经执行。

如体积较大可 gzip 存储原始 trace，并在 GitHub 仓库内提供可复现且可定位的文件索引；如果受 GitHub 文件大小限制，应在报告中公开限制及经过验证的存储位置/校验方式，不得声称不存在的上传已完成。

**必须实际执行**：代码实现、smoke、冻结数据、真实 EventEnv replay、A/B 动作审计、站序探针、奖励信用分配检查、独立排程验证、完整回归测试和报告生成，然后 commit、push，并向 PR #16 分支发起独立 RP6 PR。最终向用户返回：分支名、commit SHA、PR 链接、具体结果目录、实际运行预算、核心证据与仍未确认问题。如实现受限，可提交真实完成部分，但必须明确不能完成的项目及其原因，禁止占位成果和伪造数值。

## 10. 本轮绝对禁止

- 在 RP6 临时换用新 Actor、增维模型、修改奖励、调整梯度更新或重训；
- 把 PR15/16 的**不同测试批次**数值直接相减推断技术改进；
- 用 RP5 已看过的新测试集选择策略/改机制；
- 为突出 MAPPO 而削弱 D3QN，或者将工作站级 MAPPO 与全厂 D3QN 误作仅比较网络结构；
- 把“工时溢价增加、WAIT更多”等相关现象写成单个错误动作已证实的因果；
- 声称 PPO 使用 GAE、声称纯 state-only Critic 输出 action-Q、声称增量奖励天然改善 credit assignment；
- 任意丢弃不利 seed、非法动作或退化案例；无校验即接受排程；
- 将 PR 合并 main，或覆盖历史实验资产。

## 11. 最后执行顺序（Codex 直接照办）

1. 从固定 commit 建分支，先只读核对 PR #16、源码与文件清单，生成 source_audit；
2. 实现可重放的同状态公共前缀、动作 mask/环境 fingerprint、全量日志、校验测试；
3. 对 A/B 真实训练/验证集跑 first divergence 和 action counterfactual；
4. 实施 B0-B3 诊断站序与共享机器人优先权对照，能接入 D3QN 则做同物理状态诊断，不能则记录阻断；
5. 冻结同状态样本运行回报、MC Critic、真实 rollout 优势及奖励重算；
6. 出完整结果/排程/失败分析与总报告，跑全量 pytest 与独立校验；
7. 提交 PR，严格 base PR #16 分支，返回关键可审计证据和下一步 RP7 的**单机制**方案。

**最终目的：用真实动作级证据判断下层MAPPO主要缺陷来自 Actor 排序、固定站序的资源可达性，还是 PPO 训练信用分配；在 RP6 结束前不擅自重写算法。**
