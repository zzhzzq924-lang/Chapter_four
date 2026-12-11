# P4-C04-F1：第四章七种完整调度算法统一正式实验——Codex实际开发与运行任务书

**状态：待执行，不是已完成的七算法实验结果。目标：一次性把七种算法都真正训练/搜索、评估、合法性验证、生成论文结果、提交独立PR。**

## 0. 固定研究对象和确切七算法清单

仓库 zz hzzq924-lang/Chapter_four（使用时删除名字中间用于防自动格式化的空格，正确仓库名为 zzhzzq924-lang/Chapter_four）。
代码基线为 PR #18 experiment/p4-c04-f0-rp7-rotating-order-controlled-training 的固定 commit 639f7589db684408e56792d158441140581136fe。
RP8 PR #19 和 RP9 PR #20 已失败并明确停止下层开发；**原正式下层固定31维 QualityMAPPO + B0站序+原Critic/PPO/终局奖励**。RP8显式仲裁和RP9时间增量奖励均不加入正式Proposed。任务书分支 docs/p4-c04-f1-formal-seven-algorithms-task 只用于读取，**不是实验分支base**。

**严格七种（顺序和命名冻结）：**
1. **GA**：Genetic Algorithm，遗传算法；完整订单分厂+阶段优先级+合法H/R/HR人机替代候选+真实事件等待的联合随机键搜索。
2. **DE**：Differential Evolution，差分进化；使用仓库已有SciPy源码快照 + RandomKeyDecoder，必须本次从零独立运行真实DE，不能复用PR12/RP13旧最优归档。
3. **DQN**：Deep Q-Network，普通单Q深度Q学习；独立双层分厂和厂内网络训练。**不允许把D3QN换个名字**；按同Tianshou版本，关闭Double与Dueling分量并核实 target-Q 源码行为。
4. **D3QN**：Dueling Double DQN，结合Double DQN与Dueling的现有Tianshou实现；本次与DQN在相同数据域按3seed**重新真实训练**上层及下层。
5. **PPO–IPPO**：上层PPO + 下层Independent PPO（独立价值函数/工作站本地观测，禁止全厂集中Critic）；与本文算法同工位动作语义、相同EventEnv/掩码。
6. **Discrete SAC**：离散Soft Actor–Critic；上层订单分厂与下层合法阶段/人机候选分别训练，双Q、熵温度、target更新与动作掩码均真实生效。
7. **PPO–MAPPO（本文方法）**：已有反馈感知H2上层PPO + 冻结正式B0下层31维QualityMAPPO（共享Actor、集中Critic），训练/验证域须与其它RL方法一致。

**禁止额外计入第二章的KG-ALNS、CDR2/3/4、VNS、CP-SAT、RS或把RP8、RP9作为新算法。**恰好七种算法；GA、DE与强化学习是不同算法类别，报告计算预算差异不能伪称完全同训练量。

每个算法**必须独立生成完整订单分厂与厂内调度方案**。禁止固定相同订单分厂作为主对比（那会丢失上层决策），但可以另做同分厂诊断。评价目标统一 global Cmax=max_f Cmax_f。完整调度包括合法订单分厂、DAG阶段加工顺序、工位/人/机器人资源选择、H/R/HR协作模式、真实开始结束与合法EventEnv状态。

## 1. 先审计现有真实源码，不盲目重造

应首先查阅：
- Chapter_four_scheduler/formal_benchmark/algorithms/d3qn.py：当前确实调用第三方已归档Tianshou 2.1.0 Double DQN、ReplayBuffer/target update，CandidateDuelingQ单独封装。
- Chapter_four_scheduler/formal_benchmark/decoders/d3qn_env.py：真实全厂START/WAIT下层接口，DQN/D3QN可复用同一个候选/掩码/归一化观测。
- Chapter_four_scheduler/formal_benchmark/algorithms/de.py 与 decoders/random_key_decoder.py：已有SciPy DE源快照及订单分厂+阶段优先级+人机候选+真实WAIT四段随机键编码/确定性EventEnv解码。GA和DE必须使用同一解码器语义。
- Chapter_four_scheduler/third_party/f0_sources/tianshou/algorithm/modelfree/discrete_sac.py：确有离散SAC源码，检查相关策略、双Critic/temperature/target/replay接口；外部源码和许可证保留完整。PPO–IPPO可复用项目现有 PPO更新，但其Critic必须局部。
- Chapter_four_scheduler/upper/h2.py、upper/env.py、upper/ppo.py、lower/quality.py、lower/env.py、lower/train.py、lower/quality_io.py、allocation/coordinator.py、engine/event_env.py、validation/consistency.py。
- Chapter_four_scheduler/evaluation/h2_train.py、evaluation/h3_rp1.py、formal_benchmark/run_unified_evaluation.py、unified.py、common.py及RP2预检报告；这些是早期参考，不是本次正式结果。
- RP7/8/9报告与branch目录：特别检查PR18曾将RP7新增文件写入仓库根目录，与 Chapter_four_scheduler/ 包根分离；RP9已使用 VariableMemory.padded() 在PPO update边界对变长候选做非变异padding。
- 严格核对各历史训练的真实时长与动作步计数。RP9代码曾将 ex['decision_count']（含局部PASS的微决策数）计为 physical_steps，**这不是真实EventEnv START/WAIT步数**；本次必须用实际START与真正EventEnv物理WAIT/推进的可审计计数，并同时记录微决策数，不得沿用误称。
- 仓库历史存在名字中含反斜杠的路径；Windows干净checkout可能失败：新独立worktree实际复现源码树与依赖，必要时只修复新实验入口/在独立构建目录操作，不修改历史提交或覆盖旧资产。

在 results/source_audit.md 记每种算法：源码位置、基础依赖（版本、MIT/BSD许可证）、模型结构、输入特征维数、动作空间/约束掩码、训练更新路径、实际checkpoint来源与SHA。现有 GA/DQN/PPO–IPPO/Discrete SAC 主实验实现不存在时必须**真正补充模块**，不能把缺失方法从主表删除或用Random替代。

## 2. 冻结可比的统一实验协议：先训练，后唯一独立测试

### 2.1 数据和模型选择

- 在任何正式训练/调参前冻结 train/validation/new_test 划分：沿用合法多工厂装配实例生成器、内容SHA去重、实例大小与资源配置分层（2–3工厂、4–10订单、不同工位/人/机器人配置、H/R/HR及DAG、订单释放）。
- 对已经用于 RP2–RP9 的全部可访问测试、旧train和validation做内容去重；本次**新独立测试至少18个**，建议种子区间从 20268300 到 20268317，真正去重后冻结为 data_manifest.json。若该区间冲突，按事前固定规则递增种子而非根据测试得分重抽。
- 新train/validation可复用已冻结同域训练集（防止数据接口反复更换），但所有RL算法必须按**同一train/validation名单**训练与选模型；训练前冻结3个共同模型种子，建议 20268411、20268412、20268413。
- **测试严格封存**：所有7算法的模型选择、超参、GA/DE代数/搜索预算、随机种子、算法版本SHA冻结完成前，禁止运行正式新测试Cmax；正式测试仅一次整批解封，不因某算法输而再修改方法或选择模型。
- 不能用RP7、RP8、RP9已见测试报告数拼入正式新测试，不能用同一新测试来选择GA交叉率、DQN epsilon、SAC温度、MAPPO种子。
- 测试不强迫固定同一分厂，因为全方法要完整优化订单分厂；每算法在同一原始instance上输出其自己合法的分厂与全部厂内排程。必要时另输出固定分厂诊断（不代替主指标）。

### 2.2 训练/搜索资源（固定预注册，不因结果改变）

- 所有学习算法（DQN、D3QN、PPO–IPPO、Discrete SAC、PPO–MAPPO）均按3seed独立完成实际上/下层训练，保存initial/best/final、训练曲线和模型SHA。建议**下层每种子真实6000 EventEnv物理操作/事件推进**，上层每种子**240个真实完整分厂反馈episode**作为参考协议；模型可能具有不同 replay/update 次数，应完整报告差异，不伪装为同算力。
- 上层训练时先按验证集固定所选下层权重，再训练上层（独立PPO、DQN、D3QN、SAC上层按对应算法）；H2 PPO上层的真实前缀重排反馈必须由**该算法自己冻结的下层**运行。严禁H2验证/训练上层永远硬编码MAPPO而声称其他算法独立训练。
- 本文 PPO–MAPPO 的下层使用原B0结构，可**从RP3的31维合法source预训练权重出发，三seed做同训练域的受控继续训练**，在验证集选best后冻结，再训练H2上层；若决定直接固定已有RP7 B0 best，需写明历史预训练成本以及与其他算法训练源差异，不能宣称所有方法严格等训练。
- DQN与D3QN：同源候选观测与mask、ReplayBuffer容量、train lower/upper流程和同seed预算。DQN使用普通Q网络且禁止Double与Dueling，D3QN使用双Q选择/评估分离以及Dueling头；源代码审计证明差异。不能从D3QN导入参数后假称普通DQN从头训练。
- PPO–IPPO：下层各工位的Actor共享/独立参数形式应事前固定（建议共享Actor以只比较Critic集中程度、各站各自本地值函数），必须**取消全局集中Critic输入**，但保留相同31维本地候选和相同EventEnv/资源掩码，实际训练每站策略/优势。上层继续采用反馈感知PPO，避免将本文H2上层变成单算法独享优势而不披露。
- 离散SAC：完整mask-aware categorical policy，双Q与目标Q、温度学习或固定alpha事前注册、ReplayBuffer、合法terminal、上下层真实参数更新。必须跑完整episode与独立验证，不可直接复制PPO代码并改名字。
- GA与DE不做模型预训练，必须**对每个新测试实例、每个搜索种子重新优化**，均使用相同RandomKeyDecoder四段表达/约束解码、相同合法EventEnv、相同最大objective解码次数。建议两者均24个初始种群+20代每代24个新个体，即**504次实际完整系统评价**每实例每种子，若SciPy DE真实nfev不恰为504记录并修正统一预算；GA做真实选择/交叉/变异/精英保留和对应收敛轨迹，不调用DE搜索伪装GA。
- 三个种子用于全部七种算法；如成本过高不得悄悄把后四种减成2seed。将算法规模、物理步、更新次数、objective eval、训练秒、模型推断秒、完整优化搜索秒分别列出；推断时间≠训练时间≠GA/DE离线搜索时间。
- 训练源SHAs、代码hash/版本、模型hash、全部超参数、统一验证best准则（Cmax严格下降且保留最早并列）、测试门禁，必须写入formal_protocol.json，运行后不得更改。

## 3. 七个独立完整调度adapter的验收

所有algorithm adapters必须采用相同可检验结果协议：
- input：完整多工厂原始Instance + 冻结模型/算法超参 + 随机种子。
- output：完整合法FactoryAssignment、所有Stage对应具体工位+H/R/HR+worker+robot+object互斥、实际start/end时间、资源占用trace、所有已完成阶段、global Cmax、算法版本/checkpoint SHA、seed、真实wall time。
- GA/DE输出同RandomKeyDecoder生成的四段随机键与迭代最优轨迹；DQN/D3QN/Discrete SAC下层输出真实全厂START/WAIT；IPPO/MAPPO按原工作站逐轮微决策执行，清楚区分局部PASS和真实EventEnv WAIT。
- 无论算法内部actor/critic是否使用不同观测，**都只使用实例可观测信息和合法动作**；不允许在验证或测试中偷看未来轨迹、反事实最优解或另一个算法的测试表现。
- 所有算法必须经同一个 validation/consistency.check_schedule + check_result 独立检查；目标Cmax必须根据最终工序最大结束时刻重新计算，并与算法日志一致。
- 测试中若出现错误/非法动作/超时/不完成，原始异常、具体seed/instance和计时完整保存，**不能静默使用GA/DE/固定规则替补**，不能只报告可行子集的平均值。出现阻断先修复工程错误并重新执行原固定完整协议，不挑选有利样本。
- 必须核验所有7个adapter对同一小实例(1、2、3工厂)可完整运行，非空状态合法mask，DQN普通与D3QN真实网络结构差异，PPO–IPPO确实没有集中Critic，SAC双Critic/alpha更新，GA真实交叉变异，DE真正调用SciPy源实现。

## 4. 必须真实运行的工作量与最终交付

建议正式独立测试18实例、每算法3种子：
**7 × 3 × 18 = 378组完整系统主测试记录**（其中GA/DE每条须从头搜索；GA和DE各18×3×504=27216次真实EventEnv完整解码评价，共54432次GA/DE目标函数调用）。此数量是目标，不是已完成数；必须报告实际成功/失败/重试等。

正式输出：
1. 七算法主对比表：各算法global Cmax均值/标准差/中位数/最好/最差，按新实例规模分层与多厂资源配置分层；逐种子、逐实例raw csv，顺序固定GA、DE、DQN、D3QN、PPO–IPPO、Discrete SAC、PPO–MAPPO。
2. 一张七算法Cmax主对比图（学位论文可用），规模分层图；GA/DE真实迭代收敛、所有RL算法真实训练/验证曲线；如学习曲线x轴物理步与上层episode不同，要分图展示不能混淆。
3. 独立合法率、非法/失败数、物理计算秒、RL训练秒、在线推断秒、GA/DE完整搜索秒。不给训练时间缺失项补0。
4. 对比每算法与提出方法的配对差值、每seed差异、**以独立实例为聚类单位**的Bootstrap95%区间，不把相关种子记录当独立案例。正式主结果无选择性删减。
5. 至少两个典型实例的工序-工位-人机协作排程与资源占用说明，解释GA/DE搜索与RL的训练/推断差异，不臆造领先。
6. 全部训练/测试raw JSONL、完整结果Schedule/assignment、资源及事件trace、运行wall time、合法性验证结果、日志、模型checkpoints、SHA manifest、所有失败/退化、完整pytest输出与可复现README。
7. 结论**不要求本文方法必须排名第一**；若PPO–MAPPO表现不佳也必须原样入表，避免按测试调整参数。

## 5. 建议代码目录与独立命令入口

新实验分支（以PR18 SHA为真正代码base）：
experiment/p4-c04-f1-seven-algorithms-formal-comparison

仅在原项目正确包根 Chapter_four_scheduler/ 中实现（需先干净检出预检），建议：
~~~text
Chapter_four_scheduler/
  formal_benchmark/f1_data.py
  formal_benchmark/f1_protocol.py
  formal_benchmark/f1_train.py
  formal_benchmark/f1_evaluate.py
  formal_benchmark/f1_report.py
  formal_benchmark/run_f1_seven_algorithms.py
  formal_benchmark/algorithms/ga.py
  formal_benchmark/algorithms/dqn.py
  formal_benchmark/algorithms/ippo.py
  formal_benchmark/algorithms/discrete_sac.py
  tests/test_f1_seven_algorithms.py
  reports/P4_C04_F1_SEVEN/
    README.md
    formal_protocol.json
    source_audit.md
    train_manifest.json
    validation_manifest.json
    test_manifest.json
    initial_checks/
    training/
    validation/
    test/
    convergence/
    plots/
    main_seven_comparison.csv
    per_instance_seed_results.csv
    performance_and_timing.csv
    all_failures.json
    seven_algo_summary.json
    pytest.txt
    sha_manifest.json
    F1_第四章七算法正式对比报告.md
~~~

独立入口要求能够实际执行下列阶段（下面是CLI约束，需实现而非假装已有）：
~~~powershell
python -m formal_benchmark.run_f1_seven_algorithms --prepare
python -m formal_benchmark.run_f1_seven_algorithms --preflight
python -m formal_benchmark.run_f1_seven_algorithms --smoke --all-algorithms
python -m formal_benchmark.run_f1_seven_algorithms --train-all --seeds 20268411 20268412 20268413
python -m formal_benchmark.run_f1_seven_algorithms --freeze-selection
python -m formal_benchmark.run_f1_seven_algorithms --evaluate-all
python -m formal_benchmark.run_f1_seven_algorithms --report
python -m pytest -q
~~~

必须支持断点重启/进度清单，但重启后不得重复计入部分成功、不得覆盖已完成数据或改变test manifest。搜索算法评价与RL训练日志的hash对齐，任务完成要有一份包含7×3×18全部条目的COMPLETED.json（真实计数），任何缺失则failed/partial而不是completed。

## 6. 具体执行顺序、PR与停止条件

1. 首先从PR18固定commit创建独立实验分支。只读检查现有GA/DE/D3QN和本文完整H2+MAPPO/历史RP2、RP3训练入口，核对PPO-IPPO、DQN、离散SAC确实缺口，形成简短source_audit。
2. 实施GA、普通DQN、PPO–IPPO、Discrete SAC四种真正独立算法；DE、D3QN和PPO–MAPPO可复用已验证方法，但**不能直接将旧测试分数当成本次正式分数**，所有七算法都要本次完整同源训练/搜索。
3. 一次冻结数据/超参数/模型起点/资源与验证规则，并加test解封门禁，先在各算法小实例上做smoke、合法性与实际参数更新。
4. 按同一个训练/验证数据集跑所有RL算法3seed、保存best；对搜索方法登记GA/DE初始pop与评价预算，冻结算法配置。
5. 所有算法/种子的训练选优和模型SHA都冻结后，正式解封**同一批全新18实例**，一次性完成7×3×18完整调度，GA和DE须当次重新搜索不是直接评估旧vector。
6. 完成所有正式算法实例的schedule独立验证、真实计时、逐实例与种子统计、规模曲线、GA/DE迭代曲线、报告和完整原始数据。全部既有回归+新增测试须实际通过；不能假定历史374 passed代表本次通过。
7. 提交独立GitHub PR，base指向 experiment/p4-c04-f0-rp7-rotating-order-controlled-training（PR18分支），**不合并main**，附实际commit、报告、运行命令及测试原始证据。
8. 最终回复：7算法名称+源版本+训练/搜索实际次数、每个算法3seed×18的完成进度，统一主表及对照、合法率、是否存在未跑完/错误、真实PR/commit/报告路径。

**硬要求：本轮要真的跑完七种，不能仅创建空入口、只生成任务书、把7缩成3、或让用户再次确认名单。遇到阻断诚实给出无法完成部分和最小可执行修复；任何不存在的正式结果严禁编造。**
