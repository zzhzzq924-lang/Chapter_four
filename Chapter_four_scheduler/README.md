# Chapter Four Scheduler — B / C / U1 / RP1

## P4-C04-F0-RP5：阶段风险修正与同起点继续训练

本轮是下层特征和权重继承的受控实验，不是已证明的新正式MAPPO，也没有完成上层重新训练。新阶段级any/full/criticality/mean-loss风险及双方合法stage上下文共9维；原MLPActor仅首层31→40，新增列0，旧其余Actor和Critic权重严格复制。A/B均同seed RP3旧best、空Adam、相同采样RNG重置、同58bank/6验证与6000物理步预算。保持所有旧入口及模型/结果不变。

```powershell
python -m formal_benchmark.run_cross_stage_warmstart --prepare
python -m formal_benchmark.run_cross_stage_warmstart --smoke
# 依次对20262111、20262112、20262113运行两组，每个命令只执行一次
python -m formal_benchmark.run_cross_stage_warmstart --arm quality_continue --seed 20262111
python -m formal_benchmark.run_cross_stage_warmstart --arm cross_warmstart --seed 20262111
python -m formal_benchmark.run_cross_stage_warmstart --arm quality_continue --seed 20262112
python -m formal_benchmark.run_cross_stage_warmstart --arm cross_warmstart --seed 20262112
python -m formal_benchmark.run_cross_stage_warmstart --arm quality_continue --seed 20262113
python -m formal_benchmark.run_cross_stage_warmstart --arm cross_warmstart --seed 20262113
python -m formal_benchmark.run_cross_stage_warmstart --evaluate
python -m pytest -q
python -m formal_benchmark.cross_stage_report
```

新12测试配置/seed/3固定分配预冻结，六任务选优完成才解锁。原始数据引用及SHA、零步等价、全部模型/Adam/原始训练与验证/测试、诊断和结论见`reports/P4_C04_F0_RP5/`。已有结果拒绝混写，不根据测试追加训练；完整复现使用另一个干净checkout并先归档已有RP5输出。

## P4-C04-F0-RP4：独立跨工作站Actor与固定分配对照

新增`lower/cross_station.py`及独立Checkpoint版本`rp4-cross-station-v1`。保留原31维及原集中Critic，增加4个候选阻塞风险和5个实时其他站合法START上下文，通过原FJSP MLP融合。原排序/PASS/WAIT协议、EventEnv、PPO.update、Adam、奖励和旧模型加载路径不变。

```powershell
python -m formal_benchmark.run_cross_station --prepare
python -m formal_benchmark.run_cross_station --pilot
python -m formal_benchmark.run_cross_station --seed 20262111
python -m formal_benchmark.run_cross_station --seed 20262112
python -m formal_benchmark.run_cross_station --seed 20262113
# 三份正式完成凭据核对后才开放新测试调度
python -m formal_benchmark.run_cross_station --evaluate
python -m pytest -q
```

结果目录`reports/P4_C04_F0_RP4/`。训练直接复用PR14的12/6/58冻结JSON及6000物理步预算，不训练上层；原MAPPO与D3QN仅使用原三个验证最佳下层。新9测试和3类固定分配预先冻结。保留初始/最佳/末，不根据测试改选，已有目录拒绝混写。源码/特征定义、原始排程、概率探针、全部退化、成本及结论见目录内报告。

## P4-C04-F0-RP3：同域、随机初始化训练与公平性验证

```powershell
python -m formal_benchmark.run_aligned_training --pilot
python -m formal_benchmark.run_aligned_training --freeze
python -m formal_benchmark.run_aligned_training --algorithm proposed --seed 20262111
python -m formal_benchmark.run_aligned_training --algorithm d3qn --seed 20262111
# 两个算法另运行20262112、20262113；全部六个任务完成后才可测试。
python -m formal_benchmark.run_aligned_training --evaluate
python -m pytest -q
python -m formal_benchmark.aligned_report
```

输出`reports/P4_C04_F0_RP3/`。新冻结12/6/9原始实例和共同58个厂内训练子实例，严格按内容去重及独立生成seed隔离。正式模型全部新随机初始化，保留既有H2/QualityMAPPO和Tianshou D3QN结构及更新路径。预检后冻结每种子6000个成功EventEnv START/WAIT、240个上层完整回合；在完整局部回合边界停止，允许一个回合内的物理步超额。MAPPO站点PASS另计，不充当物理事件。初始/验证最佳/末模型及全部训练/验证排程保存。

相同六例验证集选优，下层固定round_robin比较真实全局Cmax，上层使用各自冻结最佳下层。测试门禁要求六份真实训练和选择凭据完成；测试后不追加预算。原算法源码哈希不变。已有完整种子任务只校验并跳过，正在执行的同一任务等待其凭据，不覆盖或自动重启失败任务。默认无参数命令也可在全新输出目录依次执行预检、冻结、六个训练和评价。

固定分配只作诊断，不改主成绩。旧RP2模型在新测试银行上的推断另标为历史迁移诊断，旧DE不混入本轮；相同测试银行上的旧/新差距变化同时受重新训练、预算和初始化影响，不冒称纯训练域因果比例。报告与原始预算计数见本阶段目录。

## P4-C04-F0-RP2：冻结算法统一评测预检

```powershell
python -m formal_benchmark.run_unified_evaluation --prepare-only
python -m formal_benchmark.run_unified_evaluation
python -m pytest -q
# 回归进程结束后再运行独立计时，原始计时和分数保留。
python -m formal_benchmark.run_unified_evaluation --timing-only
```

输出在`reports/P4_C04_F0_RP2/`。复用F0原三个测试JSON；H3-RP1 upper_only历史验证选优的三个PPO模型配套冻结MAPPO seed51，D3QN复用两个best检查点，DE仅审核原六次搜索归档及重解码最佳向量，不运行新搜索。不训练、不按本轮成绩换权重或调参，已有输出时拒绝覆盖。

结果是预检而非独立论文测试：PPO–MAPPO/D3QN/DE平均真实Cmax为76.00/71.83/66.33，主结果21例全部可行。PPO三个上层种子共享同一下层；D3QN/DE各两个真实种子，不重复凑数。固定分配诊断支持优先检查上层分配迁移，不能将全部差距归因于MAPPO候选选择。完整阶段/工厂CSV、原始JSONL、耗时、源模型SHA、相对差距、全部退化及对比图见[统一评测报告](reports/P4_C04_F0_RP2/统一评测报告.md)。历史预训练总时间缺失处明确记录未知。

复现正式执行请使用新checkout并保留原结果后再移出已有RP2运行文件，不能将新旧回合追加为同一次。归档JSON容器比较只规范化tuple/list，不改变调度动作或数值；首次比较异常记录保留于attempt_01。

## P4-C04-F0-RP1：源码驱动的 D3QN 与 DE 完整调度

新增`formal_benchmark`，没有改写B/C数据和事件内核、PPO/MAPPO或原参考工程。D3QN直接运行保留的Tianshou 2.1.0快照的Double DQN/回放/目标网络/Adam；新增候选Dueling网络与上下层调度适配。DE直接运行保留的SciPy下载源码中的differential_evolution；独立随机键解码，不调用MAPPO。完整来源、许可证、论文相关页与改造边界见[源码对应说明](reports/P4_C04_F0_RP1/SOURCE_REUSE.md)。

使用Python 3.12，现有环境为`.venv-u1`。新环境安装：`python -m pip install -e ".[benchmark,test]"`。Tianshou源快照随工程保留，不必安装另一个PyPI Tianshou；SciPy下载版本为2.0.0.dev0纯Python优化器，实际支持库为SciPy 1.18.0，已做兼容验证，不声称编译了整个main。

```powershell
python -m formal_benchmark.experiment --freeze
python -m formal_benchmark.experiment --algorithm d3qn --seed 7 --smoke
python -m formal_benchmark.experiment --algorithm de --seed 7 --smoke
python -m formal_benchmark.experiment --algorithm d3qn --seed 20261811
python -m formal_benchmark.experiment --algorithm d3qn --seed 20261812
python -m formal_benchmark.experiment --algorithm de --seed 20261811
python -m formal_benchmark.experiment --algorithm de --seed 20261812
python -m pytest -q
python -m formal_benchmark.report
```

训练/搜索目录存在时拒绝覆盖；要复现实验，请在全新checkout运行，并将已有归档移至另一个保留位置后再运行，不能把多次运行追加混为同一次。`--freeze`只验证已冻结实例，不修改它们。日志为标准gzip JSONL，使用`gzip.open(path, 'rt', encoding='utf-8')`读取。

```powershell
python -m formal_benchmark.evaluate --algorithm d3qn --instance reports/P4_C04_F0_RP1/instances/test_1.json --upper reports/P4_C04_F0_RP1/d3qn_seed_20261811/upper_best.pt --lower reports/P4_C04_F0_RP1/d3qn_seed_20261811/lower_best.pt --output reports/P4_C04_F0_RP1/independent_d3qn.json
python -m formal_benchmark.evaluate --algorithm de --instance reports/P4_C04_F0_RP1/instances/test_1.json --seed 20261811 --population 24 --generations 20 --output independent_de.json
```

本轮预定每种子下层300、上层240回合；上层训练冻结下层最佳，真实前缀反馈不包含未来订单。DE每实例每种子24个体×(初始+20代)=504次实际完整排程评价。结论与全部退化结果见[验收报告](reports/P4_C04_F0_RP1/F0_RP1_验收报告.md)。该小实验不提供等算力正式优越性或广泛泛化结论。

## H3-RP1：瓶颈采样的最终针对性验证

```powershell
python -m evaluation.h3_rp1_diagnose
python -m evaluation.h3_rp1 --freeze
python -m evaluation.h3_rp1 --seed 7 --smoke
python -m evaluation.h3_rp1 --seed 20261611
python -m evaluation.h3_rp1 --seed 20261612
python -m evaluation.h3_rp1 --seed 20261613
python -m evaluation.h3_rp1_report
python -m pytest -q
```

protocol.json预先固定7训练、6验证、4全新测试及2历史回归实例。A/B/C各120回合；仅上层对照240，单独下层与均匀采样对照各120。B每回合用当前冻结下层和上层真实执行完整分配，按各厂实际Cmax识别瓶颈，60%从并列瓶颈均匀采样、40%从其他活动厂采样；全部并列时在全部活动厂中均匀采样。均匀对照从全部活动厂均匀抽取。所有局部及系统决策仍使用原MAPPO/EventEnv，奖励不变。每12回合PPO更新、每24回合验证，以验证全局Cmax严格下降选择最佳模型，初始/最佳/末模型都保存。

实际完成三种子共2520回合，258项回归测试通过，4965份训练/验证/评价记录独立复核通过。新测试正式选优均值：初始114.58、仅上层103.08、仅下层115.42、交替104.92；瓶颈与均匀下层采样对照为104.92/104.33。未获得稳定的额外交替收益，建议保留冻结下层的H2反馈框架，停止继续增加交替机制。完整证据及负向结果见[最终验收报告](reports/P4_C03_H3_RP1/H3_RP1_验收与算法定型报告.md)。

原始事件及完整排程采用gzip JSONL保存（`gzip.open(path,'rt')`逐行读取），报告和`per_instance_comparison.json`提供快速索引。`factory_executions`统计协调器调用，`event_envs`和`event_steps`统计真实事件环境工作量；阶段与评价时间单独记录。旧H3结果仅历史参考，不能跨不同测试集宣称优越。单独推断入口：`python -m evaluation.h3_rp1_evaluate --upper <upper.json> --lower <lower.json> --split test --output <new.jsonl.gz>`。

## H3：受控交替优化

```powershell
python -m evaluation.h3 --diagnose
python -m evaluation.h3 --seed 20261411 --episodes 24
python -m evaluation.h3 --seed 20261412 --episodes 24
python -m evaluation.h3 --seed 20261413 --episodes 24
python -m evaluation.h3_report
python -m pytest -q
```

H3沿用H2冻结实例划分，单轮依次执行A（冻结下层更新上层）、B（冻结A最佳上层更新下层）、C（冻结B最佳下层更新上层）。另有从初始上层独立生成分配的下层更新对照。各阶段24回合，每12回合以真实全局验证Cmax选择检查点，保留初始模型和最早同分；所有测试均在训练阶段结束后执行，测试不参与选择。各阶段使用新Adam、加载已有网络参数；继续调用既有PPO.update/QualityMAPPO/EventEnv。`reports/P4_C03_H3/`保存原始回合、实例投影、全局评估、冻结SHA和参数变化，报告同时披露最佳/末模型、退化和回退。H2及更早模型接口保持兼容。

## H2：多实例与真实部分排程反馈

`upper/h2.py` 保留原逐工厂Actor、MLPCritic、掩码采样及PPO更新路径，新增版本化观测和仅对实际工厂进行mean/max池化的Critic适配。每次分配后，冻结下层MAPPO在仅含已分配订单的子实例中完成真实EventEnv排程，回传每厂Cmax、资源时间占用及变化量；这是离线前缀重排，不对部分排程时间作不可撤销承诺。

```powershell
python -m evaluation.h2_train --freeze
python -m evaluation.h2_train --seed 20261311 --episodes 120
python -m evaluation.h2_train --seed 20261312 --episodes 120
python -m evaluation.h2_train --seed 20261313 --episodes 120
python -m evaluation.h2_report
python -m pytest -q
```

固定3训练/2验证/2测试实例，2—3厂、4—8订单、多种DAG；每种子统一上层权重在下层51/52上轮换训练，验证集51/52选择最佳检查点，测试实例和下层53只用于最终评估。旧检查点加载接口保留，新H2权重使用`h2-real-partial-feedback-v1`并核对特征、池化语义和网络结构。结果、失败条目和真实反馈敏感性诊断见`reports/P4_C03_H2/`。运行目录必须是新目录，拒绝向已有训练JSONL追加。

## P4-C03-H1：上层PPO基于冻结下层MAPPO真实反馈的协同优化

H1 从 RP1 提交 `54a3c83e3ad0963753be6d56fb2008a9ba91c246` 建立，分别冻结三个 RP1 质量模型，用随机上层初始化和 RP1 上层模型微调各训练三个上层种子，每个300回合。训练链路为 `AllocationEnv → FactoryCoordinator → QualityStationEnv/EventEnv → global Cmax → PPO terminal reward`；四种分配的已知结果只用于训练后验收，不进入 reward、动作概率或监督标签。

```powershell
.\.venv-u1\Scripts\python.exe -m evaluation.h1_train --config configs/h1_full.json --output reports/P4_C03_H1/runs
.\.venv-u1\Scripts\python.exe -m evaluation.h1_report
.\.venv-u1\Scripts\python.exe -m pytest -q
```

共完成18个任务、5400个上层回合，所有任务真实完成且下层 checkpoint 前后 SHA256 一致；新增H1测试后全量测试为239 passed。seed51和seed52的三个上层种子均达到对应下层的最佳分配；seed53为3/6个任务达到目标50，另有1个微调任务和2个随机初始化任务末模型仍为60，均没有隐藏。完整采样频次、O3/O4末策略概率、首次发现回合、阶段排程和报告位于 `reports/P4_C03_H1/`。

## L2-RP1：下层 MAPPO 调度质量诊断与改进（当前）

本轮从 L2 提交 `732300e138508909db38ba5f893554570e06fd5f` 建立独立实验分支，保留原 FJSP-GNN-DRL MLPActor、集中 Critic、PPO clipped 更新、动作掩码和 C 阶段 EventEnv。`lower/quality.py` 增加候选相对工时、后继负担、资源竞争度和忙碌度特征；`lower/quality_train.py` 在 3 个固定种子上各训练 300 回合，使用 2 个未参与选择的测试实例；`evaluation/quality_diagnosis.py` 对原 U1 F2 退化进行候选/排序交叉重放；`evaluation/quality_hierarchical.py` 重新执行四种工厂分配并保存真实事件、阶段记录和资源占用。

```powershell
.\.venv-u1\Scripts\python.exe -m lower.quality_train --config configs/l2_rp1_quality.json --output reports/P4_C03_L2_RP1/quality
.\.venv-u1\Scripts\python.exe -m evaluation.quality_diagnosis --root reports/P4_C03_L2/hierarchical/assignments --instance reports/P4_C03_U1/train/fixed_instance.json
.\.venv-u1\Scripts\python.exe -m evaluation.quality_hierarchical --instance reports/P4_C03_U1/train/fixed_instance.json --assignments reports/P4_C03_L2/hierarchical/assignments --checkpoints reports/P4_C03_L2_RP1/quality/seed_20261251/final_policy.json reports/P4_C03_L2_RP1/quality/seed_20261252/final_policy.json reports/P4_C03_L2_RP1/quality/seed_20261253/final_policy.json --output reports/P4_C03_L2_RP1/four_allocations
.\.venv-u1\Scripts\python.exe -m pytest -q
```

原退化案例的 F2 Cmax=48→88 被交叉重放定位为候选组合选择（O3 候选工时和 32→66）而非排序因素。RP1 三种子训练共 900 回合，237 项测试全部通过（原 227 项回归 + 10 项新增质量测试）。四种分配冻结下层实际 Cmax、训练曲线和限制见 [RP1报告](reports/P4_C03_L2_RP1/L2_RP1_调度质量诊断与改进报告.md)。该轮不进行上层联合训练、GA 或 CP-SAT，不宣称全局最优或泛化收敛。

## RP1：上层PPO学习能力修正实验（最新）

分支`feature/p4-c03-u1-rp1-learning`从U1提交`735d3d69039a010b337a81b02115f62a68a172bd`建立，独立PR以U1分支为base，依赖PR #3；未合并main。固定实例、原23维状态、FJSP Actor/Critic、协调器及厂内策略均保留。RP1增加原PPO的可选冻结优势模式，不另写PPO或调度内核。

```powershell
.\.venv-u1\Scripts\python.exe -m upper.rp1 --config configs/rp1_baseline.json --output reports/P4_C03_U1_RP1/baseline
.\.venv-u1\Scripts\python.exe -m upper.rp1 --config configs/rp1_advantage.json --output reports/P4_C03_U1_RP1/advantage_only
.\.venv-u1\Scripts\python.exe -m upper.rp1 --config configs/rp1_matched_baseline.json --output reports/P4_C03_U1_RP1/matched_baseline
.\.venv-u1\Scripts\python.exe -m upper.rp1 --config configs/rp1_revised.json --output reports/P4_C03_U1_RP1/revised
.\.venv-u1\Scripts\python.exe -m upper.rp1_report --root reports/P4_C03_U1_RP1
.\.venv-u1\Scripts\python.exe -m pytest tests/test_schema.py tests/test_event_env.py tests/test_upper_ppo.py tests/test_rp1.py -q
```

四组均实际完成3种子实验：原参数300回合、仅优势修正300回合、原参数480回合、优势及参数调整480回合。最终修正组3个末模型贪心Cmax均61；最优分配的随机选择概率由约25%升至88.43%/97.67%/93.75%。相同480回合的原更新对照也有3/3末模型61，故不能把末贪心改善全部归因于修正；修正组的条件动作概率及过程稳定性更强。完整结果、Critic剩余误差和对照限制见[RP1报告](reports/P4_C03_U1_RP1/RP1_学习能力修正报告.md)。

174项测试通过（原163+RP1新增11）。`advantage_mode`默认legacy用于复现旧实验；RP1配置选择`fixed_active_normalized`，在一次rollout内固定old Critic优势，仅对有多于一个合法动作的样本标准化/计算Actor与entropy项，Critic仍拟合全部真实MC回报。奖励仍为实际终局`-global_Cmax/327`，四种完整分配的枚举仅用于诊断，不传入训练器。没有GA、CP或下层MAPPO。

`checkpoints.json`保存每次更新后的实际贪心Cmax、O3/O4条件概率、Critic值及梯度/回报诊断，`episodes.json`保存全部实际训练回合。每个seed保存初始、最佳及末模型；报告脚本会重新加载并实际执行全部最佳/末模型作核验。图表为原始更新序列，不平滑或剔除差结果。

第四章“分布式多阶段人机协作柔性装配调度”的数据、事件执行与上层分配基础。全部资源和冲突组可使用抽象编号。B提供静态模型，C提供单厂事件内核；U1从C提交`550114150d9e94177f5e8ab4f05bf2c1c9dc7ebb`继续，实际移植FJSP-GNN-DRL的MLP Actor/Critic和PPO更新，新增多厂执行反馈及独立最终记录一致性检查。当前没有CP-SAT、GA、下层MAPPO或联合分层训练。

## U1：上层PPO训练与测试

U1分支`feature/p4-c03-u1-upper-ppo`以C分支`feature/p4-c02-c-event-kernel`为PR base，依赖PR #2（及其B依赖#1）；暂不合并。新模块均在已有模型/事件内核之外，原B/C核心文件及134项测试不变。

本机实际执行环境是Python3.12.10、CPU PyTorch2.13.0+cpu、NumPy2.5.1、Matplotlib3.11.1、pytest8.4.2；使用带`--system-site-packages`的新venv复用已安装的CPU PyTorch，测试依赖装入venv，没有改动参考项目环境。

```powershell
python -m venv --system-site-packages .venv-u1
.\.venv-u1\Scripts\python.exe -m pip install "pytest==8.4.2"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.\.venv-u1\Scripts\python.exe -m pytest tests/test_schema.py tests/test_event_env.py tests/test_upper_ppo.py -q
.\.venv-u1\Scripts\python.exe -m upper.train --config configs/u1_small.json --output reports/P4_C03_U1/train
.\.venv-u1\Scripts\python.exe -m upper.evaluate --instance reports/P4_C03_U1/train/fixed_instance.json --checkpoint reports/P4_C03_U1/train/policy.json --output reports/P4_C03_U1/evaluation.json --episodes 4 --seed 20261209
```

以上命令实测通过；全新机器可以按pyproject的`upper,test`依赖组准备环境，本轮没有重新验证不含系统包的全量安装。模型checkpoint采用JSON张量列表；测试入口只做推断，不加载优化器或更新模型。

- `allocation/coordinator.py`：按订单整单投影工厂子实例，保留原ID/DAG/候选工时/能力/冲突组，直接运行C的EventEnv。局部选择固定第一合法动作，仅作接口闭环配套，不作为正式规则基线；空厂记idle，不创建非法空实例。
- `upper/env.py`：每步给当前订单选工厂，mask直接来自`feasible_factories_by_order()`；23维/厂特征包含订单需求、候选工时、异构资源/能力/可达性与分配负载代理。中间reward=0，所有订单经事件环境实际完成并检查后，终局reward=`-global_Cmax/Tref`，Tref固定为实例时间上界（本例327）。负载代理只作为状态，绝不代替奖励。
- `third_party/fjsp_gnn_drl/mlp.py`：来自下载源码的实际Actor/Critic，保留原L2D注释。`upper/ppo.py`实际移植PPO update核心；原文、hash、许可证与移植差异均保留，详见[实际复用报告](reports/P4_C03_U1/实现与实际复用.md)。
- `validation/consistency.py`：从原实例及最终记录独立重建订单归属、阶段覆盖、DAG、资格、工时、H/R/K/冲突组互斥，既不调用环境合法动作也不调用日历。每厂及全局结果都检查，失败不能得到reward。尚不是完整运行trace审计或最优性证明。
- 初版协调器要求冲突组属于同一订单；跨订单共享组显式拒绝，防止独立工厂执行遗漏跨厂共享锁。原B数据格式不变，该输入范围限制只属于U1接口。

已实际运行48回合、6次PPO更新、48个优化器步；全量测试163通过（B/C134+U1 29）。训练采样Cmax范围61—86，末模型4次贪心推断均为84；仅确认参数更新、合法分配和真实反馈闭环，**不声称性能提升、收敛或泛化**。完整48回合重复运行的episodes、policy、updates和CSV字节一致。

日志、固定实例、每回合mask/分配/reward/Cmax、模型、CSV/SVG/PNG曲线和测试结果见`reports/P4_C03_U1/`。详细数值及限制见[训练与测试报告](reports/P4_C03_U1/训练与测试结果.md)。以下保留B/C使用说明作为阶段历史。

## C阶段运行与依赖

C分支`feature/p4-c02-c-event-kernel`依赖尚未合并的B阶段PR #1；独立C PR以B分支`feature/p4-c02-b-unified-schema`为base，只审阅C增量。应先审阅/合并B，再根据实际合并方式处理C的base；当前两个PR均不自动合并。

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_schema.py tests/test_event_env.py -q
.\.venv\Scripts\python.exe -m engine.examples
```

第二条命令保存输入实例、逐阶段执行记录、事件trace、H/R/K/冲突组占用区间、Cmax/等待/利用率及冲突拒绝前后快照至`reports/P4_C02_C/trace/`。这些是环境执行与测试证据，**不是独立可行性验证**。B阶段79项测试原文件不变，需继续全部通过。

```python
from model import load_instance
from engine import EventEnv, StartAction, WaitAction

env = EventEnv(load_instance("instances/example_hrc.json"))
actions = env.get_legal_actions()  # includes versioned START and legal WAIT
env.step(next(a for a in actions if isinstance(a, StartAction)))
# Obtain a fresh action list after each successful transition.
env.advance_to_next_event()
print(env.snapshot(), env.get_metrics().to_dict())
```

- 状态为NOT_READY/READY/RUNNING/COMPLETED；READY只指订单已释放且全部前驱实际完成，不保证资源可用。
- START只在now执行，一个(stage,alternative)同时预约H/R/K和阶段所有冲突组，dt=0；HR只生成一条共享起止记录；失败时队列、日历、版本、trace均不变，诊断通过ActionError返回。
- 每次成功状态转换/reset更新state_version，旧动作拒绝；reset会使之前回合的动作也过期。snapshot及记录查询返回不可变记录或副本。
- WAIT严格推进到下一完成/订单释放时刻，整批释放后才生成READY和新动作。存在可执行工作仍允许主动WAIT；无未来事件且可START时报WAIT_INVALID，未完成且无动作/事件才报DEADLOCK。超TUB单独报TIME_BOUND_EXCEEDED，不能伪装成功或截断成可行。
- 最后START不终止，全部阶段实际COMPLETED才终止。未完工指标标PARTIAL，Cmax/W/U为空；已完工从记录统计，M18按实际选HR，M19按全部本厂该类资源×Cmax，资源数为0返回None及原因。
- EventEnv本阶段只接收**恰一个工厂**的B实例。多厂输入显式拒绝，不偷偷只跑部分订单或将局部指标称全局。C没有多智能体/上层策略；固定示例重放不构成研究对比算法。

详见[本阶段实现与验收](reports/P4_C02_C/实现与验收报告.md)。以下保留B阶段数据格式和生成器说明。

## 独立运行

Python 3.10+，核心仅依赖标准库。已在Windows、独立Python 3.12.10 venv、pytest 8.4.2下验证。

在本目录运行（PowerShell）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "pytest==8.4.2"
.\.venv\Scripts\python.exe -m model.examples
.\.venv\Scripts\python.exe -m pytest tests/test_schema.py -q
```

已激活虚拟环境时，测试命令就是 `python -m pytest tests/test_schema.py -q`。无需安装三个参考项目。精确测试依赖见`reports/environment_frozen.txt`；可选安装方式为`pip install -e ".[test]"`，直接从本目录运行不要求安装本包。

## 文件与入口

- `model/resources.py`：Factory/Worker/Robot/Station，不同工厂独立配置资源数量、能力、可达站。
- `model/instance.py`：Order/Task/Stage/Alternative/Instance/FactoryAssignment、JSON、诊断、DAG和实例验证、`generate_instance(config, seed)`。
- `model/alternatives.py`：合法结构枚举、显式候选编译、订单共同工厂交集、唯一分配验证。
- `model/examples.py`：重建三份保存的基础实例；`instances/*.json`是后续算法共同读取的固定输入。
- `tests/test_schema.py`：正例、非法反例及跨进程生成复现。
- `reports/`：模型映射、逐项测试记录、JUnit逐用例结果、环境与文件摘要。

```python
from model import load_instance, compile_alternatives, feasible_factories_by_order
from model import FactoryAssignment, validate_assignment

i = load_instance("instances/example_distributed.json")
compiled = compile_alternatives(i)  # 出错时抛带issues的ValidationError
choices = feasible_factories_by_order(compiled)
assignment = FactoryAssignment(tuple((oid, factories[0]) for oid, factories in choices.items()))
validate_assignment(compiled, assignment).raise_if_invalid()
```

`validate_instance`、`validate_dag`、`validate_assignment`返回`ValidationResult`，含`valid`和可定位`issues`；`.raise_if_invalid()`可转异常。`load_instance`仅解析，不修复非法数据，读取后应显式验证或编译。直接构造的数据记录使用tuple；JSON输入用list，`Instance.from_dict`复制并转换为不可变结构。

H/R输入在`expand_modes`或JSON解析时展开为`('H','R')`；H&R转为`('HR',)`。Alternative仅用H/R/HR三种实际模式，H与R择一，HR明确1H+1R+1K。禁止十进制人机编码。9999/10000在时间域足够时都是合法正工时，不作非法标记。

`Instance.alternatives`存放候选提案及其确定性工时。`eligible_combinations`按能力、可达站、同厂及协作配对枚举结构，生成器为每个结构填入工时。`compile_alternatives`严格核查全部提案并构造Qv；非法提案带错误码拒绝，不静默丢弃/替换，也不编译时抽样补工时。同一阶段同一资源结构只允许一个确定工时。

## 生成参数与规则

```python
from model import generate_instance, save_instance

cfg = {
    "factories": [
        {"workers": 1, "robots": 1, "stations": 1, "duration_multiplier": 1},
        {"workers": 2, "robots": 2, "stations": 2, "duration_multiplier": 3},
    ],
    "orders": 2,
    "stages_per_order": 6,
    "mode_weights": {"H": 1, "R": 1, "H/R": 1, "H&R": 1},
    "topology": "fork_join",
    "edge_probability": 0.2,
    "qualification_probability": 0.7,
    "conflict_probability": 0.3,
    "duration_range": [1, 20],
    "release_time": 0,
    "time_unit": "tick",
}
i = generate_instance(cfg, seed=20261210)
save_instance(i, "instances/custom.json")
```

| 配置 | 语义/默认值 |
|---|---|
| factories | 必填非空列表；各厂workers/robots/stations默认各1，可独立取非负整数；duration_multiplier默认1且为正整数 |
| orders / stages_per_order | 默认2/6，正整数；每订单≥4阶段时分成两个逻辑Task，Task分组不自动引入工艺边 |
| mode_weights | 默认四类各1；非负有限相对权重，按全部阶段的最大余数法定数量后固定seed打乱；小样本比例存在整数舍入 |
| topology | fork_join默认；≥5节点时两根1/2、1分叉到3/4、2/3/4汇合到5，之后链；4节点时1/2汇合到3；<4用前向随机边。另支持chain和random |
| edge_probability | random拓扑（以及fork_join的小节点回退）前向边概率，默认0.2；永不反向采边，不跨订单 |
| qualification_probability | 默认0.7，非首位资源的可达站和非锚定HR配对采样概率；首位H/R可达全部本站且配对可行，保留各厂能力锚点 |
| capability tags | 资源包含assembly；首站及偶数下标H/R再有precision；阶段以固定0.3概率要求precision，否则assembly。规则随生成器版本保存，不涉及工业拟合 |
| duration_range | 默认[1,20]，每候选独立均匀整数采样，再乘所属厂duration_multiplier；允许不同组合不同工时，也允许偶然相同；HR不保证更快 |
| conflict_probability | 每阶段加入本订单抽象G组的概率，默认0.3；显式空组表示无此类互斥，未共享组不自动冲突 |
| release_time / time_unit | 默认0/tick；释放为非负整数；TUB取max释放+各阶段候选最大工时之和 |

能力锚点是生成规则的一部分，不是对非法实例的事后修复。所有阶段都能在某厂执行，不等于整单有共同可行厂；生成完成后仍严格检验交集。若配置本身不能生成共同可行厂（例如只配置无机器人工厂却要求HR），明确抛错，不修改模式比例或偷偷新增资源。负例用`dataclasses.replace`构造并交给相同验证器，失败记录不自动修补。

生成元数据保存完整配置、seed、版本`p4-c02-b-1.0`、MT19937随机算法、模式数量和规则说明。仅用局部`random.Random(seed)`，不污染全局随机状态；顺序和JSON键排序固定。相同配置/seed/版本产生逐字相同JSON及SHA256；固定Python环境依赖亦归档。一次生成后，所有算法读取保存的同一份JSON，不能各自重新抽参数。

## 三个示例

| 文件 | 结构 | 阶段/候选数 |
|---|---|---|
| example_hrc.json | 显式H4→HR3→R5，另一独立Task为H2/R6择一；K1/K2，G_A/G_B独立 | 4 / 5 |
| example_dag.json | 两独立根、分叉、三前驱汇合、后继；不转成线性job链 | 6 / 15 |
| example_distributed.json | F1为1H/1R/1K，F2为2H/2R/2K且工时倍率不同；两个订单均可选两厂 | 12 / 46 |

示例A是固定手工仿真配方，其seed标识配方版本、不参与随机抽样；B/C由生成函数与固定seed产生。示例仅描述需求与合法候选，本阶段没有为它们计算排程或Cmax。

## 验证边界

B阶段支持M01—M07、M14、M15的**静态部分**：唯一归属契约、阶段覆盖及候选资格、工时、DAG、释放/上界域、抽象冲突组引用、同厂资源。B的静态校验不宣称完整排程可行性证明。

C新增M02/M05—M16所需单厂执行机制及M18/M19指标；M17仍是目标定义，本阶段没有优化器。D阶段的独立排程验证、CP等尚未实现。早期[模型映射](reports/P4_C02_B_约束实现映射.md)是B阶段边界归档，C阶段覆盖以新报告为准。
# P4-C03-L1：工作站共享 Actor / 集中 Critic MAPPO

基于RP1提交`81bd84da8573d53a39649b08b5ea512cd4cbdfab`，本轮只训练单工厂、多个工作站智能体。沿用同一个C阶段EventEnv与日历，未训练上层PPO、未开展上下层联合训练，也未开发CP-SAT或GA。

下层Actor实际复用FJSP已移植MLPActor以及U1的掩码/采样方法；Critic实际复用MLPCritic，输入工厂全局状态。MAPPO直接继承U1/RP1的PPO.update及Adam，只有策略类注入和局部/集中观测适配。原上层默认路径不变。

按工作站ID排序逐个采样并即时提交START，每次提交后重新计算共享资源掩码。同一轮中各站一次决策；有START则在原时间继续下一轮，零START整轮才推进真实事件。有未来事件时允许全部PASS；无未来事件时，最后一个仍有合法START的站点屏蔽PASS，采样前公开此掩码，不事后改写动作。该协议含中央资源仲裁，不声称是无通信的同时决策。

```powershell
# 环境包含PyTorch、NumPy、Matplotlib和pytest；当前实际验证使用.venv-u1
python -m pip install -e ".[lower,test]"
python -m pytest tests/test_schema.py tests/test_event_env.py tests/test_upper_ppo.py tests/test_rp1.py tests/test_lower_mappo.py -q
python -m lower.train --config configs/l1_small.json --output reports/P4_C03_L1/train
python -m lower.audit --root reports/P4_C03_L1/train
python -m lower.evaluate --instance reports/P4_C03_L1/train/fixed_instance.json --checkpoint reports/P4_C03_L1/train/seed_20261211/final_policy.json --output reports/P4_C03_L1/inference_seed_20261211.json --seed 20261221 --samples 5
```

本轮实例为`lower/examples.py:training_instance`显式配方（3站、2工人、2机器人、8阶段），不是工业实测数据；生成后的固定JSON由全部种子复用。局部23维候选特征、全局262维状态，候选填充至5项并屏蔽非法位。内存保存完整观测/动作轨迹；磁盘保存每回合完整排程、事件、资源占用和决策，各次更新保存工作站ID、实际时间、掩码、旧log-prob、回报/优势及参数变化。模型JSON绑定实例摘要、候选顺序和协议；不同规模实例应重新构建并训练，本轮不宣称跨规模泛化。检查点是推断权重，不含优化器恢复状态。

奖励仅在所有阶段真实完成、独立最终记录检查通过后产生一次`-Cmax/Tref`，gamma=1，不按工作站重复发终局奖励，也不按零时长START折扣。每次更新后重新执行贪心排程。完整结果与边界见`reports/P4_C03_L1/`。

# P4-C03-L2：变规模MAPPO与冻结下层的上下层反馈

基于L1提交`1f1d5680667eaf6d9e2305264f0a277a2816318d`。保留L1固定尺寸接口兼容，新入口支持同一权重在不同阶段/人机/站点/候选数量的单厂实例推断。Critic对30维实体特征共享MLP编码，再按实体有效位做mean/max池化，加8维上下文；网络维度固定。局部Actor仍为23维候选MLP，非法填充动作始终屏蔽。混合尺寸缓存通过`VariableMemory.padded()`生成新补齐视图，复用原PPO.update和Adam，无另一套更新算法。

检查点按结构、特征版本、动作语义和协议检查；加载时为当前实例重建并核对候选顺序，不用训练实例digest拒绝合法跨规模推断。L1旧检查点仍走L1入口，新旧结构不混用。

```powershell
python -m pytest tests/test_schema.py tests/test_event_env.py tests/test_upper_ppo.py tests/test_rp1.py tests/test_lower_mappo.py tests/test_variable_mappo.py -q
python -m lower.variable_train --config configs/l2_small.json --output reports/P4_C03_L2/lower
python -m evaluation.hierarchical --config configs/l2_hierarchical.json --output reports/P4_C03_L2/hierarchical
python -m lower.variable_audit --root reports/P4_C03_L2
python -m evaluation.l2_summary --root reports/P4_C03_L2
```

训练输出目录必须是新的，防止JSONL意外追加到旧实验。三种子混合训练1/2/3站，保存540回合完整记录、初始/末/最佳模型与跨六实例推断。最佳检查点仅按三个训练实例平均归一化Cmax选择，未使用测试实例。独立加载推断可调用`lower.variable_train.evaluate_checkpoint(checkpoint, suite, output, seed, samples)`，检查点不含优化器续训状态。

```python
from allocation.coordinator import FactoryCoordinator
from upper.env import AllocationEnv
coordinator = FactoryCoordinator(instance, lower_policy="mappo", lower_checkpoint="path/to/final_policy.json")
feedback = coordinator.execute(assignment)  # 实际各厂排程、全局Cmax、事件/占用/决策
upper_env = AllocationEnv(instance, lower_policy="mappo", lower_checkpoint="path/to/final_policy.json")
```

默认`lower_policy="fixed"`行为兼容；下层权重加载不消耗上层采样随机数。mappo各厂从绝对0开始独立实际执行，空厂记idle；全局Cmax重算最大真实end。继续拒绝跨订单共享组等当前协调范围外输入，不做跨厂共享锁的隐式简化。

本轮已完成540回合下层混合训练、跨规模合法推断及64回合冻结下层的上层微调；没有同时更新上下层。训练可行性100%不等于性能普遍改善：单站较短候选偏好有改善，多站/未见实例有退化，双厂四分配中MAPPO结果为84/92/88/116，固定策略为84/74/61/86。上层微调贪心88未改善，不能宣称找到新反馈下较好分配；主动WAIT固定前缀的末模型贪心均16，尚未稳定学会14。完整报告和全部较差结果位于`reports/P4_C03_L2/`。

