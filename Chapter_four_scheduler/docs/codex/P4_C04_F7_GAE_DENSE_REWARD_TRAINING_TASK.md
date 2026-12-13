# P4-C04-F7：扩充训练数据与GAE增强的双层强化学习调度算法

## 0. 任务边界与基线

以 PR #28 的 F6 commit 3c545117409c4b7a4efade78ea2e858c4885e272 为基线，优先使用本地完整 Chapter_four_scheduler 工程。F6 的 306 条合法排程、九种对比算法及 F4 PPO-MAPPO 结果必须保持原样。本轮同时完成本文算法的代码开发、数据扩充、专项测试、真实训练、模型选优及五算法阶段性对比报告。仅比较 GA、DE、CDR3、改进前 F4 PPO-MAPPO 和改进后 F7 PPO-MAPPO；不做 B/C 交叉诊断或消融，不重新训练或运行任何既有对比算法，不生成十算法对比表，不根据已查看测试集调整方法。

F6 选定参考平均 Cmax：GA 80.555556，CDR3 81.111111，DE 84.027778，改进前 F4 PPO-MAPPO 86.027778。目标是改善 Cmax，不保证超越任何基线，不筛掉退化实例。

先检查仓库根目录和 Chapter_four_scheduler/ 下曾出现的重复源码与报告。确定实际 Python import 路径、实际本地完整依赖、权重 SHA256 和 F6 源码白名单。不可从旧版 root 文件误导入 v1 特征。若本地不是 Git checkout，先备份完整代码与历史结果；不要覆盖旧报告、修改旧协议或静默补造数据。新实现放入实际工程目录，以独立 F7 模式/模块兼容历史代码。历史实验完整性检查若依赖目录枚举，在旧源码快照独立回归，不改历史冻结清单绕过校验。

## 1. 冻结实验协议

- 随机种子：20268411、20268413。
- 多工厂训练实例：60（原12 + 新48）；验证：12（原6 + 新6）。
- 单工厂训练实例：180 个不同内容的合法投影；验证使用12个验证多工厂实例的固定合法分厂投影，不得进入训练。
- 下层：对应 RP4 best Actor 初始化后每个种子新执行至少18000个真实物理操作步，历史步数不计入。不是18000回合，也不宣称严格接续 RP4 优化器。
- 下层每约200真实物理步在完整回合边界更新一次；每1500步验证，0步和最终检查点必须验证；预计约90批次，实际计数为准。
- 上层：冻结本轮验证最优下层后，先进行10轮 ECF 模仿预训练，再执行600完整订单分配回合/种子，每12回合 PPO 更新，每60回合验证，包含0和最终；预计50批次。
- gamma=1，GAE lambda=0.95；其余 PPO 学习率、裁剪、熵系数、K_epochs、minibatch、Adam betas、梯度裁剪等沿用 F2/RP4/F4 实际配置，记录解析后的参数，不猜测默认值。
- 保留原 M01–M17 数学约束、工艺 DAG、H/R/HR 组合、EventEnv、固定工作站序贯微决策、合法掩码、主动等待、36维下层 v2 特征和35维上层真实试排特征、Actor/Critic 主体结构。
- 训练目标保持每实例原归一化终局 Cmax。新增奖励不得添加 HR 等待惩罚、资源利用率奖励、PASS 惩罚或其他额外目标。

## 2. 数据扩充与冻结（新增 formal_benchmark/f7_data.py）

读取 formal_benchmark/f2_data.py 的 bank、原实例生成器、配置 recipe、content_digest、project_factory 和合法分厂检查。复用原12/6训练验证实例，生成48/6新实例，优先使用新的生成种子区间（例如20268700起，遇历史内容冲突顺延并记录）。覆盖4–5、6、7–8订单；60训练每规模20个、12验证每规模4个，若原分布不允许直接补齐则保持原实例并记录实际平衡。覆盖2/3工厂、不同资源能力和数量、工艺DAG依赖、HR比例/竞争强度、加工时间差异、释放时刻；不改变研究问题定义或通过生成器故意偏向某种方法。

使用语义内容摘要（排除纯ID/路径差异）去重，检查所有历史训练、验证、测试/开发集（F2、RP2、RP3、RP4、F4–F6等）及其投影，特别防止任何已查看测试实例或其派生投影进入训练/验证。原训练/验证只允许各自原分区内复用。以多工厂父实例分组隔离，不能将同一父实例的不同厂内投影分到不同集合。新增数据和历史训练数据均检查可行工厂、合法组合、DAG、释放时间和真实可行排程；不满足生成约束则记录并重新生成，不能按模型胜负筛样本。

从60个训练父实例通过若干事先规定的合法分厂方式（round_robin、MLF及固定种子合法随机分厂）生成非空单厂投影，必要时补充不同合法订单子集，挑选180个内容互异的投影并覆盖全部父实例；保持资源配置、工艺、释放等投影语义，保存父ID、分配、投影摘要、规模、资源及模式分布。验证集固定合法 round_robin（若受工厂资格约束则确定性跳过非法工厂），记录分配和投影，按12个父实例合并各厂最大完工时间进行下层选优。冻结所有输入、生成种子、哈希、分区、分布及配置后才开始训练。

训练按固定种子的随机排列完整遍历再重排，记录覆盖和重复次数。上层每600回合应覆盖全部60训练实例（10轮遍历）；下层18000步须覆盖180单厂实例，否则报告并完成未覆盖实例的完整回合，不能删数据。测试数据只在模型全部冻结后用于阶段性对比。数据准备不使用 GA/DE 搜索作为教师。

## 3. 目标一致增量奖励：代码级实现

### 3.1 下层

实际源码 lower/env.py 的 StationEnv.step() 现为 reward=-checked.Cmax/self.reward_scale if done else 0.0，info 已含 time、next_time、dt、action_kind、global_advance。保持原环境逻辑不变，新增 F7ReleaseStationEnv（继承现有 ReleaseStationEnv）或明确的 opt-in reward_mode；建议独立 lower/f7_release_env.py。调用原 step 完成真实物理状态变化，再仅替换 F7 返回的 reward 及 info['reward']：

    dt = info['next_time'] - info['time']
    assert dt >= 0
    reward_f7 = -dt / self.reward_scale
    info['reward'] = reward_f7

不要再叠加原终局奖励；终止时仍执行原 check_schedule 并核验 Cmax。START 常为零时间，返回0；PASS若仅切换工位返回0；若整个无START轮次触发真实时间推进，该最后微决策承担该段时间奖励，不把每个PASS都当WAIT。记录 reward_original、reward_f7、dt、physical_step（成功START或真实推进；物理预算为START次数+真实推进次数）、terminal、episode_id 和 agent_id。原 decisions 中的奖励也应与 F7 一致（避免修改副本后日志仍是旧奖励）。不改变原事件、合法掩码和资源释放。

EventEnv.reset 从 now=0 开始。对于每个完整回合，固定同一 reward_scale，断言 abs(sum(rewards)+actual_Cmax/reward_scale) <= 1e-6（float64累计或数值容差）；包含初始订单释放等待与最后工序完成。物理推进次数按实际 next_time>time 或经过核实的 global_advance 计算，不能按 PASS 次数或微步数。禁止使用预计工时、HR延迟等替代实际时间。

### 3.2 上层

实际源码 upper/f3_trial_env.py 的 F3TrialEnv.step() 已执行候选前缀真实试排、更新 self.partial/assignments、终局校验，现 reward=-feedback.Cmax/self.reward_scale if terminated else 0.0。新增 upper/f7_trial_env.py 的 F7TrialEnv（或 opt-in），在原 step 前保存：

    old_C = max((v['Cmax'] for v in self.partial.values()), default=0)

原 step 后：

    new_C = max((v['Cmax'] for v in self.partial.values()), default=0)
    reward_f7 = -(new_C - old_C) / self.reward_scale

用实际选中候选前缀排程的全系统 Cmax，不使用 Actor 概率、工厂局部 Cmax、估计负载或未选择候选的最小值。前缀重新调度可能令 new_C<old_C，必须保留正奖励，不取绝对值、不截断。终局 new_C 与独立完整 check_schedule 的 Cmax 一致；不叠加原终局奖励。reset 时 prefix_C=0，回合 scale 固定为原上层 reward_scale（instance.time_upper_bound）。记录 old_C、new_C、delta_C、reward、episode_id、terminal。断言每回合奖励和等于 -Cmax/scale（容差1e-6）。

保留35维特征和真实前缀试排。现有 _trial_feedback 的缓存键含完整前缀，可能重复排其他工厂；本轮可在不改变语义的情况下按实例+单工厂+已分配订单集合+冻结下层SHA缓存单厂真实结果。仅当逐候选特征、选择、最终排程和Cmax与原无缓存执行一致时启用优化；不为加速改为代理目标，不让未来未分配订单进入子实例。缓存包含特征版本/规则版本；下层模型改变必须清空。不得把 ECF 的规则下层结果当作 MAPPO 试排结果。

## 4. GAE：代码级实现与多智能体微决策语义

实际源码 upper/ppo.py 第63–143行：当前 update 先计算蒙特卡洛累计回报，再用 policy_old.evaluate 的 rollout_values 计算 fixed_active_normalized 优势；Critic MSE 拟合蒙特卡洛回报。lower/f3_release_policy.py 的 ReleaseMAPPO 构造函数当前只允许 fixed_active_normalized；ReleaseMemory 继承 VariableMemory，其 padding 可能丢失时间、agent_id、episode_id 等元数据。upper/f3_trial_policy.py 的 F3UpperMemory.padded 当前只转存旧 Memory 六类字段。

新增 upper/f7_gae.py（纯函数和 F7 rollout buffer），以及独立 F7PPO/F7ReleaseMAPPO/F7UpperPPO（可继承 PPO，但不能修改旧模式默认行为）；显式 advantage_mode='gae_fixed_active_normalized_v1'，gamma=1，lambda=.95。F7 新类复用原 ReleasePolicy/F3UpperPolicy，不能绕过特征版本检查。若共用 PPO.update 必须 opt-in 分支并保持旧路径完全一致。

### 4.1 Rollout buffer

每个转移保存 obs、legal_mask、action_index、old_logprob、reward、done、episode_id、agent_id（下层）、time/next_time/dt、physical_step、rollout顺序。old value 可在采样时保存，或在更新前一次性通过 policy_old.evaluate(obs,mask,action) 取得。只在完整回合边界更新，保证所有轨迹同一旧策略生成。按原行顺序 padding 变长候选及集中式实体 token，元数据逐项保持对齐；不能丢失强制单动作转移或重排回合。使用独立终止边界，不跨回合 bootstrap；terminal 下一值为0，不在全False终止掩码上调用分布。不得把旧历史数据当作 on-policy 样本。

### 4.2 GAE计算

对同一真实完整轨迹（下层为一个共享工厂的工作站序贯决策序列，上层为一个多厂订单分配序列）计算：

    V_old[t] = frozen critic(s_t)
    m_t = 0 if done_t else 1
    delta_t = reward_t + gamma * m_t * V_old[t+1] - V_old[t]
    A_raw[t] = delta_t + gamma * lambda_t * m_t * A_raw[t+1]
    value_target[t] = A_raw[t] + V_old[t]

终止转移使用 V_old[t+1]=0；逆序循环按 episode_id/done 重置。下层不能将不同工位的观测拼成各自独立的物理回合：Critic 是集中式共享价值，下一观测是实际下一微决策的集中式状态。lambda_t 按真实操作步计：成功 START 或真实时间推进时为0.95；仅切换工作站且无时间推进的 PASS 为1.0（不因人为引入零时间微决策而额外衰减 trace）。上层每个订单分配步 lambda_t=0.95。此处不是按秒指数折扣；gamma始终1，保留原 Cmax 目标。将该明确设计写入 protocol，不能静默使用所有微步固定lambda。

先在更新前用冻结旧 Critic 算出所有 raw advantages 与 value targets；全部 detach，整个 K_epochs 固定。Critic 拟合未标准化 value_target，不是归一化优势或 A_norm+V。Actor 仅对合法动作数>1的有效选择做标准化；单合法动作在 Actor loss/entropy 中屏蔽，但仍参与 GAE 传播与 Critic 学习。有效样本为0时 Actor loss 为可反传的零；singleton/零方差保留原优势。使用 unbiased=False 及原 eps。保留旧 logprob、新 logprob ratio、clip、entropy、Adam、梯度裁剪及 policy_old 同步。保存 raw/normalized advantage、value_target、value_old、delta、effective_lambda 的摘要和抽样审计；记录 Actor/Critic loss、KL（估计）、clip fraction、entropy、grad_norm、实际更新次数及权重变化。

### 4.3 专项测试（必须在训练前通过）

新增 tests/test_f7_gae.py、tests/test_f7_rewards.py、tests/test_f7_training_smoke.py，至少覆盖：
1. 人工手算多步轨迹（非零旧价值、终止奖励），GAE 与数值期望一致。
2. 两回合拼接及不同长度 padding，GAE 不跨界；末步 bootstrap 为0。
3. lambda=1 的 A_raw+V_old 与实际蒙特卡洛 return-to-go 相等（gamma=1）；lambda=0 等于一步 TD target。
4. 零时间PASS有效lambda=1，START/WAIT lambda=.95；多工作站交替、强制动作仍参与传播但 Actor 梯度屏蔽；额外插入价值一致的无物理进展转移不额外衰减物理 trace。
5. value_target 与 A_raw+V_old 一致，所有 epoch 固定，无归一化污染；mask 与 padded 行对齐，终止全False不进入 policy.evaluate。
6. 下层含订单释放、并行START、必要/主动等待、HR同步资源、最后事件的真实回合，reward和=Cmax负值/scale；无双重终奖。
7. 上层前缀 Cmax 序列（含下降和持平）严格望远镜求和；真实异构多工厂实例、候选工厂合法性、prefix不泄露未来订单、最终Cmax重算。
8. 两层各完成一个真实采样+更新，有限梯度，Actor/Critic实际权重变化，policy_old同步，旧模式回归结果不变。
9. 以小型实例测试完整F7流程、数据分区、断点恢复和历史结果哈希；任何失败先修复再开始正式训练。

## 5. 下层MAPPO正式训练

读取 reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training/{seed}/best.pt，实际下层特征为 f3-dag-descendant-release-lookahead-v2。核对 F4 已记录 SHA256：411 cd613788b159a8d88db1bcf32680451f00e6b8270d7629b98147c71b17f517de；413 0948e33b59a60219bc3e723eb08b9a0484e5b622ce8f95d77e482d426cdf3f38。若本地与这些摘要不一致，先解释并核对实际权重与历史选优记录，不静默替换。

奖励从终局变为增量后，Critic 价值含义由 -Cmax/scale 改为 -(Cmax-now)/scale，不应直接将旧 Critic 视作已校准。复用对应 RP4 Actor 全部兼容权重，Critic 按原结构重新初始化，重建 Adam，policy/policy_old 同步；记录初始化方法和哈希。0步确定性 Actor 应与 RP4 原模型排程一致（同实例同掩码）。不重新进行下层BC、不改变前瞻与工作站顺序。

使用180个冻结单厂投影，每种子至少18000新物理步，完整回合结束停止，不能用微步凑数或缩减预算。累计约200物理步在回合边界更新；超阈值记真实点数，最后剩余完整经验必须更新，最终验证应在最后一次更新之后。每1500步在12个固定验证父实例上执行真实厂内排程并合并系统Cmax，按平均原始Cmax选best，初始模型参与，同分最早；若无改善保留初始 Actor 及对应状态，明确报告。验证不更新参数或RNG训练轨迹。保存 initial/best/final 和周期检查点，记录覆盖、回合、物理步、微步、START/WAIT/PASS、回报一致性、验证、实际耗时及完整恢复状态（优化器、RNG、实例排列/游标、累计计数、版本与数据哈希；只在空buffer的更新边界安全续跑）。完成后冻结每个种子最佳下层，前后 SHA256 与 tensor 摘要一致。

## 6. 上层模仿预训练与600回合PPO

采用 F4 同种子最佳上层 Actor 初始化（35维 f4-real-trial-feedback-v2，权重及特征语义核验）。由于下层已改变且增量奖励的价值含义是剩余 prefix Cmax 增量，Critic 重新初始化，policy_old同步、优化器重建；记录下层SHA。若结构/语义不兼容，不静默加载，明确失败或采用有记录的新初始化。不要训练或改变冻结下层。

### 6.1 ECF专家生成与BC
仅在60个训练父实例上，用本轮对应种子冻结MAPPO做真实合法候选前缀试排，选 ECF 专家动作（最小系统Cmax；同分最小候选厂Cmax；再工厂ID）。这是 ECF+本轮MAPPO，不是直接复制CDR3的MWKR+ECT下层轨迹。禁止使用测试集、GA专家或未来订单。保存完整真实 ECF 轨迹、候选分数、合法mask、35维特征、实际末解、增量奖励、每步真实 return-to-go = -(C_final-C_prefix_before)/scale、下层SHA。所有排程独立检查；无有效选择的强制动作不计 Actor BC。用确定性专家索引做 masked NLL，Critic MSE 拟合实际 return-to-go。10完整epoch、Adam lr3e-4、batch64、梯度裁剪0.5、Critic系数0.5（仅BC阶段）。保存损失、准确率、有效样本数、覆盖和模型哈希；验证0/5/10轮，用12个验证实例真实Cmax选优，初始 F4 Actor 参与；无改善保留初始。仅用训练数据学习，不用验证动作训练。不能将BC数据加入后续on-policy rollout。

### 6.2 上层强化学习
从BC验证最佳检查点启动，重新初始化PPO Adam、同步policy_old，采用F7增量奖励与GAE。600回合/种子，每12完整回合更新一次，每60回合验证，0步和最终均参与选优。按60实例逐轮确定性打乱，保持每个实例订单原顺序，不改变动作空间。冻结下层权重、无下层优化器更新。全部验证基于12实例平均原始系统Cmax，严格改善才替换best；若强化学习无改善保留0步。记录上下层实际模型哈希、有效样本、全量reward一致性、GAE统计、训练耗时、试排次数和缓存命中率。不得再次缩减预算。保存上层 initial/pretrain_best/rl_best/final、验证曲线、训练日志和恢复状态。

## 7. 完整双层性能验证（仅五算法对比，不重新运行历史方法）

仅在两种子上下层最佳模型均冻结后，使用 F6 原18个 f2_holdout 实例、20268411和20268413，真实执行完整F7上层PPO+下层MAPPO，共36条新排程，独立 check_schedule，禁止固定round_robin分厂作为完整算法。保留逐实例、逐种子、全部订单分配、资源组合、事件、Cmax、HR等待、利用率、在线时间、模型摘要。不得按实例在F4与F7之间挑最优冒充F7。

最终仅纳入以下五种方法：
- GA：复用 F6 已核验的36条历史排程。
- DE：复用 F6 已核验的36条历史排程。
- CDR3：复用 F6 已核验的18条确定性历史排程。
- 改进前 F4 PPO-MAPPO：复用36条历史排程，均值86.027778。
- 改进后 F7 PPO-MAPPO：本轮新增36条真实完整排程。

合计126条选定历史记录+36条新增记录=162条独立运行记录。不重复运行历史方法，不开展CDR1、CDR2、DQN、D3QN、PPO-IPPO、Discrete SAC评测，也不生成这些方法的比较结果。原F6归档全部保持不变。

核验所选126条历史记录的原始排程、实例SHA、协议、Cmax重算和合法性；缺失记录明确阻塞，不伪造或静默改变基线。GA、DE、F4、F7先按两个种子计算逐实例均值；CDR3每实例一次，不复制为两次独立运行。统计18实例均值、同口径标准差、不同规模、胜平负、各随机种子成绩、F7相对F4改善率及与GA、DE、CDR3的差距。主表和图仅呈现这五种方法。历史计时来源与F7计时分开，不能宣称精确加速比。F6测试集已查看，属于阶段性对比，不是新独立泛化验证；不据测试结果调参。若后续正式论文需要独立泛化，另行冻结新测试集，不在本轮扩大任务或重跑基线。

## 8. 入口、归档、验收

新增 formal_benchmark/run_f7_gae_training.py，支持 --prepare、--test-mechanism、--train-lower、--pretrain-upper、--train-upper、--evaluate、--report、--all；阶段依赖明确，断点续跑校验配置、输入、权重和源码摘要。建议实际执行：
    python -m formal_benchmark.run_f7_gae_training --all
    python -m pytest -q

输出 reports/P4_C04_F7_GAE_DENSE_REWARD/：
- protocol.json、data_manifest.json、data_statistics.json、split_audit.json
- mechanism_tests.json、reward_telescoping_audit.json、gae_audit.json
- lower/{seed}/ 下 initial/best/final、周期模型、恢复状态、training_history、validation
- upper/{seed}/ 下 expert_manifest、BC训练日志、initial/pretrain_best/rl_best/final、周期模型、恢复状态、validation
- per_instance_seed_results.csv、per_instance_mean.csv、main_five_comparison.csv、by_size.csv、pairwise_comparison.csv、timing.csv、F4_vs_F7.csv
- test/cases/、figures/（上下层收敛图、五算法/逐实例/规模对比 SVG+PNG）、pytest.txt、F7_扩充训练数据与GAE增强双层算法完整报告.md

真实完成每种子18000新下层物理步、10轮上层BC、600上层回合、36条新完整系统排程，报告两层训练实际参数与预算、初始/最佳/最终验证成绩、源代码路径、奖励望远镜检查、GAE专项测试、Cmax对比、合法率、训练/在线时间、复现命令。全量历史回归和新增测试如需分快照执行，分别记录，不能合并称同一代码环境全通过。若遇真实阻塞/失败保留日志并说明，不能以smoke、部分预算或复制旧数据冒充正式完成。不要因结果不理想自行追加轮次、改奖励或新算法。

从本文档 commit 创建独立实验分支 experiment/p4-c04-f7-gae-dense-reward-training，保留F6历史。完成后提交完整新增源码、可复现依赖、权重、协议、报告及实验数据并创建独立PR，不合并main。先核对敏感路径/密钥，避免上传虚拟环境、无关缓存或秘密。最终返回 commit、PR、报告、全部实验数据与核心结果。
