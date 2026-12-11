# P4-C04-F0-RP5：跨工作站MAPPO特征修正、原模型权重继承与受控继续训练（Codex执行任务）

> 文档性质：**可直接执行的工程任务书**，不是已完成实验报告。务必真正修改、训练、运行、验证、归档并提交独立PR。
>
> 仓库：zzhzzq924-lang/Chapter_four
>
> **代码基线：** PR #15，分支 experiment/p4-c04-f0-rp4-cross-station-mappo，commit 66fe2765503ade093ee1f90e2088a3898c1b181a。
>
> **任务书所在分支：** docs/p4-c04-f0-rp5-codex-task（由上述PR #15提交创建）。
>
> **建议RP5开发分支：** experiment/p4-c04-f0-rp5-controlled-warmstart；从任务书分支创建，最终PR的base设为 experiment/p4-c04-f0-rp4-cross-station-mappo，不合并main。
>
> 新报告：Chapter_four_scheduler/reports/P4_C04_F0_RP5/。

## 0. 本轮目的与必须坚持的边界

**首要问题不是让新模型在测试集上“必须超过”旧MAPPO，而是确认RP4为什么退化，并用一个变量受控的实验验证跨站信息是否真的带来收益。**

本轮只修下层。上层H2反馈PPO、D3QN、DE、原L2-RP1 QualityMAPPO、原RP4 CrossStation版本、EventEnv、模型约束和旧报告必须保持可复现；不改奖励、PPO优化核心、固定站序、工作站数量、合法掩码、START/PASS/WAIT协议，不加GNN、Transformer或额外隐藏调度器，不开展新的上层训练。不得以改动D3QN或削弱对照算法来追求排名。

注意：RP4既已查看9组测试成绩，这9组**只能用于回归诊断**，不能再次当作RP5的全新盲测。所有新模型参数、训练预算、验证选择标准应在新的独立测试执行前冻结。

### 已确认的RP4事实（请首先从原始文件重新复核）

- 9实例 × 3固定分配 × 3种子、81组配对：旧QualityMAPPO平均Cmax约102.10，RP4跨站MAPPO约107.63，D3QN约95.40。
- RP4跨站三个种子：20262111选中5009物理步的模型；20262112与20262113的验证最佳均为第0步的随机初始化模型。不能将后两者的测试成绩解释为“训练学会协同”。
- 595次置零新增输入后的argmax变化中，578次来自“最佳仍为初始”的两个种子；这个探针只证明输入影响输出，不证明调度改善。
- 退化配对中所选工时增加、主动WAIT增加的现象明显；这是**相关证据**，不是已证明的单一因果原因。
- 主要设计问题：lower/cross_station.py::coordination()按其他工作站的**替代候选组合数量**计算冲突率，并重复累加同一阶段的后续路径负载；但多个组合可能只是同一阶段的替代方式，且被阻塞一个组合并不代表该阶段完全无法执行。
- RP4还同时改了输入和Actor架构，全部新随机初始化；因此无法把退化唯一归因于新增9维信息。
- 原代码动作合法性和checkpoint装载、PPO old log-prob重算已通过既有测试；先不要假定资源调度内核有Bug。

原始证据位置：
- lower/cross_station.py: coordination()/FusionActor
- lower/quality.py: QualityPolicy/QualityStationEnv
- lower/quality_io.py: L2-RP1旧checkpoint格式
- lower/variable.py: VariableMemory、MaskedEntityCritic及packed中央实体表示
- lower/env.py: StationEnv.step()/action_mask()、PASS/WAIT和固定站序
- lower/train.py: run_episode()
- upper/policy.py: AllocationPolicy.distribution()/act()
- upper/ppo.py: PPO.update()
- formal_benchmark/run_cross_station.py、cross_evaluate.py、cross_report.py
- reports/P4_C04_F0_RP4/跨工作站MAPPO对照实验报告.md、paired_stage_changes.json、feature_use.json、budget.json、validation_curves.json
- reports/P4_C04_F0_RP3/proposed_seed_20262111、20262112、20262113/lower/best.json

**重要：**先按PR #15 commit检出基线并逐个核对函数/路径/输入张量形状。如源码与本任务书有差异，以源码和既有可行性约束为准，记录差异，不静默改变需求。

## 1. 第一阶段：只读诊断与确定可量化的修改点

在编写新训练算法前输出一份简短源代码审计文档，至少包含：

1. RP4的4个候选风险特征和5个上下文特征，每项原始公式、范围、来源及可能重复计数的场景；
2. Stage与Alternative对应关系；一个阶段在K2同时有多个H/R/HR合法替代候选时，当前特征如何重复计数；
3. “冲突某个替代候选”与“阻断该阶段全部可行执行方式”的区别；
4. 当前PASS动作risk全0、仅共用5维context的具体含义，以及PASS真正推进物理时间的触发条件；
5. 原QualityPolicy.actor与RP4 FusionActor的确切神经网络层、参数名、形状；读取第三方third_party/fjsp_gnn_drl/mlp.py，确认MLPActor(3,31,32,1)的linears参数映射；
6. 新/旧模型都使用相同的MaskedEntityCritic、中央token、PPO.update、reward、同一58例厂内训练bank；
7. 与RP4不同：本轮要从**同一个旧best模型权重**出发做两组继续训练，而不是让新网络重新随机学习全部动作映射。

先写可运行小单元测试暴露候选组合重复计数的语义偏差；不得为了测试而改变既有EventEnv约束。

## 2. 第二阶段：修正跨工作站风险的统计单位

### 2.1 不再按Alternative数量代表“受影响任务数量”

新增独立实现，推荐：
- lower/cross_stage_features.py：纯特征计算，可单测；
- lower/cross_warmstart.py：继承QualityStationEnv的新环境及扩展Policy；
- lower/cross_warmstart_io.py：独立checkpoint格式；
- 不直接改lower/cross_station.py，确保RP4可复现。

从当前状态调用EventEnv.get_legal_actions()获取真实合法StartAction；不要以READY或静态alternatives集合冒充合法START。按当前工作站k，将**其他工作站**合法候选按stage_id分组为：

~~~python
legal_ids = {
    a.alternative_id for a in env.event_env.get_legal_actions()
    if isinstance(a, StartAction)
}
other_by_stage = {}
for station_id, alternatives in env.candidates.items():
    if station_id == env.agent_id:
        continue
    for alt in alternatives:
        if alt.id in legal_ids:
            other_by_stage.setdefault(alt.stage_id, []).append(alt)
~~~

针对当前候选q，只考虑stage_id != q.stage_id的其他阶段。**同一阶段在其他工作站的替代候选因q被启动而失去资格，属于该阶段已被执行，而不是其他阶段受到阻塞；不可计入外部任务损失。**可单独在诊断日志中标记“同阶段多站可替代性”，但不能作为外部阻塞损失。

从engine.calendars.required_resources(stage,q)获得带类型的WORKER、ROBOT、STATION、OBJECT资源键。注意Stage ID唯一执行机制，不可仅用resource intersection代替“同一阶段不能同时执行”的判断；此处同阶段先排除。资源集合可按q.id缓存，但合法性必须每次查询当前EventEnv，禁止缓存过期action mask。

当前q启动后，另一独立阶段t的某个当前合法候选p若与q所需资源相交，则p在**当前时刻**失去立即启动条件；但若阶段t还有至少一个合法替代候选与q资源不相交，t仍可立即启动。这是核心区分。

建议计算下面4个**候选级**特征（名称可微调，但语义不可偷换）：

1. other_stage_any_conflict_fraction：其他工作站当前合法的不同阶段中，至少一个候选与q冲突的阶段比例。
2. other_stage_full_block_fraction：其他工作站当前合法的不同阶段中，所有可用候选均与q冲突的阶段比例。
3. full_block_criticality_fraction：按**不同阶段**计算的估计剩余路径负载加权全阻塞比例；阶段每次仅计一次。
4. mean_alternative_loss_fraction：对每个其他阶段，计算其合法候选被q资源占用影响的比例，再对不同阶段取均值，防止某阶段因10个替代组合而被计10倍。

用各阶段在当前局部工厂全部合法静态候选中的最短已知时长，结合合法DAG计算剩余最长后继路径估计L(t)；COMPLETED的剩余负载为0。该值只用于相对紧迫性特征，**不是实际最优关键路径**。禁止读取未来执行轨迹、测试最终Cmax或最优工时。

例如：

~~~python
other_stages = {
    sid: alts for sid, alts in other_by_stage.items()
    if sid != q.stage_id
}
n = len(other_stages)
if n:
    losses = {
        sid: sum(bool(resource_set(q) & resource_set(p)) for p in alts) / len(alts)
        for sid, alts in other_stages.items()
    }
    any_fraction = sum(v > 0 for v in losses.values()) / n
    full_fraction = sum(v == 1 for v in losses.values()) / n
    mean_fraction = sum(losses.values()) / n
    urgency_fraction = (
        sum(remaining_path(sid) for sid, v in losses.items() if v == 1)
        / max(1, sum(remaining_path(sid) for sid in losses))
    )
else:
    any_fraction = full_fraction = mean_fraction = urgency_fraction = 0.0
~~~

以上为逻辑示意，实际代码需确保数值容差、阶段分组、缓存、不可同时选的资源范围与类型正确。所有特征应有限、可复现、范围归一。候选q不合法时仍要产生有限的占位特征，但不可令它通过动作掩码。

### 2.2 确保PASS具有有意义的协同上下文

保留PASS=0和原掩码/StationEnv.step()。不要偷偷加规则“风险高必须PASS”，也不允许把PASS当成全厂WAIT。

推荐**5个工作站级共享上下文**，供当前站全部候选（包括PASS）使用：

1. other_legal_stage_fraction：其他工作站当前合法的不同阶段数/全厂阶段总数。
2. other_max_remaining_path：其他工作站当前可执行阶段的最大剩余路径负载/Tref。
3. other_active_station_fraction：其他站中至少有一个当前合法START的工作站数/max(1,K-1)。
4. own_legal_stage_fraction：当前站此刻合法START涉及的不同阶段数/全厂阶段总数。
5. own_max_remaining_path：当前站合法START阶段的最大剩余路径负载/Tref。

这5项同样填入PASS行，使PASS评分能看到“我此刻有什么紧迫任务”和“其他站有什么紧迫任务”；PASS特有的风险4项可以为0，但其意义必须和原31维pass标志、上述共享上下文共同解释，不能把0风险解释成“PASS没有机会成本”。

**推荐总维度保持40=旧31+新4+新5。**不要为了维度一致而保留语义错误的旧RP4风险值；新特征版本和名称必须更换。

重要边界：本阶段只是特征计算修正，绝不提前改变站序、动作集、掩码、事件推进或奖励。每次真实START后后继工作站必须重新查询实时合法候选。

### 2.3 用实际事件仿真验证特征含义

至少构造如下**可合法实例**：

A. K2的S21有10个合法替代组合，K3的S31有1个；K1启动q只影响S21的部分资源组合，S21仍有不冲突候选：**full_block应为0，不可认定阻断10个任务**。

B. K2只有一个独立阶段S21，其全部合法候选都被K1的q资源占用：full_block>0。

C. K2同一stage也有替代候选，但stage_id与q相同：不计作“另一个阶段被阻塞”，单独验证唯一执行约束。

D. 两站不共享工人/机器人/对象且工作站不同：冲突指标为0，仍可并行。

E. H、R、HR及OBJECT四类资源竞争；带类型资源键正确，不发生跨类型误判。

F. 某候选阶段READY但因资源占用不可START：不得计入其他站“当前合法”集合。

G. current站选择PASS，跨站共享上下文非全零；若后站已START，后续观测必须更新。

H. 只有一个工作站时所有other_*为0、维度正确、合法动作仍正确。

如需验证“预测的全部合法候选失效”，请用与Engine相同状态的**仅测试用独立复制**提交q START，再读取新的合法START集，对照阶段级冲突预测；不得在特征计算时真的改变原环境状态。

## 3. 第三阶段：保留原Actor架构，精确继承旧QualityMAPPO权重

RP4的FusionActor同时改变网络与输入、全部随机重训，无法辨别混杂因素。本轮必须改为**原MLPActor(3,31,32,1)向MLPActor(3,40,32,1)扩展**；层数和隐藏维度不变。

具体设计：
- 新Policy继续继承AllocationPolicy的masked distribution()/act()；
- self.actor = MLPActor(3, 40, hidden=32, output_dim=1)；
- self.critic = MaskedEntityCritic(hidden=32)，中央30维实体token和8维context保持原样；
- self.evaluate()按新40维Actor段、随后30维中央实体、有效位、8维context正确切片；
- 新Memory沿用VariableMemory.padded()，使用新的quality_pack偏移版本，保存相同旧策略对数概率；
- new_policy.policy_old必须在加载权重后同步；Actor、Critic、PPO.update结构和终局Cmax奖励不改。

每个训练seed使用它自己在RP3中**验证最佳下层QualityMAPPO**的checkpoint：
- reports/P4_C04_F0_RP3/proposed_seed_20262111/lower/best.json
- reports/P4_C04_F0_RP3/proposed_seed_20262112/lower/best.json
- reports/P4_C04_F0_RP3/proposed_seed_20262113/lower/best.json

这些JSON的state_dict可通过lower/quality_io.py::load_policy()读取，**不得**用RP4的跨站随机模型初始化。

在适配器中复制原Actor首层旧31列，**对新增9列权重置零**，所有原有bias、后续linears[1]和linears[2]严格复制；Critic全部参数严格复制。模型原始权重仅做读取，不修改checkpoint内容。

~~~python
# 仅说明关键权重复制，必须在实际工程加入shape/assert/strict校验
from third_party.fjsp_gnn_drl.mlp import MLPActor
with torch.no_grad():
    dst.actor.linears[0].weight.zero_()
    dst.actor.linears[0].weight[:, :31].copy_(src.actor.linears[0].weight)
    dst.actor.linears[0].bias.copy_(src.actor.linears[0].bias)
    for j in (1, 2):
        dst.actor.linears[j].load_state_dict(src.actor.linears[j].state_dict())
    dst.critic.load_state_dict(src.critic.state_dict(), strict=True)
~~~

要注意实际旧QualityPolicy.actor的input=31，MLPActor有3个linears层，旧源码已核对为tanh非线性。新Critic输入的packed偏移后移9列，但**中央实体内容及次序必须完全一致**。

**绝对验收门槛：**在至少3个合法实例（含PASS和多个合法START、两种以上工作站数量）上，扩展前后使用相同当前EventEnv状态和动作掩码：
- 旧QualityMAPPO与新40维暖启动Actor的全部合法动作logits差异在浮点容差内（建议max_abs<=1e-6；数值不达标先查，再记录原因）。
- 每个合法动作的probability差异<=1e-6；greedy动作完全一致。
- 旧、新Critic在同一全厂state上的V(s)差异<=1e-6。
- 完整固定实例/固定分配执行的schedule、Cmax完全一致（初始0步）。
- PASS是否可选、真实时间推进、阶段资源预约一致。
- 新增9列初始权重确实为0；训练后该部分权重出现真实非零梯度/更新（若无则作为失败或重要诊断）。
- act()记录的old log-prob与evaluate()重算相符（如PR4阈值2e-5）。
- 保存/加载新checkpoint后与保存前输出一致。

若无法通过上述“0步等价”，严禁继续正式训练和宣称受控对照成立。

## 4. 第四阶段：两组真正同起点的受控继续训练

**每个seed做两组，而不是“旧best不训练、新网络从零训练”。**

|组别|初始化|Actor输入|训练作用|
|---|---|---|---|
| A：Quality-continuation 对照 |RP3同seed的旧QualityMAPPO best|旧31维|测试旧策略在相同追加预算下能改善多少|
| B：Stage-aware-warmstart 试验 |**相同旧best，扩展9列权重为0**|旧31+修正后的9维|仅检验跨站信息在受控继续训练中是否产生额外收益|
| C：RP4历史负结果 |保留原归档|原RP4 40维FusionActor|只作为历史辅助说明，不重新挑选或覆盖|

A与B继续使用相同的58个厂内训练bank、12原始训练实例对应的投影来源、同6原始验证实例以及固定round_robin验证分厂。

相同3个种子：20262111、20262112、20262113。相同初始旧best权重SHA、相同训练实例循环顺序、相同PPO配置。都从**新建Adam**开始，且必须记录两个优化器相同空初态；不要给一组加载旧optimizer动量而另一组新建。

建议首轮冻结“每组6000次成功EventEnv START/WAIT物理操作”、每约200步完整episode边界更新、每约1000步验证、完整episode超预算结束规则，同RP4一致；额外记录实际PASS、原生微决策数、START/WAIT、PPO更新数和optimizer steps。因微决策数不可能完全相同，公平性的描述应区分物理步预算和优化器计算预算。

**随机数控制：**模型权重复制不应意外消耗训练策略采样RNG；若扩展网络构造使用额外随机数，请先在受控作用域构造，然后显式重置torch/numpy/random训练采样状态。为保证正确性不要强行要求两组在首次更新后动作轨迹始终相同；起点相同、数据相同、评估协议相同才是核心。

保留A与B的initial/best/final三个模型，并以**同6验证集、相同固定分厂、真实global Cmax均值**独立选取各自best。保留严格下降选择、最早同分、包含0步策略，**允许best停在0步，不能把它当成训练成功**。输出各seed的学习增益：best_validation - initial_validation，以及B相对A的差值。检查是否出现B的信息新列始终没有有效权重更新、训练梯度过小或策略变化过大。

建议新增：
- formal_benchmark/run_cross_stage_warmstart.py
- formal_benchmark/cross_stage_data.py
- formal_benchmark/cross_stage_evaluate.py
- formal_benchmark/cross_stage_report.py
- tests/test_cross_stage_warmstart.py

不改formal_benchmark/run_aligned_training.py原RP3历史入口，也不改run_cross_station.py原RP4训练入口；复用其合法公共函数，但报告和结果独立。

### 可选的开发诊断（只在训练/验证，不触碰新测试）

在训练/验证数据上保留：
- 新增特征各维分布、零值比例、冲突强/弱分层与实际合法候选数；
- A/B相同状态下PASS与START logit/probability差异；
- 新增输入置零的敏感性测试（只能说明输入依赖，不能说明Cmax因果改善）；
- 固定站序下跨站共享资源被占用前后的合法候选变化；
- 训练后权重首层新增9列的范数、梯度、更新轨迹；
- 各seed与验证点的真实Cmax曲线和随机初始化/延续训练区别。

如果考虑额外训练预算，请在看到新测试成绩**之前**基于训练/验证预实验确定并冻结，且A/B完全一致；不得在新测试后按排名追加轮次。

## 5. 第五阶段：新的独立测试和逐阶段因果限制

**RP4新9例cross_test_00—08已经暴露，不可继续声称是RP5独立盲测。**

在A/B训练与验证选优后执行新测试，但新测试的配置、生成种子、数据哈希和分配协议必须提前冻结；在所有模型选择完成之前不得读取任何测试结果。使用现有generate_instance/recipe机制生成建议不少于9个、优先12个全新实例；新种子范围可预先选用20267000—20267011，但必须校验不会与RP3、RP4、H2/H3及F0历史数据内容重复。实例覆盖2—3工厂、4—10订单、3—6阶段/订单、不同工作站数、H/R/HR、chain/fork-join/random DAG、非零订单释放及不同跨站资源竞争强度。新分配仍可冻结round_robin、seeded_uniform、reverse_round_robin，分配随机种子与模型种子分离，所有arm完全相同。

全部真实排程必须由EventEnv运行、经过validation/consistency.py检查。核心主表为A vs B，分别报告：
- 每实例、每分配、每训练seed的厂内Cmax、全局Cmax、完整阶段开始/结束、所选候选；
- 平均、标准差、改善/退化/相同配对数，三种子分别结果；
- START、PASS、物理WAIT、真正主动WAIT经过的时间、资源占用、关键阶段就绪到START等待；
- 所选加工时长总和、非最短候选工时溢价、不同阶段的排序变化；
- 训练、验证、推断耗时，模型参数量、真实更新次数、实例难度；
- A、B的冻结起点是否等价与checkpoint SHA是否不变；
- D3QN及RP4旧模型可作为**辅助历史参考**，不可挤占A/B主结论。

性能损失分析要**按原始具体阶段/工厂**追溯。对于WAIT、长工时、资源冲突等，只能陈述轨迹关联；若要声称因果作用，必须固定相同前缀/同状态并在只读克隆的EventEnv里进行真实可执行反事实比较，明确动作差异与后续策略均受到控制，不准仅凭相关性宣称“某特征导致退化”。

如果B无法胜过A，不得再次看到新测试后调特征；如实归档负结果，保留旧正式下层。

## 6. 必须新增的测试与强验收

原326项pytest必须继续通过；新增最少覆盖以下测试集合：

- [ ] 特征计算：10个替代候选仅属一个阶段，不按10个任务计数。
- [ ] 特征计算：部分候选冲突但仍有无冲突替代→full_block=0。
- [ ] 特征计算：所有合法替代都被q影响→full_block=1（相应唯一外部阶段场景）。
- [ ] 特征计算：同stage跨站替代不当成另一个受阻阶段。
- [ ] 特征计算：真实StartAction合法性与READY严格区分。
- [ ] 特征计算：H/R/HR/OBJECT带类型资源匹配正确。
- [ ] 特征计算：只有一个工作站、空其他候选、空当前候选时没有除0/NaN。
- [ ] 特征计算：PASS共享上下文有自身与其他站的真实可执行信息；不越权。
- [ ] 特征计算：每次真实START后的跨站动态特征更新，绝不使用过期候选。
- [ ] 初始策略：31维原Actor与40维扩展Actor logits/prob/greedy完全等价。
- [ ] 初始价值：新旧集中Critic输出一致，token/context完全相同。
- [ ] 模型导入：旧best读取、首层列复制、新列全零、后续层及Critic全部权重严格一致。
- [ ] 模型保存加载：新版本不可误用旧Quality/RP4格式；哈希可验证。
- [ ] 训练一致性：old log-prob重算，policy_old同步；新增9列真实梯度和非零权重更新。
- [ ] 受控预算：A/B各三seed真实train+validation，完整episode边界、记录物理步及PASS。
- [ ] 数据隔离：RP3/RP4历史训练/测试信息不泄漏到新盲测checkpoint选择。
- [ ] 完整合法性：全部订单唯一分厂、全部阶段执行、DAG/资格/释放时间/工人机器人工作站对象资源互斥；
- [ ] 不改变上层PPO、D3QN、DE、EventEnv、原MAPPO、原RP4代码或历史结果SHA。
- [ ] 小型工具或基准测试验证新增特征计算量、缓存不污染重置后的EventEnv。

必须真正执行pytest、新的特征单测、零步等价验收、A/B三个种子的完整训练和验证，再执行新盲测。**没有完成所有真实计算不能宣布RP5通过；失败或超时须如实报告和保留日志**。

## 7. GitHub分支、运行入口及输出清单

建议Codex先读取本任务书所在分支，然后从该分支创建开发分支，以便在新PR中同时保留这份任务书。最终PR相对PR #15原分支，不合并main：

~~~powershell
git fetch origin
git switch -c experiment/p4-c04-f0-rp5-controlled-warmstart origin/docs/p4-c04-f0-rp5-codex-task
# 核对HEAD祖先为PR#15 commit；不要直接从main创建。
python -m pytest -q
~~~

建议最终独立入口如下（可按实际工程CLI适配，但必须在README中给可复制完整命令）：

~~~powershell
python -m formal_benchmark.run_cross_stage_warmstart --prepare
python -m formal_benchmark.run_cross_stage_warmstart --smoke
python -m formal_benchmark.run_cross_stage_warmstart --arm quality_continue --seed 20262111
python -m formal_benchmark.run_cross_stage_warmstart --arm cross_warmstart --seed 20262111
# 同样对20262112、20262113分别运行两组
python -m formal_benchmark.run_cross_stage_warmstart --evaluate
python -m pytest -q
python -m formal_benchmark.cross_stage_report
~~~

**必须实际提供**：
1. 本轮源码审计与实质问题定位：逐项“已确认的代码语义偏差 / 观察到的退化 / 尚未证明的因果”；
2. 新风险特征名称、数学公式、边界、维度与归一化说明；
3. 31→40维Actor精确权重迁移脚本，旧模型SHA和0步等价证明；
4. A/B三seed初始、最佳、末模型和完整训练/验证日志；
5. 优化器状态、物理步、原生微决策、PASS/WAIT、实际梯度和新增权重变化审计；
6. 冻结数据、训练/验证/全新测试SHA与隔离门禁；
7. A/B逐实例、逐分配、逐seed完整排程与独立检查器结果；
8. Cmax主对比表、校验准确的平均与方差、退化清单、收敛曲线；
9. PASS/WAIT、候选工时、资源冲突及瓶颈案例诊断；
10. 运行命令、pytest日志、源码和模型SHA清单、耗时；
11. GitHub Commit hash、PR链接、报告文件路径、未通过项目和后续建议。

输出目录单独设为 reports/P4_C04_F0_RP5/，不覆盖RP3/RP4任何结果。PR正文必须明确：**“本轮是下层特征和权重继承的受控实验，不是已证明的新正式MAPPO，也没有完成上层重新训练”。**

## 8. 验收结论须回答的研究问题

- 修正“候选组合重复计数”为“不同阶段与备选资源能力”后，跨站风险是否具有正确语义？至少提供可执行反例和单测。
- 原QualityMAPPO与扩展Actor在训练0步时是否每个动作概率/完整排程均严格等价？
- 同样从旧best继续训练，B相对A是否改善验证和新测试Cmax？是几个种子稳定改善还是仅某个初始化偶然变好？
- 主动等待和非最短资源组合是否下降？是否出现工作站资源冲突情况下更合理的调度决策？
- 新特征是否被训练**真正使用**（非0初始权重变为有效权重、梯度更新、动作概率敏感性）？使用并不等于收益。
- 如果新方法仍不优，证据更支持特征设计、信用分配、固定站序还是训练不稳定？不能无受控证据便指认唯一原因。
- 本轮能否将新下层替换为正式版本？**只有在验证集和新独立测试中有一致可靠改善，且预算/合法性均通过时才建议替换。**

**严禁：伪造训练、修改旧报告、在被看过的RP4测试集上调参宣称独立验证、替换D3QN为旧MAPPO、通过固定规则覆盖网络动作、隐式修改任务资格或真实Cmax、因模型没有赢就反复刷seed或挑最好测试成绩。**
