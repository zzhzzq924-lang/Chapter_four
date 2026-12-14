# F9联合Cmax约束交替优化

基线PR #36，commit `2890a2a75fd5c2d5e75ec3bf1f04f8f052eb0f2c`。完整工程中执行：

```powershell
python -m formal_benchmark.run_f9_joint --prepare
python -m pytest tests/test_f9_joint.py -q
python -m formal_benchmark.run_f9_joint --all
python -m formal_benchmark.f9_report
python -m formal_benchmark.f9_delivery --package
```

现成证据无需训练即可恢复：

```powershell
python -m formal_benchmark.f9_delivery --restore .
```

首先按基线各归档说明恢复F4、RP4、F8、RP3历史模型及数据。F9恢复器逐分片、整包与成员SHA校验，拒绝覆盖内容不同的现存文件。

所有新结果位于`reports/P4_C04_F9_JOINT_ALTERNATING`，保留旧审计原件，不改历史结果。配置在首次数据准备时冻结为protocol.json；数据文件SHA被固定，后续不会重生成已有正式协议。

30个训练父实例、12个新验证父实例、12个新测试父实例。工厂1/2工作站、1/2人机数、1/2加工时间倍率来自原冻结配方，不依据旧测试成绩调参。4/6/8订单对应三个事先确定的难度组，各验证/测试组4例。新划分间检查全部合法非空工厂订单子集的语义隔离。测试准备时只生成结构，选模完成前不执行其排程。

分组是组合工况：4订单/chain、6订单/fork_join、8订单/random；不是订单数与拓扑的完整正交试验。资格概率、冲突概率、每订单阶段数以及2/3工厂配置随原配方变化；释放规则按实例序号交替采用全0与0/3/6交错释放。原生成配置的release_time字段被该显式规则覆盖，最终JSON和SHA是实际实例依据。结果不能外推为全部订单数×拓扑组合均已验证。

下层训练库是当前冻结上层实际分厂后得到的厂内投影。每轮重新建立并保存来源完整排程与JSON子实例；不是凭空生成单厂替代题。F4上下层完整权重严格加载，现有F8 GAE、增量奖励、PPO裁剪更新、Actor/Critic、Adam及EventEnv直接复用。下层Adam使用0.0002，上层使用既有F7/F8参数；没有BC。

A阶段3000物理步，约每200步更新、每1000步联合验证；回合结束可略超过目标。B阶段120完整订单分配回合，每12回合更新、每60回合联合验证。验证覆盖完整12父实例。仅接受平均Cmax严格降低且每个组均不超过已接受组合及F4初始组合相应均值1.02倍的候选；同分保留早期。拒绝时一并恢复policy、policy_old和Adam状态。

`selection.json`中的`upper_sha/lower_sha`为参数张量摘要，`candidate_sha`为候选文件SHA；`complete.json`的`upper_sha/lower_sha`则是最终best文件SHA。两种摘要含义不同，不应直接交叉比较。物理步沿用F8统计口径：成功START次数加真实时间推进次数，不等于工作站微决策数。

第一轮至少改善1%才允许第二轮；第二轮同预算，最多累计约6000下层物理步和240上层回合/种子。没有超出两轮的扩训、事后加预算或换种子。每次候选及SHA均保留，selected为实际接受组合。

两个种子最终完成、模型SHA写入收据后才产生test_unlock.json并执行新测试。GA/DE分别保持24种群、20代，使用原随机键解码器；新实例必须重新搜索。CDR3每例一次，其他六种算法每例两种子，合计156条实际系统排程，不复制确定性结果凑种子数。所有模型推断确定性，各条排程通过原独立一致性检查器。

完成阶段可重用complete收据和已核验的测试记录；未完成训练阶段不支持从resume.pt自动恢复，发生中断应先保留整个未完成阶段目录再处理，不能将重跑称为严格连续训练。resume.pt保存优化器和RNG以便审计，不宣称已实现恢复入口。

`f9_report`保留所有退化分组与实例；`f9_delivery`再次复核历史数据、历史源码、历史模型、新数据和156条排程。不得把验证收益称为已证明的测试泛化收益，也不得把本实验解释成与所有固定下层训练方案的因果对照。
