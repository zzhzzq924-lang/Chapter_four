# P4-C03-L1：下层MAPPO核心架构与真实训练闭环

基础提交：`81bd84da8573d53a39649b08b5ea512cd4cbdfab`。开发分支：`feature/p4-c03-l1-lower-mappo`，PR以`feature/p4-c03-u1-rp1-learning`为base，依赖PR #4及前序PR。本阶段没有重训上层PPO、没有联合上下层训练，也没有CP-SAT、GA或正式规则基线。

## 1. 验收结论与实际训练结果

真实运行3个种子，每个96回合、8回合一次更新、共36次更新。**288/288回合真实完成且通过既有独立最终记录一致性检查**；11610条多智能体转移通过保存后的奖励/回报/掩码/事件时间核验。所有36次更新Actor与Critic参数变化均大于0。重新加载9个初始/最佳/末检查点，另外执行54次推断，全部合法完成；C阶段固定前缀WAIT例两条路径独立检查后分别为16与14。

| 种子 | 训练回合 | 初始贪心Cmax | 末模型贪心Cmax | 最佳贪心检查点Cmax | 训练采样Cmax范围 | 采样均值 | 完成/检查通过率 |
|---|---:|---:|---:|---:|---|---:|---|
| 20261211 | 96 | 26 | 21 | 20 | 15—27 | 20.541667 | 100% / 100% |
| 20261212 | 96 | 19 | 21 | 19 | 15—29 | 19.937500 | 100% / 100% |
| 20261213 | 96 | 21 | 21 | 19 | 15—28 | 20.177083 | 100% / 100% |

最佳检查点包含初始化候选，不将初始好结果称作学习所得。第一个种子的末贪心比初始化好，第二个变差，第三个相同；训练采样最小15不是贪心结果，也不是最优性证明。**本轮证实了CTDE真实训练闭环，没有证实稳定的性能改善、收敛或泛化。** 未删除较差结果、未选择性报告种子。

三个种子各12次更新中参数L2变化的累计量（不是初末权重距离）：Actor分别1.173345、1.475879、1.378832；Critic分别1.081299、0.912501、0.999250。逐次梯度、参数变化、value MSE、贪心Cmax、活跃样本数、每站样本数见`train/seed_*/updates.json`。训练曲线`train/training_curve.svg/png`保留原始波动，不做平滑后收敛叙述。

## 2. 实际架构与代码位置

| 文件/函数 | 实际行为 |
|---|---|
| `lower/env.py:StationEnv` | 只包装既有`EventEnv`，每个工厂恰一个事件环境和共享日历；没有重新实现预约、完成事件、DAG或释放 |
| `StationEnv.action_mask` | 本站具体Alternative索引，0为PASS；按所有本站候选的固定顺序填充，额外位置始终False；每个决策重新查询原环境合法动作 |
| `StationEnv.step` | START使用当前新token交给`EventEnv.step`；PASS仅结束本站本轮决策；整轮结束再决定时间推进；终局先独立检查再返回reward |
| `local_observation` | 每候选23维：模式/资源ID秩/工时、阶段状态、相关前驱进度、相关人机站/组占用剩余、释放时间、时钟和协议信息；不包含别站完整队列或全局向量 |
| `global_observation` | 本固定例262维：全厂所有阶段状态/记录、释放、完整前驱邻接、冲突组成员、全部资源占用剩余、候选描述以及协调cursor/round_started |
| `lower/policy.py:StationPolicy` | 一个共享MLPActor逐项评分；一个MLPCritic读取全厂向量；继承U1 distribution/act；执行时只调用`act(local, mask)`，不调用Critic |
| `pack_observation` | 为沿用现有PPO张量缓存，把局部候选与广播的全局向量存成统一张量。evaluate严格切片，Actor只取局部列，Critic取第一行全局列，不向Actor泄漏全局输入 |
| `lower/mappo.py:MAPPO` | 继承`PPO`且不覆写update；只注入StationPolicy并要求RP1固定活跃优势。共享参数多智能体PPO/CTDE，无额外优化器循环 |
| `MultiAgentMemory` | 继承Memory，记录每个站点条件动作的局部/全局观测、mask、旧log-prob、reward、terminal，另存agent_id、time/next_time、episode_id |
| `lower/train.py:run_episode/train_seed` | 实际执行完整排程，有限步guard，独立检查，保存每回合日志；每次PPO更新后重新执行贪心排程 |
| `lower/evaluate.py`、`lower/audit.py` | 独立入口重新加载权重、运行新的环境；逐个重新检查训练输出及9个检查点的54次推断，核验缓冲的终局回报 |

固定实例为3工作站、2工人、2机器人、8阶段、12个具体候选，最多每站4候选，加PASS后填充到5项。包括H→HR→R、H/R择一、多前驱汇合、独立分支、跨站共享人机以及冲突组。`lower/examples.py:training_instance`为明确可复现配方，所有种子使用保存的同一个`fixed_instance.json`；没有要求真实工业数据，也没有引入真实部件结构。

## 3. 协调协议：顺序条件决策与PASS

同一时刻按工作站ID排序，每站一次决策。每次START立刻由原EventEnv原子提交，再刷新后续站点观测/掩码，避免对同一阶段或人机资源使用过时掩码。协议不是先独立采一组过期动作再丢弃冲突动作；因此保存的旧log-prob正好对应实际执行的条件动作，不做未记录的动作替换。

若一轮存在START，结束后在相同物理时刻继续新一轮，直到某完整轮没有START。零START轮且有真实未来事件时，调用原WAIT推进至最近事件，并由EventEnv先处理全部同刻完成、释放、订单释放和READY；即使还有可启动任务，也允许全部PASS来主动等待。

若没有未来事件且当前轮尚未START，最后一个仍有合法START的站点屏蔽PASS。这里“最后”按剩余站点中是否存在合法START判断，不要求最后编号站点必须有任务。之前站点可以PASS，最后可行站必须选择真实合法候选。该约束在采样前写入mask，无事后强制动作，也不会产生无限PASS或假死锁。真正无事件且无合法START的异常由原环境明确报错，未用伪奖励隐藏。

时间推进仅在完整轮之后；PASS本身无全厂WAIT权限。一次排程有限：每个START消耗一个未启动阶段，每次推进消耗完成/订单释放事件；每轮至多N站决策。保留有限步guard，异常未完成排程不会获得奖励。

CTDE执行采用共享资源仲裁与局部Actor，不声称无通信、无中央仲裁的完全同时分散控制。固定站点优先级可能产生偏置，是本轮明确保留的限制。

## 4. PPO复用与事件时间回报

所有站点共享Actor参数，Critic输入当前条件决策前的全局工厂状态，团队联合策略按站点顺序因子分解。一次工厂排程是一个episode，不为各工作站伪造独立终局。

中间reward=0，全部阶段实际完成且`check_schedule(...).require_valid()`通过后，仅最后一条团队转移收到`-actual_Cmax/Tref`。本例Tref=34，仅为固定归一化尺度；并非用总工时替代真实Cmax。gamma=1，因此每个站点/零时间微决策得到同一终局回报；没有按动作数或站点数重复折扣或重复支付终局奖励，dt保留真实事件时间差。轨迹串联时依靠真实terminal分隔各回合。

MAPPO.update就是U1/RP1的PPO.update；已移植的ratios、clamp、surr1/surr2、MSE、entropy、Adam、zero_grad/backward/step、梯度裁剪、旧策略同步全部实际运行。固定旧Critic优势在一次更新内不重算，只有mask中选项多于1的决策参与Actor/熵损失归一化，强制PASS/START状态仍训练Critic。没有新造另一套PPO或调用替代RL库。

磁盘`buffers/update_*.json`保存11610条agent/time/mask/action/log-prob/reward/terminal/return/advantage；完整局部及集中输入在训练时内存缓存使用，磁盘以确定实例、特征定义和执行trace重建，不把未保存的观测数组声称为已逐项落盘。模型JSON绑定实例digest、候选顺序和协议，可安全加载为推断权重；不含优化器状态，尚不支持断点续训。

参数：CPU、hidden=32、lr=0.0005、Adam betas=(0.9,0.999)、clip=0.2、K_epochs=4、vf=0.5、entropy=0.01、minibatch=128；同配置3个固定seed。没有根据末结果反复挑选超参数。

## 5. 验证与运行命令

实际环境：Python3.12.10、PyTorch2.13.0+cpu、NumPy2.5.1、pytest8.4.2，复用独立`.venv-u1`，未在原开源目录安装或运行训练。命令相对工程根目录：

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.venv-u1\Scripts\python.exe -m pytest tests/test_schema.py tests/test_event_env.py tests/test_upper_ppo.py tests/test_rp1.py tests/test_lower_mappo.py -q --junitxml=reports/P4_C03_L1/pytest_final.xml
.venv-u1\Scripts\python.exe -m lower.train --config configs/l1_small.json --output reports/P4_C03_L1/train
.venv-u1\Scripts\python.exe -m lower.audit --root reports/P4_C03_L1/train
```

最终**200 passed in 9.17s**，原174测试源码保持不变，新增26个参数化用例，测试未删除或放宽。首次25pass/1fail原因及修复保存在`开发测试记录.md`。覆盖实际继承方法/第三方类/Adam、Actor无全局输入与推断不调用Critic、填充非法概率严格0、资源冲突/原子HR/阶段重复、非法动作不变、PASS与主动等待、无未来事件的防空转、并行DAG/汇合、同刻释放、H4→HR3→R5、真实终止、订单释放、共享团队回报、真实参数变化、两个完全相同seed训练复现、独立推断及篡改记录拒绝。

既有独立检查器仅依据原实例和最终记录重建阶段覆盖、归属、模式/资格、整数时间、DAG及H/R/K/OBJECT半开区间互斥。没有把它称为独立事件trace验证器；释放时刻和原子性由原C内核及相应用例保障，不是完整形式化证明。

## 6. 仍需后续处理

1. 当前回报稀疏、决策共享同一终局信用，贪心性能没有稳定提升；后续可在单厂固定基准上检查Critic条件估值、探索与信用分配，不凭参数更新称作学会优化。
2. 无多工厂联合训练、上层与下层交替/联合优化、跨层反馈学习；不能将本轮称为完整分层MAPPO系统。
3. 固定实例/尺寸的Critic展平输入与digest绑定模型，不支持一个权重直接跨规模推断；全局特征维度会随实例增长，暂未引入GNN。
4. 顺序站点优先级与共享仲裁是明确协议，不是自由同时博弈；可变候选使用填充掩码，未把非法位当动作。
5. 未证明MAPPO学会WAIT=14；只验证动作机制可表达该合法路径。未开展正式基线、最优性或泛化评估。

源码复用与许可见`实际源码复用清单.md`及`source_verification.json`；约束映射见`模型约束实现映射.md`。完整训练/独立推断数据在`train/`，本地归档保留PNG，GitHub提供SVG及全部数值。
