# P4-C04-F8 实现审查说明（仅代码阶段）

## 交付边界

本轮以 F7 PR #29 的完整工程为基础，补齐 F8 独立配置、正式数据生成函数、Critic 校准与联合训练函数、真实专家 rollout、上层BC/RL函数、五算法评测/报告函数、运行入口和专项 fixture 测试。没有调用正式 `prepare()`、没有读取正式训练权重、没有生成 F8 数据银行、没有生成专家轨迹、没有进行 Critic/BC/RL 训练、没有测试集评测，也没有运行五算法或十算法对比。未创建 `reports/P4_C04_F8_*` 训练结果目录。

F7 的 `upper/f7_gae.py`、`lower/f7_release_env.py`、`upper/f7_trial_env.py`、`formal_benchmark/f7_data.py`、`formal_benchmark/f7_train.py` 和历史报告未修改。F7 的 GAE（gamma=1、lambda=.95，纯零时间 PASS 为1）和增量奖励继续由未来 F8 训练入口复用。

## 文件与实现对应

|文件|实现|
|---|---|
|`formal_benchmark/f8_config.py:9-72`|两个种子、180个下层样本的9格联合配额、异步释放下限、Actor/Critic/上层学习率、GAE参数、240条专家轨迹计划；`validate_quota_counts` 对配额做精确相等检查。|
|`configs/f8_training_refinement.json`|与代码一致的冻结配置；明确 `formal_execution=false`，下层联合学习率0.0002、Critic学习率0.0003、18000物理步、Critic 10轮及上层240条专家轨迹计划。|
|`formal_benchmark/f8_data.py:23-59`|确定性释放时间、包含0的交错释放、订单替换后安全 `time_upper_bound` 重算，并调用 DAG/实例静态校验。|
|`formal_benchmark/f8_data.py:60-111`|显式 `factories=[...]` 的小型 fixture 生成和基于已编译合法 alternatives 的跨工作站共享工人/机器人判定；不把资源数量等同于实际竞争。|
|`formal_benchmark/f8_data.py:123-163`|语义隔离账本、重复ID重命名检测、禁止集不完整时 fail-closed、历史输入清单缺项报错。语义摘要复用 F7 已审计函数，未宣称一般图同构穷尽。|
|`formal_benchmark/f8_critic_pretrain.py:16-135`|Actor tensor hash、`requires_grad_(False)` 冻结、真实回报逆序目标、`-(Cmax-time)/scale` 校验、仅 Critic 参数 Adam(0.0003)、梯度裁剪、原子保存、协议/Actor SHA 恢复和最佳模型保护。|
|`formal_benchmark/f8_experts.py:7-88`|ECF 三元组确定性教师选择、前缀后缀真实目标、四轨迹接口、随机前缀与 ECF 标签分离、相同父/前缀/订单/mask/特征/下层SHA 去重和矛盾状态拒绝。调用方必须提供真实合法 rollout，模块不查询未来订单结果。|
|`formal_benchmark/f8_data.py:174-287`|正式180样本生成器：有限候选次数、9格配额、135个多站结构检查、至少90个异步释放、每个非空格覆盖、语义禁止投影和JSON冻结清单。生成器只在显式授权阶段被调用。|
|`formal_benchmark/f8_critic_pretrain.py:137-273`|真实`F7ReleaseStationEnv`轨迹采集、变长padding、360条/种子轨迹接口、RTG与物理Cmax一致性检查、10轮Critic MSE校准、0/5/10验证记录、Actor冻结及解冻后的0.0002联合Adam。|
|`formal_benchmark/f8_train.py`|正式下层校准后MAPPO、上层240条专家BC和600回合PPO函数；所有实例、验证器、输出目录和协议摘要显式传入，避免误读F7结果。|
|`formal_benchmark/f8_pipeline.py`|授权阶段的实例读取、Critic、下层、专家、BC、RL编排，阶段之间以receipt和冻结权重路径连接。|
|`formal_benchmark/f8_evaluate.py`|复用GA/DE/CDR3/F4历史排程并实际执行F8新模型36条排程的五方法评测及汇总接口；不在本轮调用。|
|`formal_benchmark/run_f8_training_refinement.py`|独立入口。`--plan`只打印配置；正式阶段必须显式`--authorize-formal-run`，授权后按receipt调用数据、Critic、下层、专家、BC、RL、评测和报告接口；本轮未使用授权开关。|
|`tests/test_f8_data_plan.py`|9格配额、异步释放和安全边界、合法 alternatives 竞争、语义重复及清单 fail-closed。|
|`tests/test_f8_critic_pretrain.py`|物理剩余回报目标、真实EventEnv轨迹、冻结 Actor、Critic 实际更新、变长padding和0.0002解冻优化器。|
|`tests/test_f8_experts.py`|ECF 标签、随机前缀不冒充专家、状态去重、矛盾标签拒绝和真实多工厂EventEnv专家轨迹。|
|`tests/test_f8_resume.py`|epoch5 原子恢复、最佳文件哈希不被较差 epoch 覆盖、协议/Actor 不匹配拒绝。|
|`tests/test_f8_phase_gate.py`|`--plan` 纯输出；正式阶段没有授权时退出，不写入临时目录。|

## 配额和数据隔离设计

下层配额严格为：单工作站 `(18,27,0)=45`，双工作站 `(18,63,27)=108`，三工作站 `(0,18,9)=27`，总计180。未来正式准备必须从F7训练父实例生成合法的新投影或调用 `generate_instance` 的显式工厂配置；不得复制已有一站实例改ID。每个多站实例的竞争统计必须由合法 alternatives 的跨站资源交集给出。至少90个样本覆盖含0的异步释放，且每个非零格均覆盖；`with_release_times` 会重算释放上界并重新静态验证。

未来正式隔离过程必须先完成历史输入清单，再建立测试/验证父实例及其合法非空订单子集的语义禁止集合；`IsolationLedger` 对清单不完整、语义重复和禁止投影全部 fail-closed。本轮只用合成 fixture 验证机制，没有生成正式禁止集或数据银行。

## Critic、联合微调和专家计划

未来下层 Critic 校准使用训练单厂实例的两条真实轨迹/实例，Critic target 由当前微决策到终止的真实奖励逆序得到，并逐行核验 `-(Cmax-time)/scale`。冻结 Actor 不进入优化器，校准后才重建学习率0.0002的联合 PPO Adam；F7 GAE、动作掩码、释放前瞻和奖励实现保持不变。

未来上层仅对原60个训练父实例生成4条合法轨迹，共240条。第一条全程ECF，另外三条只在前1/2/3个有多个合法工厂的决策处使用固定种子合法分支，之后回到ECF。只有实际进入ECF后的状态产生 Actor 模仿标签；随机分支状态保留其真实后缀信息，不能冒充标签。相同状态教师动作或后缀目标冲突会报错，不做平均掩盖。

## 断点和阶段门槛

Critic 与 BC 的恢复载荷必须包含阶段、协议SHA、Actor SHA、模型和优化器状态；`preserve_best` 只允许改善分数覆盖最佳文件，较差恢复不会覆盖历史最优。所有正式入口在授权前拒绝执行，且本轮没有任何正式阶段命令。F7历史 BC/RL 文件不会被本轮覆盖。

## 实际轻量测试

执行命令：

```text
.venv-u1\\Scripts\\python.exe -m pytest tests/test_f8_data_plan.py tests/test_f8_critic_pretrain.py tests/test_f8_experts.py tests/test_f8_resume.py tests/test_f8_phase_gate.py -q
```

结果：**16 passed in 6.40s**。另外执行：

```text
.venv-u1\\Scripts\\python.exe -m formal_benchmark.run_f8_training_refinement --plan
```

成功打印180样本配额、学习率、GAE和240专家轨迹计划；临时目录没有创建文件。没有运行全量历史回归测试，也不声称全量测试通过；没有执行任何正式数据/训练/评测命令。

## 尚未验证和停止条件

正式数据生成的90/180异步比例、135个多工作站资源竞争覆盖、历史所有合法投影的完整禁止集、360条/种子 Critic 轨迹、240条/种子专家轨迹、实际 Critic MSE 变化、18000物理步、上层BC/RL和五算法36条F8排程均尚未运行，必须由后续明确授权的实验任务验证。本轮到此停止。
