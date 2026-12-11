# 第三方来源及本阶段实际复用说明

## P4-C04-F0-RP5

直接复用FJSP移植MLPActor，保持三层tanh/32隐藏，仅首层扩为40维并精确继承旧31列及其余Actor/Critic。更新继承既有PPO.update/Adam；共享资源、CTDE token、掩码、事件协议和Memory padding沿用原实现。40维pack复用RP4布局函数，使用独立修正特征和Checkpoint版本，不调用RP4 FusionActor。原Apache/MIT/GPL许可边界不变，未新增FlexHRCA源代码复制或改动参考目录。任务书与源码审计列出实际复用，原MAPPO、D3QN、DE及历史归档保持。

## P4-C04-F0-RP4

新跨站Actor的局部、上下文、融合评分三支直接使用既有FJSP移植`MLPActor`，集中Critic继续用`MaskedEntityCritic/MLPCritic`，`CrossMAPPO`继承原`PPO`构造、裁剪更新和Adam；掩码Softmax与act沿用AllocationPolicy。新增仅为动态信息、融合组装、内存偏移、Checkpoint及对照实验适配。未改原FJSP快照、QualityMAPPO、Tianshou D3QN或SciPy；本轮未新增FlexHRCA GPL源码复制，原GPLv3来源及已有许可边界保留，未重标许可。实际复用与仅参考的区分见`reports/P4_C04_F0_RP4/跨站特征与源码复用说明.md`。

## P4-C04-F0-RP3

本轮新增冻结数据/厂内投影库、交互计数、同域训练编排与诊断报告。PPO/MAPPO直接调用既有FJSP移植`PPO.update`、MLPActor/MLPCritic及Adam；QualityMAPPO保持站点共享Actor和实体池化集中Critic。D3QN继续执行原Tianshou快照的Double、Dueling适配、Replay/target/Q更新，无另写核心。初始权重全部新随机生成，没有历史预训练当作同域训练。原EventEnv、数学模型与三个/新增两个下载参考项目不修改；DE不训练、不重跑或改编码。原Apache/MIT/BSD/GPL边界保持，无新增GPL源码移植。

## P4-C04-F0-RP2

本轮只增加统一评测、历史验证选优核对、冻结检查及诊断/报告代码。继续运行H2的FJSP移植PPO与L2-RP1 QualityMAPPO；D3QN仍调用原Tianshou快照，DE仅复用既有SciPy搜索归档并使用未修改解码器复核最佳向量。没有新增算法源码移植、训练更新、DE搜索或GPL代码复制，原许可和来源清单保持。固定分配重放只作事后诊断，不替换任一算法主结果。

## P4-C04-F0-RP1

新增Tianshou本地2.1.0 Python源码快照和SciPy本地2.0.0.dev0的`_differentialevolution.py`原文快照，原文件字节与版权头保持不变，来源/SHA256在`third_party/f0_sources/manifest.json`。MIT和BSD-3-Clause全文分别为同目录`TIANSHOU_LICENSE`、`SCIPY_LICENSE.txt`；未重标许可。D3QN实际调用原生DQN Double目标、ReplayBuffer、目标同步、Huber更新及AdamOptimizerFactory；Dueling候选聚合网络和调度接口是新增适配。DE实际执行下载的SciPy纯Python差分变异/交叉/选择/种群更新，使用安装的SciPy支持库；随机键解码为新增。未提取或声称运行参考论文作者未公开的程序。原三个项目及新增两份下载参考源目录保持只读；本轮没有新增FlexHRCA GPL源代码移植，既有复用和许可边界保持。详见`reports/P4_C04_F0_RP1/SOURCE_REUSE.md`。

## H3-RP1

继承H3的原PPO、QualityMAPPO、FJSP MLPActor/MLPCritic和Adam更新路径；新增瓶颈子实例抽样、冻结数据集、控制组和原始事件归档。`evaluation/h2_train.py:episode`仅增加默认关闭的include_events记录选项，原调用返回行为保持兼容。没有修改网络、事件环境及原始参考项目，没有复制新增GPL代码或更改数学约束。

## P4-C03-H3

H3直接构造原`PPO(..., policy_class=FeedbackPolicy)`及`QualityMAPPO`，调用继承的FJSP移植裁剪PPO更新和Adam，不覆盖更新逻辑。冻结、验证、切换、真实上层分配到厂内子实例的投影和记录审计为新增编排代码。网络来自既有FJSP MLPActor/MLPCritic；调度继续调用FactoryCoordinator/QualityStationEnv/EventEnv。原始三个参考项目和许可文本均未修改，无新增FlexHRCA GPL源码复制。

## P4-C03-H2

`FeedbackPolicy`继承`upper.policy.AllocationPolicy`，其Actor和Critic构造直接使用已移植FJSP-GNN-DRL的MLPActor/MLPCritic，继承原distribution/act和Categorical动作掩码。仅evaluate的工厂池化加入实体有效位以排除填充。`evaluation.h2_train`直接构造原`PPO(..., policy_class=FeedbackPolicy)`并调用未改的`PPO.update`和Adam；`FeedbackMemory`仅构造混合工厂数的填充视图。领域模型、生成器、独立检查器及冻结质量MAPPO沿用现有模块。未复制FlexHRCA GPL源码；原许可文本、来源manifest和三个参考项目保持原样。

## P4-C03-H1 实际复用补充

H1 不新增强化学习算法：上层继续使用已移植的 FJSP-GNN-DRL `MLPActor/MLPCritic`、`upper/ppo.py:PPO.update`、动作掩码和 RP1 优势处理；下层直接加载 RP1 `l2-rp1-quality-v2` 检查点并调用现有 `FactoryCoordinator`/`EventEnv`。H1 仅新增冻结权重校验、两种上层初始化、真实反馈训练入口和结果整理脚本，没有修改三个原始开源项目。

## P4-C03-L2-RP1 实际复用补充

`lower/quality.py` 继续实例化已 vendored 的 `third_party.fjsp_gnn_drl.mlp.MLPActor`，并继承既有 `upper/ppo.py:PPO.update`、Adam、裁剪目标、掩码分布和 `VariableStationEnv` 的事件交互；RP1 新增的 8 个候选级特征只是观测适配，不是另一套 PPO。`lower/quality_io.py` 使用独立的 `l2-rp1-quality-v2` 结构/特征版本检查，旧 L1/L2 检查点仍走原加载器。四种 U1 分配由 `allocation/coordinator.py` 继续实际调用 C 阶段 EventEnv；没有把训练结果查表作为奖励，也没有用固定策略替换 MAPPO 动作。

FlexHRCA 仍只作为 B/C 已采用的人机组合、资源资格和独立工时的领域表示来源，没有复制或导入 GPLv3 源码；原 GPLv3 文本和来源记录保持不变。job_shop_lib 本轮没有实际移植或调用。Apache-2.0 的 FJSP-GNN-DRL 来源、原文和许可证文件保持不变。

## P4-C03-L2 实际复用补充

保留L1全部MLP和PPO运行路径。新增`lower/variable.py`直接实例化原vendored MLPActor作为候选Actor与共享实体编码器，MLPCritic作为池化后的价值头；继承`AllocationPolicy.distribution/act`和`PPO.update`，不覆写更新器。动作/实体补齐及掩码池化是新增接口适配，不是另一强化学习算法。原PPO、Adam、裁剪、RP1优势逻辑源码未改；L1固定尺寸模型/检查点入口继续保留。

多工厂协调器只在选择mappo时加载新下层权重，各厂仍调用原EventEnv。FlexHRCA继续仅用于已有候选/多前驱/具体人机组合表示的适配，没有新增GPL源码复制、导入或算法调用。三个原始项目及Apache/GPL全文不变。job_shop_lib没有本轮实际移植；未开发GA/CP-SAT。详见L2源码复用及约束报告。

## P4-C03-L1 实际复用补充

`lower/policy.py:StationPolicy`直接实例化已移植的`third_party/fjsp_gnn_drl/mlp.py:MLPActor/MLPCritic`，并继承`upper/policy.py:AllocationPolicy.distribution/act`，实际使用其masked_fill、softmax、Categorical采样及log-prob路径。Actor对本站候选逐项评分，Critic改用工厂全局向量，取代上层mean/max池化。

`lower/mappo.py:MAPPO`直接继承`upper/ppo.py:PPO`，没有覆写`update`。原FJSP移植的PPO裁剪、价值MSE、熵、Adam、反传、梯度裁剪、policy_old同步及RP1固定优势逻辑实际运行。L1对上层文件仅增加可注入policy_class参数，默认上层行为不变；多智能体缓存继承原Memory并增加工作站/时间/回合标识。Apache-2.0来源、原文和许可证继续保留，未复制HGNN调度环境。

重新读取FlexHRCA `hrcStation.py:Human/Robot/Productt.set_jobs/HrcStation.Time_idx_to_hr_1xx/set_operator_product_Time`，沿用B/C已建立的多前驱、H/R/HR及具体人机组合独立工时表示，转为Stage–Alternative–station动作。**这是表示思想的适配，不是GPL源代码移植**；没有导入、复制其GA、解码器、十进制编码或9999规则。原GPLv3全文与原源码保持不变；未来若实际复制其代码必须遵守原GPL要求，不能将其改标Apache。job_shop_lib本轮仍无源码移植或运行调用。详见L1实际源码复用清单和哈希核验。

RP1补充：保持原vendored FJSP-GNN-DRL MLP与PPO原文、许可及来源不变。在同一`upper/ppo.py`移植更新器中新增可选的冻结/活跃样本优势处理及诊断，保留实际移植的clip、value、entropy、Adam、policy_old同步及默认legacy兼容路径。文件顶部显著标注RP1修改；未另引入PPO库、未移植GPL算法，也未修改三个参考项目。Apache/GPL许可全文和后续FlexHRCA复用边界仍按下文处理。

## P4-C03-U1 实际移植（最新）

本阶段实际复制下载的FJSP-GNN-DRL `mlp.py`，在上层运行中直接实例化其MLPActor/MLPCritic；保留源文件原有L2D链接与类实现，仅统一文本换行/末尾换行。`upper/ppo.py`为`PPO_model.py`的修改移植版，显著标注MODIFIED、原文件/范围及差异，保留实际clip loss、反向传播、Adam和旧策略同步路径。原PPO完整文本作非执行参考保存于`third_party/fjsp_gnn_drl/PPO_model.py.reference.txt`。

下载副本的原Apache-2.0全文位于`LICENSES/FJSP-GNN-DRL-Apache-2.0.txt`；原目录无单独NOTICE文件。来源路径、原始SHA256、AST核对和修改明细见source_manifest及本阶段报告。没有把这些第三方文件改标MIT，也不将本说明作为整工程重新授权。

FlexHRCA继续通过B/C已采用的人机候选工时、阶段前驱及同步执行表示提供领域基础；U1没有复制/导入其GPLv3算法代码。原GPLv3全文存`LICENSES/FlexHRCA-GPL-3.0.txt`供后续移植溯源。GA仍暂停；若将来实际移植其算子/GA，应保留原GPLv3许可、版权/来源和修改记录，不能把移植的GPL代码改标Apache或用本说明替代原许可要求。具体实际复用/保留路径见本阶段报告。

job_shop_lib在U1没有实际代码移植或运行调用；原MIT及可选辅助定位保持不变，CP-SAT仍暂停。原三个开源项目始终只读。下文为B/C阶段历史说明，其中“本阶段未复制”仅指当时B/C，不覆盖上述U1的实际Apache代码移植。

C阶段补充：事件动作、日历、记录、指标和测试为本工程新增实现，直接使用B阶段类型；未从三个参考仓库复制/导入代码，未新增第三方运行依赖，也未修改原参考项目。以下保留B阶段复用说明；将来实际移植GA时仍按原许可处理。

基准审查提交：`zzhzzq924-lang/Chapter_four@e51eef7`。三个本地参考项目保持只读，本工程运行不需要它们的安装环境。

| 来源 | 已检查部分 | 本阶段实际采用/未采用 |
|---|---|---|
| FlexHRCA，原LICENSE为GNU GPL version 3 | `hrcStation.py` Human:12–40、Robot:41–62、Productt.set_jobs:71–78、add_product:80–88、random_MSOS:96–112、组合编码114–134、初始化136–159 | 借鉴异构人机、全部前驱列表、不同资源组合独立工时的表示思想；改为稳定ID和新不可变数据类。未逐字复制、导入或调用这些源文件；未移植GA/decoder/模糊数；未保留100+h*10+r或9999约定 |
| FJSP-GNN-DRL，Apache-2.0 | A阶段已审查；B阶段无需其网络/环境 | 本阶段没有移植或调用代码 |
| job_shop_lib，本地1.7.2，MIT | A阶段已审查；B阶段无需其模型/求解器 | 本阶段没有移植或调用代码 |

本阶段新增源码为根据P4-C01及最新仿真口径编写的数据/校验实现，未将第三方源文件重标为本工程许可证。FlexHRCA原始源码仍按原GPLv3保留；若E阶段实际移植GA代码，届时须随所移植代码保留原许可文本、版权/来源及修改记录，不能仅靠本说明代替。

实例全部是抽象仿真编号与参数，无需真实工厂数据。示例A是用户研究模式的固定配方；B/C为本工程生成器产物。不将合成值称为FlexHRCA原论文实测值。本阶段没有赋予用户新工程额外公开许可；私有仓库权限保持原样。
