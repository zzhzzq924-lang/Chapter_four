# D3QN、DE源码复用与论文对应

## 版本、来源和原文件保护

本轮从用户下载目录读取Tianshou与SciPy，不从论文PDF声称提取作者程序。Tianshou下载副本的`pyproject.toml`及`__init__.py`均标2.1.0；SciPy下载副本`pyproject.toml`为2.0.0.dev0。ZIP展开目录没有可核实的Git提交号，因此用逐文件SHA256标识本地快照，不将名义版本当作上游发布版本证明。

`third_party/f0_sources/manifest.json`保存原绝对路径、相对路径和SHA256。`formal_benchmark/vendor_sources.py`只从原目录复制到新目录，拒绝覆盖。Tianshou全包Python源码保持字节不变，以支持其包初始化导入；保留其他模块不表示本轮开发或试验了其他算法。运行时`algorithms/d3qn.py`检查实际导入路径必须是此快照。原始参考项目未修改。

SciPy优化器是下载副本`scipy/optimize/_differentialevolution.py`的逐字快照，动态加载为独立模块。该文件调用已安装SciPy 1.18.0的公共/内部支持函数和已编译库；未编译整套SciPy main，不能把运行环境整体称为SciPy 2.0正式发布版。实际版本与平台见environment.json。所用优化器纯Python文件的SHA256可复核。

## 实际源码执行路径

|来源文件与函数|实际复用|本项目改造及原因|
|---|---|---|
|Tianshou `algorithm/modelfree/dqn.py:DiscreteQLearningPolicy.forward/compute_q_value/add_exploration_noise`|直接调用原函数；原生masked greedy及epsilon探索|观测包装为Batch(obs=Batch(obs=候选矩阵,mask=合法向量))；非法候选从采样前排除，不事后修复|
|同文件`QLearningOffPolicyAlgorithm._greedy_target_q`与`DQN._target_q`|原在线网络选动作、目标网络评价；`is_double=True`|终止状态合法集合为空；原生实现将无动作下一状态Q置0。单元测试用在线[3,1]、目标[2,99]验证Double目标为2而非99|
|同文件`_periodically_update_lagged_network_weights`、`DQN._update_with_batch`|原生目标网络更新、Huber TD loss、反向与优化器更新|本项目只调用`algorithm.update(buffer, sample_size=32)`；未覆写Bellman/TD更新|
|`algorithm/algorithm_base.py:compute_nstep_return/Algorithm._update`|原生3步回报、终止截断处理、回放抽样编排|gamma=1保持真实Cmax目标，不按零时长START次数额外折扣|
|`data/buffer/buffer_base.py:ReplayBuffer.add/sample`|直接实例化、存储和采样|候选补齐为固定容量，present标记与legal mask分离；终止next mask全false|
|`utils/lagged_network.py:LaggedNetworkCollection`|原生深拷贝与周期硬同步|每100次梯度更新同步，逐更新记录同步标记|
|`algorithm/optim.py:AdamOptimizerFactory`|原生Adam创建及Algorithm优化器路径|学习率0.0003；没有另写Q学习器|
|`utils/net/common.py:MLP`|编码器、优势头Q、价值头V均直接实例化原类|`CandidateDuelingQ`是本项目新增可变候选适配层；不是原Net类直接移植|
|`utils/net/common.py:Net.forward`的Dueling组合思想|原文件保留作依据，原Net并未直接实例化|将`Q-mean(Q)+V`适配为共享候选优势+present掩码均值、全局mean/max池化价值；补齐项不参与池化。该网络适配与上下层观测为新增代码，不能称为Tianshou原调度模型|
|SciPy `scipy_differentialevolution.py:differential_evolution`|直接运行下载文件原生函数|目标替换为真实全局Cmax，连续边界[0,1]，禁用polish，显式给24个初始个体|
|同文件`DifferentialEvolutionSolver._best1/_mutate/_accept_trial/__next__`|差分变异、交叉、选择和种群推进均原生|没有复制公式后重写另一套DE；回调仅归档，目标函数中无MAPPO|

## 论文方法、本项目实现和边界

|参考资料|实际依据|本项目采用|没有声称或引入|
|---|---|---|---|
|Hu等，人机3，PDF第8页4.2.1，DOI 10.1016/j.ress.2026.113506|用相同随机键编码与约束解码器比较DE/LSHADE及其他方法，报告多次独立运行makespan|连续向量映射到合法离散域，原EventEnv作为唯一执行语义；DE独立生成整单分厂、阶段排序、合法人机/站点候选及主动等待|未获得或提取作者MREO/DE原程序；本轮未实现LSHADE、MREO、疲劳、充电或运输；不能称为论文逐参数复现|
|Xiao等，人机4，PDF第23页5.3.3，DOI 10.3390/machines14101196|D3QN为RL对比方法，Dueling heads、经验回放、目标更新、可行性选择；匹配测试实例|原Tianshou Double+Dueling机制，合法掩码、同一实例银行下完整调度；实际上下层独立训练|原论文单厂动态并行站、17维观测、13动作、双目标含疲劳和10000回合与本问题不同；本轮64隐藏维、300/240回合是适配小实验，不宣称复现其数值结论；不采用其他算法非法动作替换方式|
|Zhang等，main4，题目/摘要及第4节，DOI 10.1016/j.swevo.2025.102086|分布式装配双资源调度中的DQN用于调节模因算法交叉/变异参数|只作为“DQN并不一定直接输出排程”的方法边界对照|本轮D3QN直接输出合法工厂/阶段候选，不是DQNMA；不额外开发该模因算法|
|P4-C01与当前B/C/H2工程|整单单厂、H/R/HR、DAG、原子联合资源、阶段释放、M14抽象组|直接复用不可变schema、可行域、工厂投影、EventEnv和独立checker|不增加真实工业数据要求，不回退到早期尚未实现的数学设想|

论文相关页已提取并渲染核对；原PDF及其全文未复制进本轮报告仓库。上述为对方法的简要归纳，详细模型以本地PDF为准。

## 四段随机键解码

`formal_benchmark/decoders/random_key_decoder.py:Layout/RandomKeyDecoder.decode`：

1. F段：每订单一个[0,1]键，按排序后的共同可行工厂集合分位映射。绝不将真实工厂ID作连续数值运算。
2. P段：每阶段一个优先级，仅在DAG与资源均合法的已选候选之间比较，先后关系不线性化。
3. A段：每阶段一个键，分厂后映射到该厂合法Alternative列表，联合确定站点、模式、工人、机器人和真实组合工时。整个个体中该候选固定，不能用另一策略替换。
4. W段：每工厂一组按决策序号索引的等待键；键>0.8且确有未来事件时主动WAIT，否则从当前可启动的已选候选中按P段启动；无已选候选可启动时推进真实事件。无未来事件且有可启动候选不能WAIT，不会无穷等待。

每步均取EventEnv当前版本token；START是零时间原子预约，允许在同一时刻多次START实现并行。半开区间、同刻先释放、H&R同步、实际完成才终止全由旧内核处理。相同键无额外随机噪声。固定候选尚不可用时等待是明确的解码语义，不是非法动作后改用贪心策略。编码可以表示14/16固定前缀案例，但不证明它覆盖全部可行排程。

## 许可证与既有复用

Tianshou MIT原文保留于`third_party/f0_sources/TIANSHOU_LICENSE`；SciPy BSD-3-Clause原文保留于`SCIPY_LICENSE.txt`，源码版权头保持不变。并未将第三方代码重新授权。本轮不复制FlexHRCA的GPLv3源代码；其Human/Robot、Productt前驱和具体人机工时表示仍经既有B/C模型继承，非源码移植。原GPL文件和未来实际复制时的许可边界继续按THIRD_PARTY_NOTICES处理。

FJSP-GNN-DRL既有Apache PPO/MLP路径保留不变，但D3QN/DE不调用该PPO或QualityMAPPO作为决策器。job_shop_lib本轮无源代码移植/运行调用。新适配代码与原第三方源码分目录，来源和改动可区分。

## 约束映射

|约束|复用路径|本轮验证|
|---|---|---|
|M01/M03/M15整单唯一同厂、无共享厂资源|feasible_factories_by_order、validate_assignment、project_factory及common.execute_assignment|上层mask/随机键工厂合法域；全局独立checker|
|M02/M04/M05阶段唯一合法组合、资格、组合工时|compile_alternatives和原Alternative|D3QN或A键只选显式候选；非法动作直接抛错|
|M06/M07 DAG、释放与时间界|EventEnv.get_legal_actions/step|并行汇合、非零释放、终止、固定前缀测试|
|M08—M13非抢占、人机站互斥、HR同步、阶段释放|EventEnv + 原资源日历|两算法共享资源反例，旧B/C完整回归保持|
|M14对象/冲突组|原日历+Coordinator范围检查|同组互斥测试；超出跨厂独立范围明确拒绝|
|M16/M17真实全局Cmax与目标|全记录最大完成时间+独立checker|DE每次真实评价；D3QN真实回报与最终Cmax|

独立checker检查最终记录，不是完整trace审计器或最优证明器。本轮没有扩大其验证范围声明。
