# P4-C04-F3：DAG特征修正、资源释放前瞻、候选分厂试排与GA验证
状态：待Codex实际开发执行。此次仅改本文PPO–MAPPO，外部正式对照仅GA。保留F2所有结果，不重复七算法。
仓库 zzhzzq924-lang/Chapter_four；代码基线 PR #22 SHA 6120ebe112d400b67d02fa3cde141f199cb85fc0。新分支 experiment/p4-c04-f3-release-lookahead-ga-validation；PR base为PR22实际head分支（先通过GitHub核实），不合并main。本任务书分支仅用于阅读。

## 1. 目标、边界与源头证据
源头为《第四章P4-C01 数学模型定义与约束溯源》5.1、6.1、6.3：阶段级资源释放、人机同步、待分配订单候选工厂试排、HR启动延迟前瞻。M01–M17核心可行域、目标global Cmax保持不变；不改EventEnv、物理约束、工时、资源配置、B0固定工作站微决策协议、原终局奖励及gamma=1。新增特征是决策信息而非硬约束；不掩掉合法但评分低的动作，不强制主动等待，不恢复RP8仲裁或RP9奖励。
实际源码证据：
- lower/quality.py L50–55：successors+同订单其余阶段，并非真正传递后继；重复统计直接后继且包含非后继。
- lower/quality.py 的31维局部Actor没有HR候选动作前后预计启动延迟。
- formal_benchmark/decoders/d3qn_env.py UpperEnv L117–148：先选工厂再试排；formal_benchmark/f2_adapters.py system实际使用该UpperEnv；不是只改upper/h2.py就会生效。
- lower/cross_stage_features.py RP5计算当前ready候选冲突比例，不是本轮的HR未来时刻预测；禁止仅重新启用RP5的40维模型。
- F2完整链已跑通，复用formal_benchmark/f2_data.py、f2_train.py、f2_adapters.py、f2_evaluate.py、common.py、lower/variable.py的真实执行、校验与训练接口，不覆盖这些历史模块和结果。

## 2. 先做零训练根因诊断（开发/已见数据，仅一次）
为了节时，直接使用F2已见正式测试中的6个固定诊断实例：按订单4–5/6/7–8三档各取ID排序最前2例；使用三个已冻结seed的PPO–MAPPO、D3QN和已归档GA方案（GA只取其合法分厂，同实例同seed）。必要时按归档SHA重放原策略，实际执行：
A=原PPO分厂+原MAPPO下层；B=D3QN分厂+原MAPPO；C=原PPO分厂+D3QN下层；D=D3QN原分厂+D3QN下层；E=GA分厂+原MAPPO。
固定完整分厂向量后再执行下层，不能将另一个上层在线接到不同下层导致反馈混杂。D3QN仅用于内部诊断，禁止重新训练或加入正式主表。GA分厂直接从上述F2同实例同seed归档取出，不额外运行GA搜索；A/D优先复核归档再复用，B/C/E真实重放。六个旧测试实例只做根因诊断，不进入任何预训练、RL训练、模型选择或F3独立测试。
报告逐例/seed Cmax、分厂差异、瓶颈厂、同分厂下层差值、两种上层的交互效应。已见实例结果不作独立泛化结论。额外利用已有CP-SAT接口（若存在）在2–3个极小算例做M01–M17可行性和目标值一致性审计；若无现成接口，仅做手算与独立验证器，不重造大型求解器或阻断F3；报告限制。
不根据诊断结果临时选择多个架构或测试种子。

## 3. 修改一：修正DAG后继负载
新建 lower/f3_release_features.py 与 lower/f3_release_policy.py，继承QualityStationEnv/QualityMAPPO的工作站微决策与中央Critic，旧quality.py及checkpoint不改。
- 静态构造真正DAG邻接表、拓扑顺序、每阶段传递后继集合Desc(v)，set去重；只使用当前投影厂的合法组合工时。将原QUALITY_LOCAL_FEATURES中successor_load这一列替换为 sum_{u in Desc(v), status != COMPLETED} remaining_min(u)/reward_scale，未启动取合法最短工时，运行中取剩余时长。不得把任意同订单节点算入；不要把关键路径长度与总负载混称。
- 单测链A(3)->B(5)->C(4)：9,4,0；旧值14,8,3；菱形汇合去重、独立分支、无后继、已完成状态、不同厂候选组合。保持其余31列定义与资源掩码不变，明确新feature_version及schema。

## 4. 修改二：下层HR资源释放前瞻
仅采用一个固定方案：31维（修正一列）+5维显式时间前瞻=36维局部Actor；中央MaskedEntityCritic结构、32 hidden、PPO损失和奖励保留。
- 对当前物理状态，以拓扑顺序计算未启动阶段的乐观工艺就绪时间Rtech：max(now,订单释放,各前驱预计完成)，已完成/正在运行用真实完成记录，未启动的预计完成用Rtech+该厂最短合法工时。该预测忽略未来资源争用，不是最优调度。
- 对尚未启动且存在HR合法组合的未来联合阶段v，计算 tau_before(v)=min_{q属于该阶段HR组合} max(Rtech_v,A_worker,A_robot,A_station,所有object/fixture的A)。A为当前实际资源预计空闲时刻，空闲取now，使用engine.calendars.required_resources保证资源集合一致。采用未启动HR目标集合；排除当前候选a自身阶段。
- 对每个当前合法START a，构造只读虚拟状态：将a所需worker/robot/station/object占用到now+p_a，a的预计完成改为该实际候选工时，重新计算受影响DAG后继预测与tau_after；delta=max(0,tau_after-tau_before)。额外记录固定Rtech时仅资源占用造成的delta_resource，避免将慢加工引起的工艺延迟误称为纯资源冲突。只比较同一物理状态；不调用真实env.step，不改变版本、日历、随机状态或候选掩码。
- 5个新增特征：max_delta/scale；mean_delta/scale（分母为剩余目标HR数量）；delta>0目标比例；当前最早预计HR启动距now的时间/scale；距下一真实事件的时间/scale。后两项为各候选共享上下文，PASS的前三项为0（表示未新占用，不代表等待必优）；无目标/无下一事件时为0并记录诊断，非法/padding行不参与策略。注意PASS只是本站暂不启动，不等同于全厂WAIT；原安全mask保持。
- 静态拓扑和合法候选资源缓存；动态预测按state_version、station、round相关输入失效，严禁缓存过期；特征必须有限。记录特征计算耗时、实际delta分布、PASS/START行为、HR延迟与真实Cmax。对文档5.1手算：R占用至4，B占H至7，A联合阶段最早由4延至7，delta=3；两个合法完整调度Cmax=16/14。新增对象占用测试、替代人机组合能避开冲突的测试、非HR实例零风险、已完成HR不计、多个后继、无未来事件、单/双工位和WAIT死锁测试。
- 以版本化新模型和memory pack实现36+E+1+C；复用VariableMemory.padded()非变异变长补齐。Actor/critic保存加载严格检查feature名/版本/维度/SHA。禁止用旧31维权重直接加载或原地覆盖B0。
- warm start：从F2选择清单对应seed的B0读取原Actor/critic。按特征名复制旧Actor第一层未改变的30列及其余层，修正successor_load列、新5列权重置零；critic结构一致可继承，重新初始化优化器。由于旧后继列置零，不能声称初始策略等价B0。保存初始SHA并实际训练，不能只做zero扩展。

## 5. 修改三：上层候选分厂真实试排反馈
新增 upper/f3_trial_env.py、upper/f3_trial_policy.py，实际接到F3完整system入口；不修改旧F2 UpperEnv。
- 对尚未分配的当前订单o，在上层Actor动作之前，针对每个合法工厂f，将o加入其既有订单集合，使用本seed冻结的新下层MAPPO真实执行该厂投影实例；未改变的厂直接复用当前prefix已有合法结果。所有试排保持其他已承诺订单归属不变，不包含尚未选择的未来订单。计算 C_f_after、delta_f=C_f_after-C_f_before、C_global_after=max(C_f_after,其他厂原Cmax)、delta_global=C_global_after-C_global_before，以及试排HR工艺就绪等待总量（沿用evaluation/metrics.py定义，非纯人机等待）。
- 保留原H2 30维候选信息（原23静态+6反馈+present），增加5个真实试排特征（上述五项用原全系统time_upper_bound归一化，delta允许负值；candidate present标识保持最后一列）。Actor与集中池化Critic相应35维；不得使padding或非法工厂参与动作。新版本和checkpoint从头初始化，再做预训练，不能直接加载旧H2。
- 试排由同一冻结下层、sample=False、真实EventEnv+独立checker完成。缓存键至少含原instance内容SHA、factory_id、订单集合、下层SHA、推断模式；缓存只在当前完整实例/相同权重有效。不能用前缀局部编号造成跨实例碰撞。仅被选工厂的候选结果提交，其他厂已合法排程不变，最终独立核验完整原instance的分厂、Cmax和所有资源区间；必要时末解独立重放。缓存或复用不改变调度语义，保存试排次数、cache hits、实际执行次数和完整计时。
- 仍是PPO选择工厂，不是测试时直接选最小试排Cmax。单测用受控实例证明同一前缀不同候选工厂反馈不同、非法工厂不试排、候选试排不污染已提交状态、全局max计算、Actor确实读取新特征、每seed实际下层SHA一致。保持原终局奖励与gamma；不引入额外规则代替学习策略。

## 6. 完整预训练与RL训练（不得省略）
协议事前冻结：使用F2归档同域58个local_train、12完整train、6 validation，真实内容SHA；三个模型seed 20268411/412/413。预训练标签、训练、验证和新测试严格隔离。所有预训练与RL阶段都实际运行，固定一次预算，无性能驱动二次调参。

### 6.1 下层预训练
- 用现有GA + RandomKeyDecoder在58个训练厂内实例各搜索一次，固定teacher seed，population=24、generations=5（144次新候选+1末解复核），共8352次新候选评价，teacher只在训练域。可以共用这份冻结GA轨迹数据供三seed预训练，不拿新测试GA结果当标签。记录搜索成本和最优完整排程。
- 将GA排程投影为原固定站序START/PASS专家轨迹：在真实F3 StationEnv同一时刻依次启动专家规定的合法stage/alternative；本站无专家启动则合法PASS，真实event推进，逐项重放时间、资源组、阶段覆盖、Cmax。对同一时刻多个独立启动允许等价合法顺序，最终必须匹配专家完整排程；不能用非法动作或强行推进来追教师。记录所有不可表示的teacher，单独归档原因并排除这些轨迹的监督标签，不冒称全量可表示；如果覆盖低于80%或存在无有效标签的训练子域，先审计重放接口，仍使用所有58训练实例开展真实RL，报告预训练覆盖限制。禁止默默把GA原始索引当作本站动作索引。
- 对合法专家状态使用mask交叉熵（如多个等价教师动作，可用目标集合概率和的负log）预训练Actor，固定8 epochs、Adam lr=3e-4、batch128；对同一真实完整轨迹的原终局return预训练现有Critic（MSE），分别记录loss、实际参数变化、合法率和未见验证Cmax。保存warmstart、BC best/final、优化器与数据SHA；预训练best按完整验证Cmax严格最小，平局选早，至少初始、epoch4、epoch8检查。BC不算作PPO on-policy样本。
- 将BC最佳权重同步到policy_old，重新初始化PPO优化器，真正进行每seed 6000个EventEnv真实START+WAIT物理操作的MAPPO训练（完整episode结束后停止）；每200物理步episode边界update，每1500验证；保存pretrain初始、RL initial/best/final，验证使用F2六实例固定round_robin分厂，与B0同分厂真实比较。用VariableMemory.padded保持合法变长。分别统计PASS/微决策/真实物理步、实际更新数、梯度、训练与验证秒。不可把历史B0权重直接叫新训练完成。

### 6.2 上层预训练与PPO
- 每seed先冻结自己新下层best SHA。使用12个完整训练实例生成真实候选试排教师数据：每实例4个prefix rollout（1个按候选试排global Cmax最小的确定性teacher+3个固定seed合法随机prefix），每个状态对所有可行候选厂计算实际试排反馈，最小C_global_after的工厂集合为监督目标（平局保留多标签）。该teacher仅是训练用一步启发式，不是全局最优标签，也不是正式外部比较算法。
- 上层Actor用合法mask目标集合交叉熵，8 epochs、lr3e-4、batch64；Critic只用教师实际完整episode return作为MSE目标，不伪造动作Q。固定验证规则选BC best；同步policy_old并新建PPO优化器，训练每seed240个真实完整分厂episode（沿用原PPO lr、gamma、clip、entropy、4 epochs），每12 episode PPO更新、每60 episode独立验证。记录initial/best/final、真实参数更新、原始global Cmax、各seed下层SHA、试排次数/耗时。
- 验证best严格按六验证实例原始平均global Cmax最小、同分最早，包括初始；新特征不能根据验证成绩再筛选多个结构。若最佳为初始/预训练权重，照实保留并说明RL后续未提升，不能虚称最终权重一定更优。
- 所有阶段完整跑完，即使某个中间结果较差也不省略后续正式测试。内部诊断保留旧F2已见实例的A–E，另用相同六个验证实例比较原F2完整模型和新方案；不得将此多次接触的验证成绩称作独立泛化。多个机制一起改变，只能评价整体效果，不能因果归因给某一特征。

## 7. 仅两算法最终独立验证：PPO–MAPPO-F3 vs GA
- 正式测试12个全新完整多工厂实例，三个seed，2×12×3=72条完整排程。12是节时的小规模独立验证，非替代F2七算法最终表。用F2同一_recipe生成规则、原资源/工时/释放/对象定义（不为本文算法改变工位配置）；4–5订单、6订单、7–8订单各4例，各规模均衡2/3工厂。事前固定按recipe索引确定性枚举挑满足规模配额的首批配置，种子20268600起逐个生成，与RP2–RP9、F1/F2、训练/验证及已隔离pilot内容digest去重；不能根据Cmax选实例。冻结全新protocol、SHA，训练前封存，全部模型best冻结后才允许实际评测。
- GA独立测试每例每seed从零真实搜索：原population24、generations20、mutation_rate.15、原RandomKeyDecoder，504次新候选评价+1末解复核；36次搜索=18144次新候选评价+36次复核。GA训练教师预算不能算进GA正式搜索，但要计入本文预训练离线成本。
- PPO–MAPPO-F3真实加载各seed新lower_best+upper_best，不使用F2旧模型、teacher或贪心分厂替代，不挑模型seed或多采样测试轨迹。计时必须包含所有在线候选试排、特征计算、真实执行、末解复核/独立check等；计时口径与GA端一致，另列细分，不直接宣称保持2.282秒或相同算力。
- 双方法所有排程由EventEnv+独立check_schedule/check_result验证，每个阶段恰一次、同厂、DAG、HR同步、四类资源互斥和Cmax一致，错误无fallback。全72条实际执行完成才可标记COMPLETED。报告三seed、逐例、平均Cmax/std、各规模、与GA配对差值/相对gap、按12独立实例聚类bootstrap95%CI、合法率、在线时间、GA搜索时间、预训练/下层RL/上层RL/验证成本、HR等待与资源释放相关诊断。不得把F2和F3不同测试集直接算提升。若需检验新旧整体差距，在相同F2验证实例上报告配对开发诊断而不把B0作为第三个正式对照。
- 不硬性要求胜过GA；如仍落后，保留结果与实际差距，重点判断是否减少源头错误和改善调度，在新数据上结果真实。一次完成后停止新增算法试错，用户再决定后续论文。若测试门禁/数据/代码出现工程错误，隔离失败批次，不在已揭示holdout上调参。

## 8. 文件与可执行入口
在Chapter_four_scheduler正确工程根下新增：
lower/f3_release_features.py、lower/f3_release_policy.py；upper/f3_trial_env.py、upper/f3_trial_policy.py；formal_benchmark/f3_data.py、f3_diagnose.py、f3_pretrain.py、f3_train.py、f3_evaluate.py、f3_report.py、run_f3_release_ga.py；tests/test_f3_release_ga.py；reports/P4_C04_F3_RELEASE_GA/。
独立CLI至少支持 --prepare --diagnose --smoke --build-teacher --pretrain-lower --train-lower --pretrain-upper --train-upper --freeze-selection --evaluate --report 和 --all；真正可断点恢复，核对输入输出SHA、避免重复记录、不覆盖旧结果，不能只是空框架。
预检需从干净worktree确认可运行路径，复用F2已有B0归档相对路径和SHA；旧Windows反斜杠路径/根目录问题如仍存在报告具体阻断，不破坏历史。
完整归档：protocol.json、source_audit.md、root_cause_diagnostics.csv、teacher manifest/真实轨迹和覆盖率、各seed initial/pretrain/best/final权重与日志、PPO梯度及更新、选择记录、完整72条结果、paired_gap.csv、timing.csv、hr_diagnostics.csv、合法率、失败记录、可编辑SVG/PNG、pytest.txt、sha_manifest、README命令、F3正式报告。
全量回归（F2曾398 passed，本次必须亲自运行）+新增DAG/HR/试排/模型兼容/teacher重放/训练参数实际更新/封存/完整真实执行单测。实际单测、训练、验证和正式测试后提交独立PR并给出commit、报告、各阶段实际完成数量、两算法Cmax与时间、合法率及限制。**本任务一次完成诊断、修改、预训练、正式训练、GA对照和归档，不需要中途向用户询问，不准编造已完成。**
