# P4-C04-F2｜七算法完整链路修复与最终独立对比（Codex执行任务书）

状态：待实施。F1 的378条合法排程只能归档为七算法接口联调，不是完整公平的论文比较。**本轮只修复执行正确性、补齐上层学习与训练验证，不继续做新的下层MAPPO性能优化。**必须实际完成训练、独立测试、报告、PR。

## 0. 代码基线与正式算法
仓库：zzhzzq924-lang/Chapter_four；基线：PR #21，固定 SHA 97da07cb8565a65419b369340f0dcfdb12b1d9a8；新分支建议 fix/p4-c04-f2-complete-seven-upper-and-fair-eval，PR base 是 PR21 的 experiment/p4-c04-f1-seven-algorithms-formal-comparison，不是本任务书分支。不要合并main。
保持且仅有七算法：GA、DE、DQN、D3QN、PPO–IPPO、Discrete SAC、PPO–MAPPO。统一完整订单分厂、阶段合法顺序、工位和H/R/HR人机协作资源、订单释放与DAG，使用同一EventEnv、独立check_schedule和check_result、global Cmax。本文下层保持已冻结31维B0 QualityMAPPO，禁止回到RP8/RP9或改变其Actor/Critic/奖励。

## 1. 已从PR21源码查明的缺陷（全部必须实际修正）

- Chapter_four_scheduler/formal_benchmark/run_f1_seven_algorithms.py 的 _train_mappo 确实训练 H2上层权重，但 _evaluate_rl('PPO-MAPPO') 仍调用 _greedy_assignment 而不加载该权重。F1的117.130不是完整PPO–MAPPO性能。必须真实运行上层best策略+冻结B0下层完成整个系统。
- freeze_selection 在PPO-IPPO、Discrete SAC和PPO-MAPPO三个算法分支都使用 _find_b0 + _greedy_assignment + B0本地执行，因此三组验证逐实例结果完全相同；并且选优SHA指向complete.json而非真实best权重。必须让每种方法只用自己的上/下层权重，在真实验证集上周期选择初始/best/final（严格改善，平局选最早），记录权重SHA、真实分厂动作和Cmax。
- PPO-IPPO与Discrete SAC正式测试使用greedy分厂，无上层独立学习。IPPO应为反馈感知PPO上层+真正IPPO local-critic下层；SAC应为masked离散SAC上层+自己训练的SAC下层。上层部分订单分配的真实前缀反馈必须由本算法自己的冻结下层产生，不能借用MAPPO。注意IPPO当前共享Actor+局部Critic，应准确标记“参数共享IPPO”，不要虚称完全独立参数。
- _train_sac 当前只用next(iter(local_bank().values()))这一个厂内训练实例跑全部6000步。改为完整相同厂内训练bank，并保存实际覆盖、episode、物理START/WAIT与微决策数、梯度。单例训练的旧F1 SAC结果不得视为多实例泛化基线。
- DQN、D3QN与H2现有训练仅保留末模型，未按预注册验证检查点选best。所有RL算法必须在共同训练/验证名单下真正保存、按验证Cmax选best和final；DQN单Q与D3QN Double+Dueling不可混淆。训练预算与检查点选择锁定，不得为了获得本文优势调参。
- SAC实现里的 q2=deepcopy(q1) 配合相同更新公式，可能导致双Q长期完全相同；实际参数轨迹检查并独立初始化第二Critic，保证双Q真正不同。检查终止状态mask是否全false产生NaN，以及目标熵只按256容量而非实际合法动作数的问题。修复须在新测试前锁定，不根据测试排名调alpha。
- GA 505次解码含额外final复核，DE 504次，区别“搜索新候选次数”与“复核次数”，要统一预算解释；最终GA/DE对全新测试重新实际搜索，不能拿F1旧向量充数。
- F1绘图的 plot_error.json显示boxplot绘图失败；F2需成功输出可编辑SVG和PNG，不得吞异常。
- 微决策数不等同于物理步数（PASS不一定使EventEnv时间推进），分别审计真实EventEnv START/WAIT/推进、工作站微决策与PASS、上层订单分配决策、PPO/Q/SAC更新次数。
- F1的test_bank(True)可以显式绕开模型冻结门禁。F2须真正限制正式独立测试：全部模型完成训练、验证best和SHA冻结后才允许读取并调度；新测试结果绝对不能反向用于继续模型选优。
- F1训练回执中一些文件路径是Windows绝对路径。F2必须使用Git仓库内相对路径、SHA核查，干净克隆可复现。

## 2. 一次性冻结的数据、训练与最终测试协议

- F1原18测试实例已看过，**只可作为历史回归诊断，绝不能用于F2正式新测试**。与RP2–RP9、F1所有历史已接触实例做内容digest去重。
- 修复之前冻结共同训练12实例、验证6实例及新的18个多工厂完整测试实例（建议生成seed 20268500–20268517；冲突按事前固定递增去重规则处理），全部原始实例、SHA、测试分层、算法/训练参数留档。新测试Cmax在所有模型best SHA冻结前必须不可访问。
- 全部算法三种子20268411、20268412、20268413；下层真实EventEnv物理操作预算参考6000，上层240完整分配反馈episode，更新/episode/总推断成本应分别记录。冻结B0下层历史训练成本单列，不能装作本轮从头训练。若新训练与旧权重起点不同，透明报告。
- H2上层与IPPO上层均用PPO但不同各自下层真实反馈；SAC上下层分别使用真正的SAC模型。DQN/D3QN独立上下层训练。对于GA/DE，本次完整新测试每实例每种子真正从零搜索，统一共同RandomKeyDecoder并尽量504次实际新候选评价，额外复核须另计。
- 先验证best+checkpoint冻结，再开启一次性正式测试：7算法×3seed×18实例=378条完整排程；GA/DE每条需实际真实搜索，所有排程通过EventEnv与独立check_schedule/check_result。失败/超时/不完成不能靠greedy静默回退或删去。
- 按实例聚类Bootstrap比较差值，报主表平均/标准差/中位/各seed/各规模、训练与在线推断秒、GA/DE完整离线搜索秒、收敛SVG/PNG、原始JSONL/CSV和每实例完整stage排程。F1数据不能与F2不同测试批次直接算提升比例。

## 3. 新增代码与运行接口

推荐正确工程包根 Chapter_four_scheduler：
formal_benchmark/f2_data.py、f2_train.py、f2_adapters.py、f2_evaluate.py、f2_report.py、run_f2_correct_seven.py；tests/test_f2_complete_seven.py；reports/P4_C04_F2_FINAL_SEVEN 下冻结protocol、source_audit、training/validation/test目录、训练/测试raw logs、完整调度、compare csv、SVG/PNG、pytest与sha_manifest、正式学位论文报告。

单命令应支持 --prepare、--preflight、--smoke、--train-all、--freeze-selection、--evaluate-all、--report，能从断点恢复但不能重复计算已完成记录，不允许覆盖F1归档。

### 必须加入的防虚假通过测试
1. 在上层Actor输出与greedy不同的受控实例上，证明PPO–MAPPO、IPPO、SAC都真正使用自己训练的上层，完整分厂与合法资源调度由其生成。不能仅从一次测试恰好与greedy相同认定失败，应检查模型调用与动作日志。
2. IPPO上层反馈每次调用IPPO下层，SAC上层反馈每次调用SAC下层，PPO–MAPPO调用指定seed B0下层；所有实际SHA对应。
3. 三方法验证不再由同一B0代理替代，验证保存真正模型best SHA，测试不读取验证使用的B0模拟记录。
4. SAC双Q在更新后真正不相同、target与合法掩码、terminal安全、alpha更新数值均有限；SAC训练覆盖多厂内实例。
5. 所有7算法实例和分厂合法，阶段资源不重叠，global Cmax从完成阶段重新计算一致；不允许fallback。
6. 新测试未开封时拒绝真实评分，所有新旧实例严格去重。
7. 现有全部回归+F2新增测试确实运行通过；不能把旧379 passed写成新结果。

## 4. Codex必须实际执行（无需中途再次询问）

从PR21 SHA建F2独立分支 → 审计及修复上述所有已证实问题 → 生成并事前冻结独立实例/训练/选优协议 → 七算法全部完整训练/真实验证best（GA/DE冻结参数） → 七算法同一全新18例、3seed、真实378条完整系统调度（GA/DE每例从零搜索） → 独立一致性校验 → 论文正式主表、计算时间与收敛SVG/PNG、完整raw logs、SHA/pytest → 提交独立PR（base PR21分支，不合并main）。

最终回复用户：修复问题清单、七算法每个是否真具备独立上/下层链路、模型best SHA、七算法均值及完整3seed×18结果、合法率、真实训练/搜索/在线推断秒、测试完成数、GitHub PR/commit/报告路径。若有真实blocker必须列明未完成事项，不得宣称公平正式比较已完成。

**判定目标不是让PPO–MAPPO变成第一名，而是获得一张科学上可信且能写入硕士论文的七算法完整系统对比表。**
