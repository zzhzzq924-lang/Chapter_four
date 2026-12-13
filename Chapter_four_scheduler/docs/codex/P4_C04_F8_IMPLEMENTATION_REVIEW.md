# P4-C04-F8-RP2：ChatGPT 直接源码修复及待验收说明

## 范围和状态

基于 PR #30 的 669bdff9be7df05bcd08550b4e79f03c0691a8ec，独立分支 fix/p4-c04-f8-rp2-chatgpt。不是仅提交任务书：已直接修改 F8 Python 源码、配置和测试。F7 及历史实验文件不修改，不合并。仅代码阶段，未运行正式数据生成、Critic/BC/RL 训练、专家采集、测试集评测。**本次新增和修改的测试尚未在完整本地工程运行；PR #30 的16项通过是旧版本的记录，不是本分支通过证明。**

## 修改清单

|文件|修复|
|---|---|
|formal_benchmark/f8_data.py|单站不要求跨站竞争；跨站资源竞争要求不同订单；全部工作站有合法候选、H/R/HR覆盖；实际180个9格配额、实际异步释放和HR条件检查；有限候选预算；优先尝试符合条件的旧训练投影，每个来源最多使用一次，必要时独立生成；真实EventEnv可行性重放及竞争决策状态统计；冻结清单与SHA复核。|
|formal_benchmark/f8_critic_pretrain.py|采集完整真实轨迹字典、按批变长padding；RTG校验、独立Critic Adam、Actor冻结；0/5/10验证MSE、严格最优、真实恢复最优权重；独立恢复记录、RNG、数据摘要；已存在最优文件验证后不覆盖。|
|formal_benchmark/f8_experts.py|最后一次非ECF动作不进入BC；真实ECF后缀标签必须等于执行动作；真实终局回报、去重、冲突拒绝、分支不足记录、冻结下层；有效多合法动作状态必须超过F7的364。|
|formal_benchmark/f8_train.py|沿用F7实际训练逻辑，约200真实物理步更新、1500步验证、18000步预算和完整回合、0步及最终参与选优；只加载已完成Critic校准，不重复采集；实际联合Adam lr=.0002；10轮BC仅使用冻结专家数据，保持原NLL+.5 MSE，无额外熵；600上层回合、12回合更新、60回合验证；独立阶段恢复、模型摘要与严格历史最优。|
|formal_benchmark/f8_pipeline.py|冻结数据和源码协议、核对RP4/F4权重；按种子隔离critic/lower/experts/upper/bc与upper/rl；使用12个验证父实例原固定分厂并合并全部工厂Cmax；阶段receipt与模型/专家归档SHA校验。|
|formal_benchmark/f8_evaluate.py|两种子完成选优后才开放原测试集；126条历史排程从F6归档核验复用，36条F8新排程；162条案例SHA、真实Cmax、18实例均值/标准差、逐种子和逐实例、规模、胜平负、HR等待、资源利用率、计时来源、收敛图和报告。|
|formal_benchmark/run_f8_training_refinement.py|无授权时拒绝正式阶段；--plan无文件副作用；显式授权后真正分派阶段；默认两个种子，评测/报告必须两个种子；限定独立F8结果目录。|
|configs/f8_training_refinement.json|冻结原预算和F8新参数。|
|tests/test_f8_end_to_end.py|少量独立fixture贯通真实小配额生成、禁止投影、Critic轨迹及校准、MAPPO更新、真实专家、BC中断恢复、上层PPO及排程核验、两种子入口分派。|

## 设计选择与验收边界

1. 单站45、双站108、三站27，原9格配额不变。双站1–2订单格使用2订单，以满足不同订单的资源竞争要求；单站该格同时包含1与2订单。生成方案按格计划约92个异步释放（至少90），多站结构性HR竞争最少108。实际正式数据分布及候选可行性需后续授权生成后核验，不能把计划说成实际完成。
2. 从F7冻结历史清单读取、逐文件校验；历史非训练输入及F7验证父/单厂投影作为禁止输入。枚举每个合法工厂最多6订单的所有非空子集，6为F8训练规模上限，较大子集不可能与F8候选匹配；不声称一般图同构去重，也不声称已正式构造禁止集。若本地缺历史文件或哈希不匹配，必须停止并补齐真实源数据。
3. 保持F7 36/35维特征、事件环境、GAE、奖励函数和数学约束，未修改历史模块。F8不使用退化F7 Actor作为起点。Critic使用RP4 Actor校准，上层继承F4 Actor。
4. 已写代码并进行了GitHub内容复核，但没有在ChatGPT侧完整运行Python测试。新测试可能暴露尚未发现的实际运行问题，因此必须先进行本地测试验收，不得将本分支直接标记为训练READY。

## 本地代码验收命令（仅轻量测试，不启动正式阶段）

在完整工程 Chapter_four_scheduler 根目录执行：

```text
python -m compileall -q formal_benchmark/f8_config.py formal_benchmark/f8_data.py formal_benchmark/f8_critic_pretrain.py formal_benchmark/f8_experts.py formal_benchmark/f8_train.py formal_benchmark/f8_pipeline.py formal_benchmark/f8_evaluate.py formal_benchmark/run_f8_training_refinement.py
python -m pytest tests/test_f8_data_plan.py tests/test_f8_critic_pretrain.py tests/test_f8_experts.py tests/test_f8_resume.py tests/test_f8_phase_gate.py tests/test_f8_end_to_end.py -q
python -m formal_benchmark.run_f8_training_refinement --plan
```

当前不使用 --authorize-formal-run，不运行正式数据生成或任何训练/评测。若测试失败，返回真实完整错误日志、失败测试名、堆栈和版本；不得跳过、缩减断言或冒充通过。用户另行确认后再启动正式阶段。保持原PR #30及F7完整历史。
