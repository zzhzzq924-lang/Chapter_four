# RP6源码审计（运行前冻结）

基线：ddd47e9c51bcd851bd7f2daec144ecc11929ccb6。本任务书分支只读，不作开发基线。
RP5同批受控A/B为107.0926/107.4352；与RP4不同测试集不可直接相减。
RP5报告真实文件为受控继续训练与独立测试报告.md、源码审计与特征定义.md、data_manifest.json、paired_diagnostics.json、test_runs.jsonl.gz和模型best.json。RP5报告目录没有README.md，运行说明位于工程根README.md。
RP3：同域12训练/6验证/9测试和58厂内库；RP4：固定分厂原MAPPO/跨站MAPPO/D3QN；RP5：同seed旧31维继续训练与40维零扩展。

|代码位置|函数|事实|
|---|---|---|
|lower/env.py:75|StationEnv.action_mask|站内合法START掩码；无未来事件且本轮未启动、后站无合法START时阻止无效PASS。|
|lower/env.py:160|StationEnv.step|按排序工作站依次提交同一个EventEnv；PASS本身不推进；零START整轮才调用真实事件推进。|
|lower/quality.py:36|QualityStationEnv.local_observation|原31维逐候选Actor输入，含相对工时、READY竞争估计。|
|lower/quality.py:97|QualityPolicy.evaluate|原31维Actor与同一工厂全局实体Critic。|
|lower/cross_warmstart.py:20|WarmStationEnv.local_observation|RP5原31维加阶段分组9维；本轮冻结。|
|lower/cross_warmstart.py:31|WarmPolicy.evaluate|40维Actor，Critic结构未变。|
|upper/ppo.py:63|PPO.update|gamma=1回合折扣回报、冻结old Critic V、active样本fixed_active_normalized、PPO裁剪与Adam；没有GAE。|
|upper/ppo.py:146|frozen_active_advantages|仅合法动作数>1样本标准化，其余0；不能称action-Q。|
|engine/event_env.py:133|EventEnv.get_legal_actions|根据当前资源日历/DAG/释放时间生成START和真正WAIT token。|
|engine/event_env.py:147|EventEnv.step|状态版本校验、原子资源预约；非法动作不改状态。|
|engine/event_env.py:172|EventEnv._advance|推进到下一真实事件、批量完成/释放。|
|engine/event_env.py:228|EventEnv.snapshot|包含状态、日历、事件、版本，供重放指纹。|
|validation/consistency.py:24|check_schedule|独立终局记录合法性校验。|
|formal_benchmark/decoders/d3qn_env.py:83|LowerEnv.step|D3QN全厂START/WAIT，真实时间增量奖励；PASS不等同于WAIT。|

奖励：MAPPO完整厂内终局 -Cmax/reward_scale，非终局0；D3QN每EventEnv物理动作给 -Δt/scale。两种scale按实例各自记录，原始reward不可直接比较。
原代码/模型/报告SHA已在frozen_manifest.json逐文件冻结；RP6不修改上述函数。
