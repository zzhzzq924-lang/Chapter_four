# F8-RP3正式训练数据质量验收报告

基准Commit：`2c3d12a6d4755c87ddb621507df554280ead9a82`。正式生成并保存180个JSON，逐个重读和EventEnv回放通过。
本任务只生成、验收训练数据；未采集专家轨迹，未进行Critic/BC/RL训练或测试集评测。

## 实际配额与释放

|工作站|1–2订单|3–4订单|5–6订单|合计|
|---|---:|---:|---:|---:|
|1|18|27|0|45|
|2|18|63|27|108|
|3|0|18|9|27|

实际精确订单数量分布：`{"1": 9, "2": 27, "3": 53, "4": 55, "5": 17, "6": 19}`。
异步117例，与计划117一致；同步63例。全部135个多站实例具有跨订单共享资源竞争；HR跨站竞争135例（要求至少108）。
实际释放时间从订单字段重算，不依据manifest的预期标记。

## 实际因素分布与覆盖

|因素|实际边际分布|
|---|---|
|stations|{"1": 45, "2": 108, "3": 27}|
|orders|{"1": 9, "2": 27, "3": 53, "4": 55, "5": 17, "6": 19}|
|topology|{"\"chain\"": 60, "\"fork_join\"": 60, "\"random\"": 60}|
|qualification|{"0.72": 45, "0.76": 45, "0.8": 45, "0.84": 45}|
|conflict|{"0.18": 45, "0.22": 45, "0.26": 45, "0.3": 45}|
|workers|{"1": 66, "2": 65, "3": 42, "4": 7}|
|robots|{"1": 66, "2": 64, "3": 43, "4": 7}|
|asynchronous|{"false": 63, "true": 117}|
|stages|{"4": 60, "5": 60, "6": 60}|

9个因素边际、36对交叉频数及缺失组合已逐项与冻结参数计划比较，45/45项完全一致。
原始统计见actual_factor_coverage.json；coverage_comparison.json/CSV逐项记录比较结果。
参数值从已保存实例的资源、订单、释放及生成元数据重读，另核对每个实例的因素、种子与冻结槽位完全一致。
拓扑采用原生成器的命名配方；并未根据最终Cmax重新标注或筛选拓扑。

## 尝试、拒绝和困难组合

总尝试180次，总拒绝0次，最大尝试1次；超500次槽位0个，异常0个。
180个槽位都在原计划种子第一次尝试成功。拒绝原因清单为空；不能据此虚构拒绝原因。

|困难条件|实际实例数|拒绝数|最大尝试|
|---|---:|---:|---:|
|three_stations|27|0|1|
|lowest_qualification|45|0|1|
|one_worker_and_one_robot|24|0|1|
|five_six_orders|36|0|1|
|combined_hard|0|0|0|

各因素、全部两两组合及实际9因素组合的尝试/拒绝分布分别记录于factor_attempt_distribution.csv、pair_attempt_distribution.csv、combination_attempt_distribution.csv，明确列出零拒绝。
特别注意：combined_hard（同时三站、资格0.72、至少一类资源仅1个、5–6订单）实际样本为0，不能对该交集推断可行性或拒绝率。本轮保持冻结参数槽位，不为增加该交集覆盖而修改计划。
未出现困难组合大量拒绝。原因分析限于源码事实：B阶段生成器保留H1/R1锚点可达全部工作站，并保证其配对资格；概率主要影响其他资源的可达性和配对，因此低资格概率并不自动意味着实例不可行。
静态跨站候选竞争与真实回放中的竞争决策状态分别记录于逐实例元数据。零拒绝不证明资源竞争弱或算法容易优化，也不证明未来其他种子均一次成功。

## 合法性、隔离和来源SHA

180/180实际EventEnv排程和独立一致性检查通过；检查结果见legality_results.json。
180个语义哈希各不相同，并与重新枚举的80273个历史禁止语义比较，无重合。
隔离从冻结历史验证/测试实例及所有可匹配训练规模的合法非空订单子集投影重新计算，未读取测试Cmax决定生成参数。
check_training_source()通过；最终manifest SHA256：`515a2afbeabcb5e0d5fa16e1a126583290a228a21fd70f3b024c7b1a3d982afe`。
生成前后6341个受保护源码/F7/F8历史文件的SHA完全一致。
逐实例文件SHA与语义哈希见per_instance_metadata.csv；发布凭证见published.json；来源SHA见data_manifest.json及audit/manifest_pin.json。

## 耗时与复现

生成接口实际耗时168.229秒；额外审计耗时180.575秒。
生成耗时包含历史隔离枚举、参数规划、真实实例生成、落盘校验和原子发布。

```powershell
.venv-u1/Scripts/python.exe -u -m diagnostics.run_f8_rp3_formal_data --generate
.venv-u1/Scripts/python.exe -u -m diagnostics.run_f8_rp3_formal_data --audit
.venv-u1/Scripts/python.exe -m diagnostics.run_f8_rp3_formal_data --report
```

已有正式目录时生成接口明确拒绝覆盖。后续训练须使用独立入口及已冻结manifest SHA；本任务完成后停止等待审查。
