# PR #33：RP3原子发布、困难fixture与数据接入检查

开发基准：`aa45df1da654396fef9e11a510c4224d15fe5c1c`。
本轮仅修改RP3数据工程代码、测试及说明文档，更新原PR #33。

## 1. 数据集发布事务

`prepare_data()`先检查授权与独立目标目录，再读取原有冻结历史清单并构建隔离账本。
参数规划算法、配置文件和随机种子保持原样。

新增 `_atomic_publish()` 在目标目录的同一个父目录下通过`TemporaryDirectory`创建唯一暂存目录。
`_populate_data()`仅在该目录写实例及manifest；`_validate_data()`对全部落盘文件重读、
校验九格、释放比例、覆盖记录、路径清单、SHA、语义去重、历史投影隔离、实际资源竞争及EventEnv合法性。
完成后才生成`published.json`收据（绑定manifest与隔离清单SHA），最后通过一次目录rename发布。
正式目录出现时，数据已经完整校验；生成、验证、rename异常均清理本次暂存目录。
已有正式目录拒绝覆盖。失败后可对同一路径重试；不删除已有数据集。
进程被强制杀死时可能残留唯一命名的暂存目录，但不会占用正式目录名或阻止重新生成。
本实现保证同文件系统目录发布的原子可见性，不宣称提供断电持久性事务。

原生产验收阈值仍为九格180例、至少90异步、135跨订单跨站共享竞争、至少108个HR跨站竞争。
单槽位仍要求所有多站实例具有HR跨站竞争，未放松筛选条件。
发布前重新核对F7父实例manifest与历史inventory SHA，发现生成期间来源变更即停止发布。

## 2. 小范围困难组合

仅在临时fixture中生成以下3个配置，各4阶段/订单，默认最多40次筛选：

|工作站|订单|资格概率|冲突概率|工人|机器人|拓扑|释放|
|---|---|---|---|---|---|---|---|
|3|5|0.72|0.18|1|1|chain|同步|
|3|6|0.72|0.18|1|2|fork_join|异步|
|3|6|0.72|0.18|2|1|random|异步|

逐个检查真实合法候选、HR跨站资源竞争、共享资源、JSON重读和真实EventEnv回放。
另将第一个实例的语义加入禁止集合，验证筛选会拒绝该实例、改变生成种子而保持槽位因素不变，
重复两次取得一致结果。注入3次候选生成错误，检查尝试次数有界、错误原因完整保留且不会提高资格概率。
这只能说明所测小样本路径可靠，不代表所有正式180个槽位均已成功生成。

## 3. 后续训练数据入口

新增公开API：

```python
manifest = check_training_source(
    explicit_rp3_data_directory,
    expected_manifest_sha=training_protocol["rp3_manifest_sha"],
)
```

独立正式训练入口必须显式传入RP3目录和在训练协议中冻结的manifest SHA；没有原F8默认回退路径。
先校验目录名、发布完成标记、RP3版本与用途、固定manifest SHA、隔离清单SHA、配置及历史来源SHA；
再执行同一`_validate_data()`完整验收，之后才能读取实例开展训练。
原F8目录、改名但版本错误的数据、缺少发布标记、未提供或错误的固定SHA、配置/隔离/历史SHA变化均拒绝。
当前只实现来源检查，不接通或启动训练。

来源身份检查的正向测试使用少量人工元数据fixture；完整公开入口仍会以九格配额拒绝空fixture，
没有为测试新增生产配额豁免。函数分派测试通过spy检查身份通过后必须进入完整验收。
原子事务测试使用少量真实实例回放验证，并分别注入构建、校验和发布错误；
公开`prepare_data`编排另在注入候选失败时检查无半成品目标目录。

## 4. 验证记录

- 新工程专项20项：`20 passed in 4.89s`。
- 原RP3专项14项、原F8专项19项、新工程专项20项合计：`53 passed in 44.11s`。
- Python语法检查通过。
- 重跑参数规划：117个计划异步槽位；完整9因素36对覆盖与原归档JSON完全一致。
- F8正式协议中的159个原源码文件SHA：0变化。
- F7历史完整性清单的330个文件：0缺失、0SHA变化。
- 正式180实例生成：未执行；Critic/BC/RL正式训练：未执行；测试集评测：未执行。

复现命令（项目根目录）：

```powershell
.venv-u1/Scripts/python.exe -m compileall -q formal_benchmark/f8_rp3_data.py tests/test_f8_rp3_data.py tests/test_f8_rp3_engineering.py
.venv-u1/Scripts/python.exe -m pytest tests/test_f8_rp3_data.py tests/test_f8_rp3_engineering.py tests/test_f8_data_plan.py tests/test_f8_critic_pretrain.py tests/test_f8_experts.py tests/test_f8_resume.py tests/test_f8_phase_gate.py tests/test_f8_end_to_end.py -q
.venv-u1/Scripts/python.exe -m formal_benchmark.f8_rp3_data --plan
```

代码交付后立即停止，等待ChatGPT源码复核。
