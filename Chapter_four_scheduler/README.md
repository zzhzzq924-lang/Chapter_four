# Chapter Four Scheduler — P4-C02-B / P4-C02-C

第四章“分布式多阶段人机协作柔性装配调度”的数据与执行基础。全部资源和冲突组可使用抽象编号。B阶段提供静态模型及合成算例；C阶段从B提交`e8ce760d329f3fe7954f735f7be0418c755f0856`继续，新增单厂事件内核、半开日历、原子动作、执行记录和指标。没有独立排程验证器、CP-SAT、GA或PPO/MAPPO实现。

## C阶段运行与依赖

C分支`feature/p4-c02-c-event-kernel`依赖尚未合并的B阶段PR #1；独立C PR以B分支`feature/p4-c02-b-unified-schema`为base，只审阅C增量。应先审阅/合并B，再根据实际合并方式处理C的base；当前两个PR均不自动合并。

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_schema.py tests/test_event_env.py -q
.\.venv\Scripts\python.exe -m engine.examples
```

第二条命令保存输入实例、逐阶段执行记录、事件trace、H/R/K/冲突组占用区间、Cmax/等待/利用率及冲突拒绝前后快照至`reports/P4_C02_C/trace/`。这些是环境执行与测试证据，**不是独立可行性验证**。B阶段79项测试原文件不变，需继续全部通过。

```python
from model import load_instance
from engine import EventEnv, StartAction, WaitAction

env = EventEnv(load_instance("instances/example_hrc.json"))
actions = env.get_legal_actions()  # includes versioned START and legal WAIT
env.step(next(a for a in actions if isinstance(a, StartAction)))
# Obtain a fresh action list after each successful transition.
env.advance_to_next_event()
print(env.snapshot(), env.get_metrics().to_dict())
```

- 状态为NOT_READY/READY/RUNNING/COMPLETED；READY只指订单已释放且全部前驱实际完成，不保证资源可用。
- START只在now执行，一个(stage,alternative)同时预约H/R/K和阶段所有冲突组，dt=0；HR只生成一条共享起止记录；失败时队列、日历、版本、trace均不变，诊断通过ActionError返回。
- 每次成功状态转换/reset更新state_version，旧动作拒绝；reset会使之前回合的动作也过期。snapshot及记录查询返回不可变记录或副本。
- WAIT严格推进到下一完成/订单释放时刻，整批释放后才生成READY和新动作。存在可执行工作仍允许主动WAIT；无未来事件且可START时报WAIT_INVALID，未完成且无动作/事件才报DEADLOCK。超TUB单独报TIME_BOUND_EXCEEDED，不能伪装成功或截断成可行。
- 最后START不终止，全部阶段实际COMPLETED才终止。未完工指标标PARTIAL，Cmax/W/U为空；已完工从记录统计，M18按实际选HR，M19按全部本厂该类资源×Cmax，资源数为0返回None及原因。
- EventEnv本阶段只接收**恰一个工厂**的B实例。多厂输入显式拒绝，不偷偷只跑部分订单或将局部指标称全局。C没有多智能体/上层策略；固定示例重放不构成研究对比算法。

详见[本阶段实现与验收](reports/P4_C02_C/实现与验收报告.md)。以下保留B阶段数据格式和生成器说明。

## 独立运行

Python 3.10+，核心仅依赖标准库。已在Windows、独立Python 3.12.10 venv、pytest 8.4.2下验证。

在本目录运行（PowerShell）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "pytest==8.4.2"
.\.venv\Scripts\python.exe -m model.examples
.\.venv\Scripts\python.exe -m pytest tests/test_schema.py -q
```

已激活虚拟环境时，测试命令就是 `python -m pytest tests/test_schema.py -q`。无需安装三个参考项目。精确测试依赖见`reports/environment_frozen.txt`；可选安装方式为`pip install -e ".[test]"`，直接从本目录运行不要求安装本包。

## 文件与入口

- `model/resources.py`：Factory/Worker/Robot/Station，不同工厂独立配置资源数量、能力、可达站。
- `model/instance.py`：Order/Task/Stage/Alternative/Instance/FactoryAssignment、JSON、诊断、DAG和实例验证、`generate_instance(config, seed)`。
- `model/alternatives.py`：合法结构枚举、显式候选编译、订单共同工厂交集、唯一分配验证。
- `model/examples.py`：重建三份保存的基础实例；`instances/*.json`是后续算法共同读取的固定输入。
- `tests/test_schema.py`：正例、非法反例及跨进程生成复现。
- `reports/`：模型映射、逐项测试记录、JUnit逐用例结果、环境与文件摘要。

```python
from model import load_instance, compile_alternatives, feasible_factories_by_order
from model import FactoryAssignment, validate_assignment

i = load_instance("instances/example_distributed.json")
compiled = compile_alternatives(i)  # 出错时抛带issues的ValidationError
choices = feasible_factories_by_order(compiled)
assignment = FactoryAssignment(tuple((oid, factories[0]) for oid, factories in choices.items()))
validate_assignment(compiled, assignment).raise_if_invalid()
```

`validate_instance`、`validate_dag`、`validate_assignment`返回`ValidationResult`，含`valid`和可定位`issues`；`.raise_if_invalid()`可转异常。`load_instance`仅解析，不修复非法数据，读取后应显式验证或编译。直接构造的数据记录使用tuple；JSON输入用list，`Instance.from_dict`复制并转换为不可变结构。

H/R输入在`expand_modes`或JSON解析时展开为`('H','R')`；H&R转为`('HR',)`。Alternative仅用H/R/HR三种实际模式，H与R择一，HR明确1H+1R+1K。禁止十进制人机编码。9999/10000在时间域足够时都是合法正工时，不作非法标记。

`Instance.alternatives`存放候选提案及其确定性工时。`eligible_combinations`按能力、可达站、同厂及协作配对枚举结构，生成器为每个结构填入工时。`compile_alternatives`严格核查全部提案并构造Qv；非法提案带错误码拒绝，不静默丢弃/替换，也不编译时抽样补工时。同一阶段同一资源结构只允许一个确定工时。

## 生成参数与规则

```python
from model import generate_instance, save_instance

cfg = {
    "factories": [
        {"workers": 1, "robots": 1, "stations": 1, "duration_multiplier": 1},
        {"workers": 2, "robots": 2, "stations": 2, "duration_multiplier": 3},
    ],
    "orders": 2,
    "stages_per_order": 6,
    "mode_weights": {"H": 1, "R": 1, "H/R": 1, "H&R": 1},
    "topology": "fork_join",
    "edge_probability": 0.2,
    "qualification_probability": 0.7,
    "conflict_probability": 0.3,
    "duration_range": [1, 20],
    "release_time": 0,
    "time_unit": "tick",
}
i = generate_instance(cfg, seed=20261210)
save_instance(i, "instances/custom.json")
```

| 配置 | 语义/默认值 |
|---|---|
| factories | 必填非空列表；各厂workers/robots/stations默认各1，可独立取非负整数；duration_multiplier默认1且为正整数 |
| orders / stages_per_order | 默认2/6，正整数；每订单≥4阶段时分成两个逻辑Task，Task分组不自动引入工艺边 |
| mode_weights | 默认四类各1；非负有限相对权重，按全部阶段的最大余数法定数量后固定seed打乱；小样本比例存在整数舍入 |
| topology | fork_join默认；≥5节点时两根1/2、1分叉到3/4、2/3/4汇合到5，之后链；4节点时1/2汇合到3；<4用前向随机边。另支持chain和random |
| edge_probability | random拓扑（以及fork_join的小节点回退）前向边概率，默认0.2；永不反向采边，不跨订单 |
| qualification_probability | 默认0.7，非首位资源的可达站和非锚定HR配对采样概率；首位H/R可达全部本站且配对可行，保留各厂能力锚点 |
| capability tags | 资源包含assembly；首站及偶数下标H/R再有precision；阶段以固定0.3概率要求precision，否则assembly。规则随生成器版本保存，不涉及工业拟合 |
| duration_range | 默认[1,20]，每候选独立均匀整数采样，再乘所属厂duration_multiplier；允许不同组合不同工时，也允许偶然相同；HR不保证更快 |
| conflict_probability | 每阶段加入本订单抽象G组的概率，默认0.3；显式空组表示无此类互斥，未共享组不自动冲突 |
| release_time / time_unit | 默认0/tick；释放为非负整数；TUB取max释放+各阶段候选最大工时之和 |

能力锚点是生成规则的一部分，不是对非法实例的事后修复。所有阶段都能在某厂执行，不等于整单有共同可行厂；生成完成后仍严格检验交集。若配置本身不能生成共同可行厂（例如只配置无机器人工厂却要求HR），明确抛错，不修改模式比例或偷偷新增资源。负例用`dataclasses.replace`构造并交给相同验证器，失败记录不自动修补。

生成元数据保存完整配置、seed、版本`p4-c02-b-1.0`、MT19937随机算法、模式数量和规则说明。仅用局部`random.Random(seed)`，不污染全局随机状态；顺序和JSON键排序固定。相同配置/seed/版本产生逐字相同JSON及SHA256；固定Python环境依赖亦归档。一次生成后，所有算法读取保存的同一份JSON，不能各自重新抽参数。

## 三个示例

| 文件 | 结构 | 阶段/候选数 |
|---|---|---|
| example_hrc.json | 显式H4→HR3→R5，另一独立Task为H2/R6择一；K1/K2，G_A/G_B独立 | 4 / 5 |
| example_dag.json | 两独立根、分叉、三前驱汇合、后继；不转成线性job链 | 6 / 15 |
| example_distributed.json | F1为1H/1R/1K，F2为2H/2R/2K且工时倍率不同；两个订单均可选两厂 | 12 / 46 |

示例A是固定手工仿真配方，其seed标识配方版本、不参与随机抽样；B/C由生成函数与固定seed产生。示例仅描述需求与合法候选，本阶段没有为它们计算排程或Cmax。

## 验证边界

B阶段支持M01—M07、M14、M15的**静态部分**：唯一归属契约、阶段覆盖及候选资格、工时、DAG、释放/上界域、抽象冲突组引用、同厂资源。B的静态校验不宣称完整排程可行性证明。

C新增M02/M05—M16所需单厂执行机制及M18/M19指标；M17仍是目标定义，本阶段没有优化器。D阶段的独立排程验证、CP等尚未实现。早期[模型映射](reports/P4_C02_B_约束实现映射.md)是B阶段边界归档，C阶段覆盖以新报告为准。
