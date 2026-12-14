# 冻结上下层Actor诊断

基线：PR #35 / `f715ab5d4c79af513214c05eca0bff90714d5b8e`。
范围：原12个F7冻结验证父实例，种子20268411、20268413；不训练，不打开18个正式测试实例或其排程，不改历史算法与权重。

## 复现

先按照基线中的归档恢复说明恢复F4、RP4、F8及RP3模型和验证来源；进入完整的`Chapter_four_scheduler`工程目录：

```powershell
python -m pytest tests/test_actor_coordination_diagnosis.py -q
python -m diagnostics.run_actor_coordination_diagnosis
python -m diagnostics.actor_coordination_report --fixed --report
python -m diagnostics.actor_coordination_delivery --package
```

独立结果目录为`reports/P4_C04_F8_ACTOR_COORDINATION_DIAGNOSIS`。
初次复现会重新执行诊断验证集，不执行训练或正式测试。主入口每次完整执行并重写本轮诊断结果，应另存已有结果后再重跑；不会更改历史实验。

若仅需读取本PR的原始证据，无须重新运行任何模型：

```powershell
python -m diagnostics.restore_actor_diagnosis --destination .
```

归档器保存所有逐例排程、概率、掩码、事件、资源占用与SHA；恢复时先验证全部分片及成员SHA，拒绝覆盖内容不同的文件。根目录的CSV、JSON及中文报告可直接读取，无须解压。

## 实验口径

- 9组合×2种子×12例：216条主交叉组合。
- 4个BC阶段上层×2种子×12例：96条阶段比较。
- 2个初始下层×2种子×12例：48条初始/最佳比较。
- 24对F4原生/统一执行器等价性检查，必须先通过才继续相应种子的归因。
- 72条固定相同F4实际分厂的下层控制。主360条也逐条真实重放最终分厂，要求阶段记录及Cmax完全相同。

原生F4执行器与F7推断执行器在同权重下比较上层观测/掩码/动作哈希、分厂、所有阶段开始结束及Cmax。此检查仅证明实测验证状态一致，不能扩大为全状态空间等价。

同状态Actor探针分别使用同一观测、同一候选映射和同一合法掩码计算3种冻结模型的概率、KL及argmax差异；不同rollout按序号对齐不是同状态比较。没有使用探针替换实际动作。

固定上层权重时，下层反馈仍可能改变分厂。`fixed_assignment.csv`额外控制相同实际订单归属，专门用于判断下层更换效果。`fixed_allocation_differences.csv`记录组合工时、资源选择和严格开始顺序翻转；这些仍是事后诊断，不能将其全部解释为单一机制的因果贡献。

主表标准差基于24个种子—实例结果；12实例的双种子均值另列，所有组合两两胜平负也另给12均值口径。验证集已用于历史模型选择，本次结论不能称为独立泛化性能证明。
