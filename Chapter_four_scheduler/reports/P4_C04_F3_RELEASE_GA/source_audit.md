# F3 源码审计

|模块|实际复用|F3改动|
|---|---|---|
|`lower/quality.py`|B0 QualityMAPPO、PPO裁剪更新、EventEnv交互|`ReleaseMAPPO`继承并扩展观测|
|`upper/h2.py`|上层 MLPActor/MLPCritic/PPO 更新和动作掩码|`F3UpperPolicy`加入真实候选工厂试排特征|
|`formal_benchmark/algorithms/ga.py`|随机键编码、EventEnv解码及GA变异/交叉|仅调用既有 `search`，未伪造代理目标|
|`lower/f3_release_features.py`|现有DAG/资源日历|增加后继负载和5维资源释放前瞻|

原始开源项目未被修改。F3 的前瞻计算是当前实现的有限实时估计（HR资源占用与下一事件剩余时间），并非完整虚拟试排；上层试排使用当前冻结下层策略在候选工厂投影实例上真实执行。
