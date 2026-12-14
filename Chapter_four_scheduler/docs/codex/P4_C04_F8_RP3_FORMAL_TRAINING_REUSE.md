# F8-RP3独立训练适配与实验交付

基准PR #34：45687f057fc0959e49c989fe38632825c6230cb1。
独立入口：python -m formal_benchmark.run_f8_rp3_training --stage all。
独立目录：reports/P4_C04_F8_RP3_FORMAL_TRAINING。

f8_rp3_pipeline.py在独立模块命名空间装载原f8_pipeline.py，替换数据读取与协议冻结函数。
仍直接调用原F8的Critic校准、train_lower_f8、pretrain_upper_f8、train_upper_f8及专家rollout。
不修改原F8模块全局变量，不调用旧verify_bank或旧prepare流程；新下层只加载PR34的180个实例。
适配测试验证原函数身份保持一致、原模块全局不变、源目录明确、holdout在双种子选优前不能打开。

固定数据manifest SHA：515a2afbeabcb5e0d5fa16e1a126583290a228a21fd70f3b024c7b1a3d982afe。
原60训练父实例和12验证父实例从F7冻结manifest读取，未更换；初始化、GAE、增量奖励、网络和预算均沿用F8。
两个种子分别执行Critic10轮、下层至少18000新物理步、专家240轨迹、BC10轮、上层600回合。
验证选优保留初始模型，严格改善才替换best，同分保留较早模型。

原F8的162条历史记录先与PR32固定commit收据进行身份和SHA核对；GA/DE/CDR3/F4另核查各自冻结来源。
全部完成后才访问holdout并执行RP3的36条新排程。原算法无补训或重新搜索。
六算法共198条独立记录，CDR3仅18条确定性结果，其余各36条，不复制种子凑数。

diagnostics/f8_rp3_finish.py用于只读验收及归档，不更新网络。
额外独立检查2208条训练排程和全部评测记录；保留完整模型、Critic轨迹、专家档案、恢复状态、训练日志与曲线。
运行时间分为历史记录时间和RP3当前推断时间，不用它们计算精确加速比。

正式结论与数据见结果目录报告和CSV。未因测试成绩重新选优或增加训练。
