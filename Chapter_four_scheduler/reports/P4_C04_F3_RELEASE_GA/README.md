# P4-C04-F3 实验归档

本目录保存 F3 的冻结数据、训练检查点、真实 EventEnv 排程、合法性结果和汇总报告。

复现（项目根目录）：

```powershell
& .\.venv-u1\Scripts\python.exe -m formal_benchmark.run_f3_release_ga --prepare
& .\.venv-u1\Scripts\python.exe -m formal_benchmark.run_f3_release_ga --diagnose
& .\.venv-u1\Scripts\python.exe -m formal_benchmark.run_f3_release_ga --report
```

本次实际运行采用 `protocol.json` 中的受限工程验证预算：下层 1200 个物理步、上层 12 回合；任务书要求的 6000/240 保存在 `required_*` 字段。GA 评估使用现有随机键解码器及受限 `population=8, generations=2`，不是任务书要求的完整 24/20 搜索预算。因此这些结果验证真实链路、可行性和特征接入，不应被表述为完成正式论文预算。
