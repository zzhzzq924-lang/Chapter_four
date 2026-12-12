# P4-C04-F2 冻结实验

PR #21 的基线为 `97da07cb8565a65419b369340f0dcfdb12b1d9a8`。从 `Chapter_four_scheduler` 运行，Python 3.12。建议使用干净虚拟环境。环境版本与核心源文件摘要见 source_audit.json。若在 Windows 检出历史库遇到含反斜杠的旧文件名，可在 WSL 的 Linux 文件系统检出。建议关闭 Git 自动换行转换，保持基线 SHA。RP7 的工位策略在上游仓库根的 reports 中，F2 已按原始文件字节归档三份并核验 SHA，不依赖历史分支路径布局。

```text
python -m pip install -e ".[benchmark,test]"
python -m formal_benchmark.run_f2_correct_seven --prepare --preflight --smoke
python -m formal_benchmark.run_f2_correct_seven --train-all --workers 10
python -m formal_benchmark.run_f2_correct_seven --freeze-selection --workers 8
python -m formal_benchmark.run_f2_correct_seven --evaluate-all --workers 8
python -m formal_benchmark.run_f2_correct_seven --report
python -m pytest -q
```

已完成的层、训练组合和排程不会重复计算。验证 best 会在首次封存时从磁盘重新加载，用原六例重新执行并比较实际动作与排程。已封存的运行禁止补训。仅复核可直接运行 `--preflight` 和 F2 测试。汇总和图表每次从原始记录重新生成，SVG 的标识和文件时间可能变化。核验原始交付时先在未重新绘图的目录运行以下命令。

```text
python -c "from formal_benchmark.f2_data import OUT,read,sha256; d=read(OUT/'sha_manifest.json'); assert all(sha256(OUT/k)==v for k,v in d.items()); print(len(d))"
python -m pytest -q tests/test_f2_complete_seven.py
```

从头复现请在新的检出副本中只保留 F2 目录中的 protocol.json、train、validation 下的六个原始实例 JSON、local_train、instances 和 b0。使用上述命令顺序。protocol.json 包含历史内容摘要，重跑无需访问已隔离的先导批次或其他实验分支。所有清单路径相对 F2 目录，源代码摘要的路径相对 Chapter_four_scheduler。测试隔离由程序运行入口检查，无法阻止有文件读取权限的人自行读取静态文件。

## 入口与结果

- f2_data.py 校验冻结数据、测试访问条件和权重摘要。f2_train.py 记录独立训练、验证和选优。f2_adapters.py 连接分厂动作、各自冻结的下层和完整实例检查。f2_sac.py 实现修正后的离散 SAC。
- f2_evaluate.py 按组合逐条原子写入。每个 test/cases 下的 gzip 文件含一个 JSON 对象。保留完整阶段、预约、事件、分配、真实激活的模型摘要或搜索向量、逐次评价与耗时。
- training 内每层均有 initial、best、final、episodes、updates 及 complete 回执，冻结 B0 仅记录来源。每个组合的 receipt 记录两层配对。validation 下分算法和种子记录各检查点六例原始决策及排程。训练阶段的 counts 包括每个前缀的实际交互，测试阶段的 factory_runs 对应最终完整排程。
- selection.json 锁定了 15 组配对。best_sha256.csv 汇总 30 份上下层模型摘要。panel_54x7.csv 适于逐例横向核对，per_instance_seed_results.csv 保留工厂分配与耗时。timing.csv 记录各算法分项秒数。training_budget.csv 记录交互和参数更新，paired_bootstrap.csv 记录配对差值。figures 同时保留文本可编辑 SVG 和 PNG。
- 下层选优时使用共同 round_robin 以隔离分厂影响。正式测试不调用固定分厂规则。对离散 SAC 和 PPO 两种层级都单独保存参数。共享 IPPO 仅使用局部 Critic，H2 PPO 上层在两种 PPO 组合中独立初始化并学习。
- 早期试跑的 24 回合模型、F1 权重及 20268500–517 实例全部排除。具体问题与隔离方式见 pilot_exclusion.md。旧程序和历史 F1 结果保持不变。
