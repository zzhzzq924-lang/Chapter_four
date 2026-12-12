# RP3 源码与协议审计

- `formal_benchmark/f3_rp3_run.py` 是本轮新增入口；它调用现有 `ReleaseStationEnv`、`ReleaseMAPPO`、`ReleaseMemory`、`f3_release_features.py` 和 `PPO.update`，没有复制或改写 PPO/MAPPO 核心更新。
- RP2 最佳初始权重来自 `reports/P4_C04_F3_RP2_RELEASE_GA/pretraining/<seed>/best.pt`，并在训练前记录 SHA256；RP3 重新建立 Adam 优化器，历史模仿样本不进入 on-policy buffer。
- 诊断仅读取 RP2 的 B/C/GA 事件、阶段记录和资源占用；反事实通过新的 `ReleaseStationEnv` 分支重放并调用 `validation.consistency.check_schedule`。
- GA 未重新训练或修改；其 Cmax、搜索时间和评价次数沿用 RP2 `ga_search_summary.csv`，作为冻结辅助参考。
- 本轮没有上传 GitHub、创建 PR，也没有修改 RP1/RP2 历史目录。
