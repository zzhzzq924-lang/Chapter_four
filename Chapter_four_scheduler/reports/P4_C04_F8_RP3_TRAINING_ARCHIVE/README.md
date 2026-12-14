# F8-RP3全部训练与六算法评测归档

完整ZIP为121036198字节，含2564个文件，包括两个种子的原始Critic轨迹、initial/best/final/周期模型、优化器与RNG恢复状态、训练逐回合排程、专家轨迹、BC/RL收据、198条评测排程、全部报告与曲线。
ZIP按200000字节切分为606份，最后一份不足200000字节。没有省略大体积原始Critic轨迹。
archive_manifest.json.gz保存每个分片及原始文件的SHA256、字节数和完整清单；没有压缩改变原始文件内容。

在仓库根目录恢复（需预留约2.2GB空间）：

```powershell
python Chapter_four_scheduler/reports/P4_C04_F8_RP3_TRAINING_ARCHIVE/restore_archive.py --destination Chapter_four_scheduler
```

脚本以流式方式核对所有分片、完整ZIP和2564个文件SHA，拒绝覆盖不同内容。
可读汇总、逐实例CSV、收据、最佳模型及SVG/PNG图也直接提交在结果目录，方便审查。
原RP3数据需要使用PR34单独的数据归档恢复；本训练包不重建或覆盖它。
