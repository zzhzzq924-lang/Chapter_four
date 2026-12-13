# F8-RP3正式训练数据完整分片归档

归档包含201个原始文件：全部180个实例JSON、原始manifest、隔离清单、发布收据、质量报告、覆盖统计、逐实例元数据和生成/验收日志。
文件较大的manifest及隔离投影清单保留原字节于归档中；质量JSON/CSV和逐实例元数据另在结果目录提供直接阅读版本。

- 完整ZIP字节数：7908925。
- 分片：40份，除最后一份外每份200000字节。
- ZIP SHA256：`964f201fd4809f5b7f2fbd817d6f8b48d2a35761daeaa97a49477ce2519bf50f`。
- 原始manifest SHA256：`515a2afbeabcb5e0d5fa16e1a126583290a228a21fd70f3b024c7b1a3d982afe`。
- 每个分片和归档内文件的字节数/SHA见`archive_manifest.json`。

在GitHub分支检出后，从仓库根目录执行：

```powershell
python Chapter_four_scheduler/reports/P4_C04_F8_RP3_FORMAL_DATA_ARCHIVE/restore_archive.py --destination Chapter_four_scheduler
```

恢复脚本校验全部分片、完整ZIP与201个文件SHA，拒绝覆盖不同内容。恢复后原始数据位于
`Chapter_four_scheduler/reports/P4_C04_F8_RP3_FACTORIAL_DATA/local_train/`。

后续独立训练入口在另获授权后，须使用冻结manifest SHA调用`check_training_source()`；该检查函数只做数据验收。
本轮不执行任何训练或测试集评测。
