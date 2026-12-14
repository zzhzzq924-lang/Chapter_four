# 历史排程来源补充归档

该包保存本轮实际复用的历史原始文件字节，包括PR32原F8排程、收据、协议，以及GA/DE/CDR3/F4原冻结来源。
每个文件在归档前按冻结收据的SHA检查，未重新运行任何算法，也未根据汇总表重建排程。
source_manifest.json记录PR32固定commit、全部原始路径及SHA。分片可完整重组，不覆盖不同内容。

```powershell
python Chapter_four_scheduler/reports/P4_C04_F8_RP3_TRAINING_SOURCES/restore_sources.py --destination Chapter_four_scheduler
```

主训练结果与模型请另使用P4_C04_F8_RP3_TRAINING_ARCHIVE恢复；PR34训练数据有独立归档。
