# 完整原始实验归档

GitHub直接提供报告、CSV、协议、日志及入口源码；完整原始排程采用可重组的tar.xz分片归档，避免重复保存V1/V2/V3中体积较大的JSON排程。

archive_manifest.json列出分片顺序、大小、SHA及完整压缩包SHA。压缩包完整保留203个文件，包含全部135条最终排程以及V1/V2原始排程、日志、恢复凭据和运行源码。原始16个模型及20组案例继承自本PR父提交；实际使用的模型和案例SHA见protocol.json。

恢复到一个独立目录（需要Python 3.10或更高版本，仅标准库）：

```powershell
python restore_archive.py --destination D:/FlexHRCA_BP09_restored
```

脚本校验分片及整包SHA，拒绝覆盖内容不同的文件；恢复后核验COMPLETED.json中的135条排程与3个CSV。恢复本身不调用算法或执行实验。

只需论文表格时直接读取上级目录CSV，无须恢复或重跑。完整排程恢复在目标目录的Chapter_four_scheduler/reports/P4_C04_FLEXHRCA_NINE_V3_BP01_BP09/cases下。
