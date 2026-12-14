# 第四章统一冻结基线 V1

本说明是独立文档提交，基线本身保持不变。

- 仓库：zzhzzq924-lang/Chapter_four
- 基准PR：#39
- 固定Commit：`f07448d8b4a41a4818b006aa5d8d3c9b1cdaf6f3`
- Git树：`a54b382a7d5da2e7b7aef9e9e8f27d39e43384ce`
- 冻结分支：`baseline/chapter-four-final-v1`
- 轻量Tag：`chapter-four-final-v1.0`，直接指向固定Commit。
- 文档分支：`docs/chapter-four-baseline-v1`。禁止将文档提交用作移动冻结分支/Tag的理由。
- 清单：`CHAPTER_FOUR_BASELINE_MANIFEST.json`，SHA256：`33160ea2d88d84f9b4da052b4bcb3a7f9bc4b26537d98f750d669fdd2d962b73`。

## 冻结内容与正式统计口径

统一工程根为仓库中的`Chapter_four_scheduler/`。仓库根同名模块与旧结果目录作为历史快照保留，不应混用为当前运行入口。

正式十算法为GA、DE、DQN、D3QN、PPO-IPPO、Discrete SAC、PPO–MAPPO，以及CDR1/2/3新版。PPO–MAPPO始终是F4最佳上层PPO+RP4最佳下层MAPPO。新版CDR3是MLF+MWKR+ECT，原ECF+MWKR+ECT的CDR3是额外历史参考，标签不可混淆。

|内容|位置或定义|验收|
|---|---|---|
|七算法正式结果|`Chapter_four_scheduler/reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT/`|168/168合法|
|三种MLF规则结果|`Chapter_four_scheduler/reports/P4_C04_FINAL_CDR_F9_HOLDOUT/`|36/36合法|
|旧ECF-CDR3参考|七算法目录中的额外参考，原F6算法保留|12/12合法|
|F9父实例|`reports/P4_C04_F9_JOINT_ALTERNATING/data/`|30训练+12验证+12测试|
|选定上下层权重|清单models数组：F2四方法16份+F4/RP4四份|20份可读取，SHA一致|
|算法、环境、验证器及历史工程快照|清单git_files数组|6395个Git文件核验|
|可恢复归档|清单archives与archive_members数组|14组、8411成员实际恢复|

正式十算法总记录为204条；另有旧ECF-CDR3参考12条，不能把确定性规则复制为双种子记录。七算法PPO–MAPPO均值79.9583、GA80.2917，差异不显著；不得只凭均值排名声称显著最优。

所有源代码、完整排程、事件、资源占用、报告、模型、配置及原始训练历史以固定Git提交和其中的无损归档共同保存。完整文件SHA256、归档成员位置、分片SHA、参数字典与模型特征版本见清单。F2旧checkpoint没有显式特征版本，沿用源代码/固定特征名/严格形状/SHA的联合校验，不虚构版本。

## 本轮核验结果

本轮只进行文件读取、SHA核验、归档恢复与已有排程的独立静态检查，没有训练、调用调度策略或重新运行正式测试。

- Git工程文件：6395份，以固定Commit的Git blob身份为准。
- 归档：14组，8411个成员；分片、完整ZIP、成员SHA与恢复内容全部匹配。
- 选定权重：20份可用torch.load读取，张量有限；正式算法参数及版本在清单中冻结。
- Python语法：354个固定Git版本文件全部通过；20份选定网络严格加载通过，没有推断或训练。
- F9数据：54份父实例JSON可读取且SHA匹配。
- 已有结果：216条复核通过，其中正式204条、旧参考12条。

### 必须保留的历史差异说明

本地完整工程中有43个历史副本与固定Git原件不同，另缺2个历史文件。已经从固定Commit取回45份准确原件并核验Git blob/SHA256，清单git_files记录的是这些固定Git原件；本地差异副本的SHA另列，不替换成基线字节，也没有修改本地历史原件。

这些差异主要是旧H2/F1/F4报告、图表、历史排程/凭证及一个旧诊断文件；当前正式算法核心、20份选定模型与两组正式冻结结果没有此类差异。不能将本地恢复版和Git历史快照视为相同文件。

某些后续无损归档保存了同一路径的另一历史版本。因此恢复时应先保留准确Git检出，再把各组归档恢复到不同的空目录，按清单区分Git快照与归档载荷；**不要直接把所有归档层叠覆盖到已有Git历史文件**。既有恢复器遇不同内容会拒绝覆盖，这是完整性保护。Windows恢复应使用短路径或启用长路径；本次长路径失败后已在独立短路径完成全部恢复。

## 读取与复现

```powershell
git fetch origin tag chapter-four-final-v1.0
git switch -c feature/your-topic chapter-four-final-v1.0
cd Chapter_four_scheduler
```

论文图表直接读取正式目录CSV/JSON。已有结果只需SHA与记录复核，不应重新执行算法。下列入口保留用于独立复现环境；本轮没有运行它们产生新排程：

```powershell
python -m formal_benchmark.run_final_seven_f9 --all
python -m formal_benchmark.run_final_cdr_f9 --all
```

完整环境依赖、F4与RP4加载入口、EventEnv及独立验证器均在`Chapter_four_scheduler`。归档恢复应使用各目录的restore_archive.py或下列工具；在空的独立恢复位置按manifest校验，不盲目覆盖已有历史文件：

```powershell
python -m formal_benchmark.final_seven_archive --restore C:/short/verified-inputs
python -m formal_benchmark.f9_delivery --restore C:/short/f9-inputs
python -m diagnostics.restore_actor_diagnosis --destination C:/short/diagnosis-inputs
```

F8-RP3数据/训练、历史来源及F7历史episode归档的每个分片、成员与manifest路径都在本清单archives字段；按对应目录中的恢复说明读取。正式结果及源数据应先恢复到空目录核验，再在独立开发工作区准备所需输入，原Git快照和原归档均只读保留。当前正式结果查看无需恢复旧H2/F1等不相关历史环境。

## 后续开发规范

1. 任何第四章算法、训练、机制或新增实验必须从`chapter-four-final-v1.0`创建独立开发分支，记录该Tag解析出的40位Commit。
2. 禁止直接提交到`baseline/chapter-four-final-v1`；禁止移动、删除重建或强推冻结Tag；禁止把文档提交合入冻结分支。
3. 禁止覆盖正式结果、改写历史协议/凭证、重新选择旧模型或替换权重。修正必须使用新版本与新目录，明确原因并保留V1。
4. 新实验使用独立结果目录，与本基线做相同实例/约束/预算下的明确对比，保留全部退化与失败记录。
5. 新成果通过独立PR审查；不得以更新说明文档为由改变冻结指针，不合并main。
6. 本文件与清单是独立文档提交，不在冻结Commit中追加文件。永久基线身份来自固定Commit、Tag与SHA清单；本轮未配置服务器端分支/Tag保护，不声称管理员无法变更引用。后续工具必须先验证指针，发现不一致立即停止，禁止自动移动修复。
