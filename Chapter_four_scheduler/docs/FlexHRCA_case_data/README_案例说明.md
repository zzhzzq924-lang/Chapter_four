# FlexHRCA 锂电池包人机协同装配案例提取说明

## 提取结论

本目录是对 `FlexHRCA-main` 中 HnRnTest 案例的静态数据提取，不是算法接入工程。源码将完整产品命名为 **`Battery pack`**，每个完整产品模板包含 11 个装配阶段；原始 GA_H1—GA_H5 实验每次把 3 个相同模板合并为一个实验实例，因此“3 个 product”是同一案例的重复产品实例，不是 3 种不同产品。

本次识别到 25 个实际资源配置（H1R1—H5R5）：1—5 名工人和 1—5 台机器人。H1—H5 表示工人数量/人员情景，R1—R5 表示机器人数量情景；它们在源码中对应不同的 `TIME_HxRy` 矩阵。H1/H2/H3/H4/H5 的实验脚本分别实际传入 1/2/3/4/5 名工人，机器人列表按 R1—R5 递增。相同产品模板在这些配置中重复运行，不能把重复运行当作新的产品案例。

`HnRnTest/sample_data.pickle` 虽然存在于检出目录，但 `Time.py` 只在绝对 Linux 路径 `/home/amtc/Desktop/optimal/HnRnTest/sample_data.pickle` 存在时才读取它；当前 Windows 检出环境不解析该路径。本次不反序列化该二进制采样/实验产物，避免把已有采样结果和源码参数混用。

## 产品、部件和阶段

一个完整 `Battery pack` 模板由源码注释/代码标签能够确认的四个子任务组组成：`Battery1`、`Battery2`、`Controller1`、`Controller2`，以及最终的控制器组件安装与线缆连接阶段。阶段及直接前驱保留如下 DAG：

* Battery1：O11（取放电池）→ O12、O13（侧面四颗螺钉）；
* Battery2：O21（取放电池）→ O22、O23（侧面四颗螺钉）；
* Controller1：O31（取放/准备/放置控制器）→ O32（拧四颗螺钉）；
* Controller2：O41（取放/准备/放置控制器）→ O42（拧四颗螺钉）；
* O51：安装组件并连接控制器线缆，直接等待 O11—O42 的全部 10 个前驱。

源码没有提供更具体的零件型号、物理装配对象、工位容量或工业时间单位。阶段中文名称由 `opTimeData/H1_professional_workers.py` 的英文注释转换；无法从源码确认的物理含义没有补造。

## 人机执行组合和时间

`hrcStation.py` 记录的矩阵列顺序是：`H1..Hh`、`R1..Rr`、`H1&R1`、`H1&R2`、…、`Hh&Rr`。因此本目录将可行列分别标记为人工独立（H）、机器人独立（R）和人机联合（H&R），H&R 明确记录一名工人与一台机器人。原矩阵中的 `9999` 被转为 `status=unavailable` 和空时间，绝不当作加工时长。

原始可行时长是 `SVTNN(l_std, mean, r_std, min)` 对象，参数和类型完整保存在 `case_original.json` 与 `execution_modes.csv` 的 `raw_time` 字段。确定性文件按源码中 `GA_H*.py::transTime_SVTNN2static` 的实际规则取 `mean` 字段，未取整、未重新采样，也不把 mean 解释为统计期望；这一转换明确标注为“根据原代码规则转换的确定性时间”。源码未声明物理时间单位，因此输出保留为“source unit”。

## 数据来源与方法

* 产品结构和 DAG：`HnRnTest/GA_H3.py` 中 `n_job_op`、`after_require`、`Productt("Battery pack")`；H1—H5 脚本重复采用同一结构。
* 原始时间参数：`opTimeData/time_data.py` 的 `TimeData.time_O*`；资源矩阵：`HnRnTest/Time.py` 的 `TIME_H1R1`—`TIME_H5R5`。
* 资源定义：`HnRnTest/GA_H1.py`—`GA_H5.py` 的 `Human`、`Robot` 构造调用。
* 模式编码与 9999 过滤语义：`hrcStation.py` 的 `Time_idx_to_hr_1xx`、`hr_1xx_to_Time_idx` 和 `set_operator_product_Time`。

提取脚本只使用 Python AST 读取源码，未导入或执行源项目模块，因而没有触发 GA、强化学习、随机采样、绘图或批量实验。

## 文件索引

* `case_original.json`：原始产品结构、DAG、资源、25 个配置和 SVTNN 参数；
* `case_deterministic.json`：按 mean 规则转换的确定性时长；
* `operations.csv`：11 个模板阶段及直接前驱；
* `execution_modes.csv`：25 个配置 × 11 个阶段的所有 H/R/H&R 矩阵列；
* `configurations.csv`：配置与重复产品数量；
* `source_mapping.csv`：源文件、符号和证据行；
* `适配缺项说明.md`：接入分布式多阶段调度模型前仍缺少的字段；
* `extract_case_data.py`：仅用于上述静态提取与复现。

## 分布式扩展数据（本次新增）

本目录另有 `adapted_cases/`，包含 BP01—BP20 共 20 组分布式扩展场景。它们由 1 个原始 Battery pack 模板扩展而来，覆盖 6/9/12/15/18 订单、2/3 工厂和 A/B 两种资源配置，共 66/99/132/165/198 个阶段。扩展数据中的三工位容量、工厂资源独立编号、订单释放为 0、部件对象互斥组和全本厂工位可达性均是本次仿真假设，不是原项目真实车间记录。

* `adapted_cases/BP01.json`—`BP20.json`：第四章 `Instance` JSON 格式的扩展案例；
* `adapted_cases_manifest.csv`：逐案例规模、源配置、候选数、时间上界和 SHA；
* `build_adapted_cases.py`：只读静态数据适配脚本；
* `validate_adapted_cases.py`：不导入 EventEnv/算法的静态校验脚本；
* `适配方案.md`：源数据与扩展假设的逐项区分。

