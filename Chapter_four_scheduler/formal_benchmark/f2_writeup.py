"""Chinese report, generated from the sealed F2 records without F1 scores."""
from .f2_data import OUT,SEEDS,RL,M,I,S,selection,read,resolve
from .unified import jsonl


def write_report(main,scale,times,boot,rows,failures):
    pairs = selection()
    best = min(main,key=lambda x:x['mean'])
    rl_best = min((x for x in main if x['algorithm'] in RL),key=lambda x:x['mean'])
    proposed = next(x for x in main if x['algorithm']==M)
    lines = ['# P4-C04-F2 七算法完整调度对比实验','',
        f"七种方法在 18 个独立实例上各运行三个种子。复核通过 {sum(x['valid'] for x in rows)}/{len(rows)} 条完整排程。"
        f"平均最大完工时间最低的是 {best['algorithm']}（{best['mean']:.3f}），"
        f"强化学习组最低的是 {rl_best['algorithm']}（{rl_best['mean']:.3f}）。"
        f"本文方法 PPO–MAPPO 均值为 {proposed['mean']:.3f}，按均值排第 {1+sum(x['mean']<proposed['mean'] for x in main)}。",'',
        '## 1　数据与评价单位','',
        '统一使用 RP3 的 12 个完整训练实例、58 个厂内训练子实例和 6 个验证实例。'
        '第一次联调的 20268500–517 批次过早开始搜索，且子实例标识未恢复导致独立检查失败，整批隔离。'
        '正式实例采用 20268518–535，保留异构资源、chain、fork_join、random 和错峰释放。'
        '内容摘要排除实例名、生成元数据及安全上界，保留资源、订单、工时、资格与 DAG。'
        'RP2 和 RP6 的历史回放分别通过原始数据源覆盖。protocol.json 包含去重索引、配置、种子及文件摘要。'
        '所有模型按各自验证结果选优并重新加载复核后才执行新测试。F1 与 F2 的实例不同，不能据此估计修复带来的性能增幅。','',
        '## 2　完整执行链路与选优','',
        '两个 PPO 上层均用 H2 FeedbackPolicy。UpperEnv 的 29 个特征加实体存在位与 H2 的 30 维输入对应。'
        '每次分厂均以本算法冻结下层重新排出已分配订单，下一步读入厂内完工时间、工人、机器人、工位占用和负载变化。'
        '最后一步复用 UpperEnv 的原实例标识恢复并按完整原始实例复查。局部执行经 EventEnv，完整结果同时核对 check_schedule 和 check_result。'
        '每个前缀都核查覆盖范围、资源互斥和真实最大完工时间。所有非法动作触发异常。','',
        '- PPO–MAPPO 使用 RP7 B0 固定工位顺序、31 维共享 Actor 和集中 Critic。保留原机制，未更新下层。'
        'PPO–IPPO 使用参数共享 IPPO，下层价值网络仅接收局部合法候选池化信息。两个上层分别重新训练。',
        '- DQN 采用普通单 Q，D3QN 采用 Double 目标及 Dueling 分支。上下层各自从随机初始化开始，使用项目 Tianshou 快照。'
        'Discrete SAC 使用各自独立训练的上下层掩码分类策略，双 Q 独立初始化，各自拥有目标网络。'
        '终止样本不计算下一动作分布，熵目标为 0.8 × ln(当前合法动作数)。',
        '- GA 和 DE 通过同一随机键解码器联合决定分厂、阶段优先级、工位人机组合和等待。每次搜索评估 24 个初始候选和 20 × 24 个后代，末解另解码复核一次。'
        '504 次表示目标调用，允许搜索本身产生重复向量。GA 原生计数含复核，DE 将复核放在优化器外部。','',
        '新训练的下层以循环顺序覆盖厂内实例，首次达到 6000 个 START 与 WAIT 后完成当回合。'
        '初始及每跨过 1500 步，以验证实例的共同轮流分配选下层。正式分厂完全来自上层动作。'
        '上层每组 240 回合，初始及每 60 回合在全部验证实例上按本算法真实全局 Cmax 选优，严格降低才切换。'
        '每个种子保留一对权重，按同一对权重执行全部 18 个实例。','',
        '|方法|种子|下层选中步|上层选中回合|上层初始验证|选中验证|末次验证|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a in RL:
        for s in SEEDS:
            r = read(resolve(pairs[a,s]['receipt']))
            u = r['upper']
            lines.append(f"|{a}|{s}|{r['lower'].get('best_point','冻结 B0')}|{u['best_point']}|"
                         f"{u['validation'][0]['mean']:.2f}|{u['best_score']:.2f}|{u['validation'][-1]['mean']:.2f}|")
    lines += ['','选中 0 代表验证集保留初始化权重。训练确实发生，正式推断使用的该层没有采纳后续更新。'
              '逐层 SHA256 见 [best_sha256.csv](best_sha256.csv)。',
              '','## 3　全局最大完工时间（越小越好）','',
              '|算法|20268411|20268412|20268413|均值|总体标准差|中位数|范围|合法率|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in main:
        lines.append('|'+x['algorithm']+'|'+''.join(f'{x[str(s)]:.3f}|' for s in SEEDS)+
                     f"{x['mean']:.3f}|{x['std']:.3f}|{x['median']:.1f}|{x['minimum']}–{x['maximum']}|{x['legal']:.1%}|")
    lines += ['','标准差按 54 条记录计算，包含实例间难度差异。每个种子列是对应 18 例均值。'
              '逐例逐种子见 [54 × 7 对照表](panel_54x7.csv)，含分厂与各厂完工时间的长表见 [378 行明细](per_instance_seed_results.csv)。','',
              '![完整系统结果](figures/global_cmax.png)','',
              '|订单数|最低均值方法|最低均值|PPO–MAPPO|实例数|','|---|---|---:|---:|---:|']
    for tag,label in [('small','4–5'),('medium','6'),('large','7–8')]:
        group = [x for x in scale if x['size']==tag]
        b = min(group,key=lambda x:x['mean'])
        v = next(x for x in group if x['algorithm']==M)
        lines.append(f"|{label}|{b['algorithm']}|{b['mean']:.2f}|{v['mean']:.2f}|{v['n']//3}|")
    lines += ['','规模按订单数分组。工厂数、工时和拓扑同时变化，分组差异无法单独归因于订单数。',
              '','![订单规模](figures/order_size.png)','',
              '## 4　按实例配对的不确定性','',
              '先在同一实例内对三个种子取均值，再以 18 个实例为簇重采样 10,000 次。差值为 PPO–MAPPO 减对照，负值有利于本文方法。'
              '区间为未校正多重比较的百分位区间。胜平负以实例种子均值计。','',
              '|对照|差值|95% 区间|相对降低率|胜 / 平 / 负|','|---|---:|---:|---:|---:|']
    for x in boot:
        lines.append(f"|{x['reference']}|{x['proposed_minus_reference']:.3f}|"
                     f"[{x['low']:.3f}, {x['high']:.3f}]|{x['relative_reduction_pct']:.2f}%|"
                     f"{x['wins']} / {x['ties']} / {x['losses']}|")
    lines += ['','## 5　计算开销与学习过程','',
              '|方法|本轮训练 s|周期验证 s|最佳复验 s|历史 RP7 s|在线推断合计 s|离线搜索合计 s|每次执行 s|',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in times:
        lines.append('|'+x['algorithm']+'|'+''.join(f'{x[k]:.3f}|' for k in
                     ('train_s','validation_s','replay_s','historical_rp7_s','online_s','search_s','mean_execution_s')))
    lines += ['','计时为并行进程各自实测秒数之和，可能受到并发争用影响。训练列包含交互及更新，单列周期验证和选中模型复验。'
              '历史成本只计 RP7 的 B0 继续训练记录，更早的 RP3 预训练未计入。'
              '在线推断包括前缀重排和一致性核查，不含一次性载入模型。搜索时间包含从头优化与末解解码。'
              '两个搜索算法每种均有 27,216 次候选评价和 54 次额外复核。不同类型开销不能解释为等算力比较。','',
              '学习曲线按连续 12 个训练回合分块，末块保留余数。空心点是验证选优。'
              '训练样本混合不同规模，曲线不具有单调性。下层曲线只含本轮重新训练的四种方法。','',
              '![下层](figures/lower_training_validation.png)','',
              '![上层](figures/upper_training_validation.png)','',
              '![搜索](figures/search_convergence.png)','',
              '## 6　结论边界与复核','',
              f"在本批次中，PPO–MAPPO 在 {sum(x['high']<0 for x in boot)} 项比较中的配对差值区间完全低于 0，"
              f"{sum(x['low']>0 for x in boot)} 项完全高于 0。"
              '主要结论限定于当前生成机制、训练预算及已冻结的下层。候选选择、动作空间、分厂与训练起点共同影响结果，'
              '这组完整系统比较无法分离每个部件的因果贡献。结果也不能证明全局最优性。','',
              f"正式训练或单条调度的失败尝试共 {len(failures)} 次，详见 attempt_failures.json。"
              '此前的短程联调与提前启动的搜索不参与主表。完整排程、工位与人机占用、事件和动作保存在 test/cases。'
              '校验摘要见 sha_manifest.json，命令见 README.md。']
    large = {x['algorithm']:x for x in scale if x['size']=='large'}
    lines += ['', '### 分组差异和个案', '',
              f"在 7–8 单的 {large[M]['n']//3} 个实例上，PPO–MAPPO 的均值为 {large[M]['mean']:.2f}，"
              f"PPO–IPPO 为 {large[I]['mean']:.2f}，D3QN 为 {large['D3QN']['mean']:.2f}。"
              "在 4–5 单和 6 单两组中，PPO–MAPPO 的均值均高于这两种方法。"
              "全样本中与两者的配对区间均跨零，不能据此认定 PPO–MAPPO 稳定领先，也不能认定三者等效。", '']
    keyed = {(r['algorithm'],r['seed'],r['instance']):r for r in rows}
    first = [keyed[M,s,'f2_holdout_05'] for s in SEEDS]
    second = [keyed['D3QN',s,'f2_holdout_05'] for s in SEEDS]
    extreme = max((r for r in rows if r['algorithm']==S), key=lambda x:x['Cmax'])
    def scores(group):
        return '、'.join(str(x['Cmax']) for x in group)
    lines += [f"在 f2_holdout_05 上，PPO–MAPPO 三个种子的完工时间依次为 {scores(first)}，"
              f"D3QN 为 {scores(second)}。PPO–MAPPO 的瓶颈均在 F3，D3QN 三次均未向 F3 分配订单。"
              "该例提示分厂决策值得关注。两组的厂内策略也不同，不能把全部差距归给分厂。", '',
              f"Discrete SAC 最大值 {extreme['Cmax']} 出现在 {extreme['instance']} 的种子 {extreme['seed']}。"
              f"实际分配为 `{extreme['assignment']}`，各厂完工时间为 `{extreme['factory_Cmax']}`。"
              "本批次 SAC 有两个种子的下层选回初始权重，结果说明当前训练预算内存在验证表现不稳定的情况。"
              "这些记录保留在均值和区间内。", '']
    if (OUT/'postrun_error.log').exists():
        lines += ['### 归档复核记录', '',
                  '378 个工作进程输出文件均已逐条通过校验。首次汇总复读时，verified 多传了实例编号，'
                  '导致 check_case 的实参数量错误。修正仅涉及该复读调用。原始异常见 [复读日志](postrun_error.log)，'
                  '训练时与修正后的源码摘要分别见 source_audit_at_training.json 和 source_audit.json。'
                  '恢复执行没有产生新排程，test/COMPLETED.json 的 new_records 为 0，seconds 只计恢复复核时间。'
                  '正式计时取自 378 份原始记录及各层训练日志。未追加训练、重选权重或重做搜索。']
    (OUT/'F2_第四章七算法完整链路正式对比报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
