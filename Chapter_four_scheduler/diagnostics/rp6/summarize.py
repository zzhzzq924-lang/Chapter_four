"""Evidence-tiered descriptive summary; no checkpoint selection."""
from __future__ import annotations
from collections import defaultdict
import inspect
import json
import math
import statistics

import numpy as np

from diagnostics.rp6.protocol import OUT, ARMS, SEEDS, freeze, verify
from formal_benchmark.unified import jsonl, read, write, sha256, append
from diagnostics.rp6.protocol import get_case


def source_audit():
    from lower.env import StationEnv
    from lower.quality import QualityStationEnv, QualityPolicy
    from lower.cross_warmstart import WarmStationEnv, WarmPolicy
    from upper.ppo import PPO, frozen_active_advantages
    from engine.event_env import EventEnv
    from validation.consistency import check_schedule
    from formal_benchmark.decoders.d3qn_env import LowerEnv
    funcs=(StationEnv.action_mask,StationEnv.step,QualityStationEnv.local_observation,
           QualityPolicy.evaluate,WarmStationEnv.local_observation,WarmPolicy.evaluate,
           PPO.update,frozen_active_advantages,EventEnv.get_legal_actions,
           EventEnv.step,EventEnv._advance,EventEnv.snapshot,check_schedule,LowerEnv.step)
    entries=[]
    for f in funcs:
        path=inspect.getsourcefile(f)
        line=inspect.getsourcelines(f)[1]
        entries.append((path,line,f.__qualname__))
    m=freeze()
    report=['# RP6源码审计（运行前冻结）','',
            '基线：'+m['base_commit']+'。本任务书分支只读，不作开发基线。',
            'RP5同批受控A/B为107.0926/107.4352；与RP4不同测试集不可直接相减。',
            'RP5报告真实文件为受控继续训练与独立测试报告.md、源码审计与特征定义.md、data_manifest.json、paired_diagnostics.json、test_runs.jsonl.gz和模型best.json。RP5报告目录没有README.md，运行说明位于工程根README.md。',
            'RP3：同域12训练/6验证/9测试和58厂内库；RP4：固定分厂原MAPPO/跨站MAPPO/D3QN；RP5：同seed旧31维继续训练与40维零扩展。',
            '',
            '|代码位置|函数|事实|','|---|---|---|']
    facts={
        'StationEnv.action_mask':'站内合法START掩码；无未来事件且本轮未启动、后站无合法START时阻止无效PASS。',
        'StationEnv.step':'按排序工作站依次提交同一个EventEnv；PASS本身不推进；零START整轮才调用真实事件推进。',
        'QualityStationEnv.local_observation':'原31维逐候选Actor输入，含相对工时、READY竞争估计。',
        'QualityPolicy.evaluate':'原31维Actor与同一工厂全局实体Critic。',
        'WarmStationEnv.local_observation':'RP5原31维加阶段分组9维；本轮冻结。',
        'WarmPolicy.evaluate':'40维Actor，Critic结构未变。',
        'PPO.update':'gamma=1回合折扣回报、冻结old Critic V、active样本fixed_active_normalized、PPO裁剪与Adam；没有GAE。',
        'frozen_active_advantages':'仅合法动作数>1样本标准化，其余0；不能称action-Q。',
        'EventEnv.get_legal_actions':'根据当前资源日历/DAG/释放时间生成START和真正WAIT token。',
        'EventEnv.step':'状态版本校验、原子资源预约；非法动作不改状态。',
        'EventEnv._advance':'推进到下一真实事件、批量完成/释放。',
        'EventEnv.snapshot':'包含状态、日历、事件、版本，供重放指纹。',
        'check_schedule':'独立终局记录合法性校验。',
        'LowerEnv.step':'D3QN全厂START/WAIT，真实时间增量奖励；PASS不等同于WAIT。',
    }
    from pathlib import Path
    for path,line,name in entries:
        report.append(f'|{Path(path).relative_to(Path(__file__).resolve().parents[2]).as_posix()}:{line}|{name}|{facts[name]}|')
    report += ['','奖励：MAPPO完整厂内终局 -Cmax/reward_scale，非终局0；D3QN每EventEnv物理动作给 -Δt/scale。两种scale按实例各自记录，原始reward不可直接比较。',
               '原代码/模型/报告SHA已在frozen_manifest.json逐文件冻结；RP6不修改上述函数。',
               '']
    target=OUT/'source_audit.md';target.write_text('\n'.join(report),encoding='utf-8')
    return str(target)


def _mean(rows,key):
    return float(np.mean([x[key] for x in rows])) if rows else None


def summarize(*,smoke=False):
    m=freeze();dest=OUT/'smoke' if smoke else OUT
    div=list(jsonl(dest/'first_divergence.jsonl.gz'))
    cf=list(jsonl(dest/'action_counterfactual.jsonl.gz'))
    orders=list(jsonl(dest/'station_order_runs.jsonl.gz'))
    conflict=list(jsonl(dest/'resource_conflict_cases.jsonl.gz'))
    d3qn=read(dest/'d3qn_audit.json')
    d3qn_cf=list(jsonl(dest/'d3qn_action_counterfactual.jsonl.gz'))
    d3qn_cf_audit=read(dest/'d3qn_action_cf_audit.json')
    reward=read(dest/'reward_credit_audit.json')['summary']
    action_audit=read(dest/'action_audit.json')
    groups=defaultdict(list)
    for x in cf:groups[x['state_id']].append(x)
    selected={r['state_id']:r for r in jsonl(dest/'selected_states.jsonl.gz')}
    details=[]
    for state,row in selected.items():
        case=next(c for c in m['cases'] if c['instance']==row['instance'] and c['assignment']==row['assignment'])
        local=get_case(case)[2][row['factory']]
        byq={q.id:q for q in local.alternatives};stages={s.id:s for s in local.stages}
        minimum={s.id:min(q.duration for q in local.alternatives if q.stage_id==s.id) for s in local.stages}
        successor={s.id:[x.id for x in local.stages if s.id in x.predecessors] for s in local.stages}
        done={s for s,v in row['state']['event']['statuses'].items() if v=='COMPLETED'}
        from functools import lru_cache
        @lru_cache(None)
        def path(s):return 0 if s in done else minimum[s]+max((path(x) for x in successor[s]),default=0)
        acts=[]
        for x in row['a']['legal']:
            q=byq.get(x['alternative_id'])
            if q is None:acts.append(x);continue
            s=stages[q.stage_id]
            acts.append(x|dict(worker_id=q.worker_id,robot_id=q.robot_id,mode=q.mode,
                               duration=q.duration,object_conflict_group=list(s.object_ids),
                               predecessors=list(s.predecessors),longest_remaining_path=path(s.id),
                               earliest_same_stage_duration=minimum[s.id]))
        details.append(dict(state_id=state,split=row['split'],instance=row['instance'],
                            assignment=row['assignment'],factory=row['factory'],seed=row['seed'],
                            fingerprint=row['fingerprint'],kind=row['kind'],prefix=row['prefix'],
                            state=row['state'],actions=acts))
    import gzip
    with gzip.open(dest/'state_details.jsonl.gz','wt',encoding='utf-8'):
        pass
    for x in details:append(dest/'state_details.jsonl.gz',x)
    regrets=[]
    for state,rows in groups.items():
        best=min(x['result']['Cmax'] for x in rows)
        a=next(x for x in rows if x['a_choice'])
        b=next(x for x in rows if x['b_choice'])
        full=len(rows)==a['legal_count']
        rankings=sorted(rows,key=lambda x:(x['result']['Cmax'],x['action']['alternative_id'] or ''))
        def top3(choice):
            return choice in {x['action']['alternative_id'] for x in rankings[:3]} if full and len(rows)>=3 else None
        def corr(key):
            if not full or len(rows)<3:return None
            probs=[x[key] for x in rows]
            score=[-x['result']['Cmax'] for x in rows]
            return float(np.corrcoef(probs,score)[0,1]) if np.std(probs)>1e-12 and np.std(score)>1e-12 else None
        regrets.append(dict(state_id=state,kind=a['kind'],
                            split=a['split'],instance=a['instance'],assignment=a['assignment'],
                            factory=a['factory'],seed=a['seed'],full_enumeration=full,
                            a_regret=a['result']['Cmax']-best,
                            b_regret=b['result']['Cmax']-best,
                            a_Cmax=a['result']['Cmax'],b_Cmax=b['result']['Cmax'],
                            legal_count=a['legal_count'],enumerated=a['sampled_count'],
                            a_top3=top3(a['action']['alternative_id']),
                            b_top3=top3(b['action']['alternative_id']),
                            a_prob_score_corr=corr('a_prob'),b_prob_score_corr=corr('b_prob')))
    bymode=defaultdict(list)
    for r in orders:bymode[(r['arm'],r['order'])].append(r)
    b0={(x['split'],x['instance'],x['assignment'],x['factory'],x['seed'],x['arm']):x
        for x in orders if x['order']=='B0'}
    b0_equal=0
    for x in div:
        for arm,label in ((ARMS[0],'a_result'),(ARMS[1],'b_result')):
            key=(x['split'],x['instance'],x['assignment'],x['factory'],x['seed'],arm)
            z=b0[key]
            if z['Cmax']!=x[label]['Cmax'] or z['schedule']!=x[label]['schedule']:
                raise AssertionError('B0 diagnostics changed frozen greedy schedule')
            b0_equal+=1
    order_stats={}
    for arm in ARMS:
        baseline={(x['instance'],x['assignment'],x['factory'],x['seed']):x
                  for x in bymode[arm,'B0']}
        for mode in ('B0','B1','B2','B3'):
            rows=bymode[arm,mode]
            deltas=[x['Cmax']-baseline[x['instance'],x['assignment'],x['factory'],x['seed']]['Cmax']
                    for x in rows]
            order_stats[f'{arm}_{mode}']=dict(count=len(rows),mean_Cmax=_mean(rows,'Cmax'),
                mean_delta=float(np.mean(deltas)),better=sum(x<0 for x in deltas),
                worse=sum(x>0 for x in deltas),same=sum(x==0 for x in deltas),
                mean_active_wait=_mean(rows,'active_wait_time'),mean_PASS=_mean(rows,'PASS'))
    system_mode=defaultdict(list)
    for r in orders:
        key=(r['split'],r['instance'],r['assignment'],r['seed'],r['arm'],r['order'])
        system_mode[key].append(r['Cmax'])
    global_modes={k:max(v) for k,v in system_mode.items()}
    order_global={}
    for arm in ARMS:
        for mode in ('B0','B1','B2','B3'):
            vals=[(k,v) for k,v in global_modes.items() if k[4]==arm and k[5]==mode]
            diffs=[v-global_modes[k[:5]+('B0',)] for k,v in vals]
            order_global[f'{arm}_{mode}']=dict(count=len(vals),
                mean_global_Cmax=float(np.mean([v for _,v in vals])),
                mean_delta=float(np.mean(diffs)),
                improved=sum(x<0 for x in diffs),degraded=sum(x>0 for x in diffs),
                same=sum(x==0 for x in diffs))
    complete_baseline=defaultdict(lambda:defaultdict(list))
    complete_records=defaultdict(lambda:defaultdict(list))
    for x in div:
        key=(x['split'],x['instance'],x['assignment'],x['seed'])
        complete_baseline[key]['A'].append(x['a_result']['Cmax'])
        complete_baseline[key]['B'].append(x['b_result']['Cmax'])
        complete_records[key]['A']+=x['a_result']['schedule']['records']
        complete_records[key]['B']+=x['b_result']['schedule']['records']
    globals_=[dict(split=k[0],instance=k[1],assignment=k[2],seed=k[3],
                   A=max(v['A']),B=max(v['B'])) for k,v in complete_baseline.items()]
    from model.records import Schedule,ScheduleRecord
    from validation.consistency import check_schedule
    global_checked=0
    for k,byarm in complete_records.items():
        case=next(c for c in m['cases'] if c['split']==k[0] and c['instance']==k[1] and c['assignment']==k[2])
        instance,assignment,_=get_case(case)
        for arm,label in (('A','A'),('B','B')):
            records=tuple(ScheduleRecord(**r) for r in sorted(byarm[arm],key=lambda x:x['stage_id']))
            cmax=max(x.end for x in records)
            schedule=Schedule(instance.digest,assignment,records,True,cmax)
            check_schedule(instance,schedule).require_valid()
            if cmax!=max(complete_baseline[k][arm]):
                raise AssertionError('Global Cmax mismatch')
            global_checked+=1
    audit_action=read(dest/'counterfactual_audit.json')
    sample_audit=read(dest/'sampled_advantage_audit.json')
    credit_rows=list(jsonl(dest/'credit_counterfactual.jsonl.gz'))
    rollout_budget=dict(first_divergence_A_B=2*len(div),
                        state_scans=len(div),
                        action_common= len(cf),
                        action_own=len(list(jsonl(dest/'own_suffix.jsonl.gz'))),
                        station_orders=len(orders),
                        priority_branches=2*len(conflict),
                        critic_MC=read(dest/'critic_mc_audit.json')['rollouts'],
                        diagnostic_sampled_episodes=sample_audit['sampled_episodes'],
                        credit_counterfactual=sum(x['enumerated'] for x in credit_rows),
                        d3qn_action_common=len(d3qn_cf))
    rollout_budget['total']=sum(rollout_budget.values())
    rollout_budget['cap']=m['total_rollout_cap']
    if rollout_budget['total']>rollout_budget['cap']:
        raise AssertionError('Predeclared complete-rollout cap exceeded')
    rollout_budget['timing_scope']='per-complete suffix wall_seconds retained for first divergence, action, own suffix, station order, priority and Critic MC; scan/sample/C3 timing not individually recorded, disclosed'
    write(dest/'budget.json',rollout_budget)
    failures=dict(action=audit_action['failures'],
                  conflict=read(dest/'conflict_audit.json')['skipped'],
                  d3qn=d3qn['blocked'],d3qn_action=d3qn_cf_audit['blocked'],
                  no_first_divergence=[{k:x[k] for k in ('split','instance','assignment','factory','seed')}
                                       for x in div if not x['found']])
    write(dest/'failures_and_unaligned.json',failures)
    write(dest/'schedule_audit.json',dict(all_complete_valid=all(x['result']['valid'] for x in d3qn_cf),
        independent_global_schedules=global_checked,
        complete_rollouts=rollout_budget['total'],local_independent_checker='validation.consistency.check_schedule',
        before_after_protected_sha=verify(m)))
    from pathlib import Path
    source_files=[*Path(__file__).parent.glob('*.py'),
                  Path(__file__).resolve().parents[2]/'formal_benchmark/run_rp6_diagnostics.py',
                  Path(__file__).resolve().parents[2]/'tests/test_rp6_diagnostics.py']
    write(dest/'source_versions.json',{p.relative_to(Path(__file__).resolve().parents[2]).as_posix():sha256(p)
                                      for p in source_files})
    examples={'beneficial_PASS':None,'harmful_PASS':None,
              'slower_combination':None,'long_path_order':None}
    bydetail={x['state_id']:x for x in details}
    for r in regrets:
        state=r['state_id'];rows=groups[state];best=min(x['result']['Cmax'] for x in rows)
        passes=[x for x in rows if x['action']['kind']=='PASS']
        starts=[x for x in rows if x['action']['kind']=='START']
        if passes and starts:
            pp=passes[0]['result']['Cmax'];ss=min(x['result']['Cmax'] for x in starts)
            if pp<ss and examples['beneficial_PASS'] is None:examples['beneficial_PASS']=state
            if pp>ss and examples['harmful_PASS'] is None:examples['harmful_PASS']=state
        selected=next(x for x in rows if x['b_choice'])
        info=next((x for x in bydetail[state]['actions']
                   if x['alternative_id']==selected['action']['alternative_id']),None)
        if info and 'duration' in info and selected['result']['Cmax']>best and info['duration']>info['earliest_same_stage_duration']:
            if examples['slower_combination'] is None:examples['slower_combination']=state
        if info and selected['result']['Cmax']>best:
            other=[x for x in bydetail[state]['actions'] if x.get('longest_remaining_path',0)>
                   info.get('longest_remaining_path',0)]
            if other and examples['long_path_order'] is None:examples['long_path_order']=state
    extremes=sorted(regrets,key=lambda x:x['b_Cmax']-x['a_Cmax'])
    if extremes:
        examples['largest_B_improvement']=extremes[0]['state_id']
        examples['largest_B_degradation']=extremes[-1]['state_id']
    case_dir=dest/'resource_conflict_cases';case_dir.mkdir(exist_ok=True)
    for label,state in examples.items():
        if state is None:continue
        write(case_dir/f'{label}.json',dict(state=bydetail[state],counterfactuals=groups[state],
                                           conditional_regret=next(x for x in regrets if x['state_id']==state)))
    local_b0={(x['split'],x['instance'],x['assignment'],x['factory'],x['seed'],x['arm']):x['Cmax']
              for x in orders if x['order']=='B0'}
    all_degradations=dict(action=[x for x in regrets if x['b_regret']>x['a_regret']],
                          order=[dict(split=x['split'],instance=x['instance'],assignment=x['assignment'],
                                      factory=x['factory'],seed=x['seed'],arm=x['arm'],order=x['order'],
                                      baseline_Cmax=local_b0[x['split'],x['instance'],x['assignment'],x['factory'],x['seed'],x['arm']],
                                      changed_Cmax=x['Cmax'])
                                 for x in orders if x['order']!='B0' and
                                 x['Cmax']>local_b0[x['split'],x['instance'],x['assignment'],x['factory'],x['seed'],x['arm']]],
                          global_system=[x for x in globals_ if x['B']>x['A']])
    write(dest/'all_degradations.json',all_degradations)
    summary=dict(base_commit=m['base_commit'],cases=len(m['cases']),local_pairs=len(div),
                 first_divergences=sum(x['found'] for x in div),
                 b0_exact_schedule_matches=b0_equal,
                 selected_conflict=action_audit['selected_conflict'],
                 selected_control=action_audit['selected_control'],
                 counterfactual_rollouts=len(cf),counterfactual_states=len(groups),
                 action_regret=regrets,examples=examples,
                 mean_a_regret=_mean(regrets,'a_regret'),mean_b_regret=_mean(regrets,'b_regret'),
                 a_optimal_hits=sum(x['a_regret']==0 for x in regrets),
                 b_optimal_hits=sum(x['b_regret']==0 for x in regrets),
                 full_enum_states=sum(x['full_enumeration'] for x in regrets),
                 a_top3_hits=sum(x['a_top3'] is True for x in regrets),
                 b_top3_hits=sum(x['b_top3'] is True for x in regrets),
                 mean_a_prob_score_corr=float(np.mean([x['a_prob_score_corr'] for x in regrets if x['a_prob_score_corr'] is not None])) if any(x['a_prob_score_corr'] is not None for x in regrets) else None,
                 mean_b_prob_score_corr=float(np.mean([x['b_prob_score_corr'] for x in regrets if x['b_prob_score_corr'] is not None])) if any(x['b_prob_score_corr'] is not None for x in regrets) else None,
                 order=order_stats,order_global=order_global,conflict_pairs=len(conflict),
                 conflict_positive_loss=sum(x['L_coord']>0 for x in conflict),
                 mean_coord_loss=_mean(conflict,'L_coord'),
                 d3qn=d3qn,d3qn_action_cf=dict(comparable=len(d3qn_cf),
                                               blocked=len(d3qn_cf_audit['blocked']),
                                               mean_delta=_mean(d3qn_cf,'delta')),reward=reward,
                 budget=rollout_budget,
                 primary_global=globals_,
                 primary_global_mean_A=_mean(globals_,'A'),
                 primary_global_mean_B=_mean(globals_,'B'),
                 independent_global_checked=global_checked,
                 all_complete_valid=(all(x['a_result']['valid'] and x['b_result']['valid'] for x in div)
                                     and all(x['result']['valid'] for x in cf)
                                     and all(x['valid'] for x in orders)
                                     and all(x['original']['result']['valid'] and x['alternate']['result']['valid']
                                             for x in conflict)
                                     and all(x['result']['valid'] for x in d3qn_cf)))
    write(dest/'summary.json',summary)
    lines=['# RP6机制诊断总报告','','## 运行范围与证据层级',
           f'固定基线 `{m["base_commit"]}`；{len(m["cases"])}个实例×分配组合、{len(div)}个工厂×种子同前缀A/B配对。',
           f'首次非强制分歧 {summary["first_divergences"]}/{len(div)}；按预注册规则取竞争状态{action_audit["selected_conflict"]}、非竞争对照{action_audit["selected_control"]}。',
           f'完整候选反事实{len(cf)}次、站序完整排程{len(orders)}次、共享资源优先权{len(conflict)*2}次、Critic MC {read(dest/"critic_mc_audit.json")["rollouts"]}次；连同基线、扫描和采样总计{rollout_budget["total"]}/{rollout_budget["cap"]}次。全部完整排程独立合法性：{summary["all_complete_valid"]}；跨厂组合独立复核{global_checked}套；B0与基线逐阶段排程精确一致{b0_equal}条。',
           '',
           '## Q1 动作排序（条件性共同后续策略）',
           f'按枚举集合的平均行动后悔值：A={summary["mean_a_regret"]:.3f}、B={summary["mean_b_regret"]:.3f}；选中并列最优 A={summary["a_optimal_hits"]}/{len(regrets)}、B={summary["b_optimal_hits"]}/{len(regrets)}。仅对冻结A greedy续策、枚举动作集合及这些可达状态成立。',
           f'完整枚举状态{summary["full_enum_states"]}/{len(regrets)}；截断状态按预注册8动作规则取样，不能把枚举集合最优说成全合法集最优。完整枚举且>=3动作的Top-3命中A/B={summary["a_top3_hits"]}/{summary["b_top3_hits"]}；逐状态概率与负Cmax相关系数均值A/B={summary["mean_a_prob_score_corr"]}/{summary["mean_b_prob_score_corr"]}（可计算状态）。',
           f'主诊断集同分配完整系统A/B全局Cmax均值：{summary["primary_global_mean_A"]:.3f}/{summary["primary_global_mean_B"]:.3f}。这是训练/验证源上的诊断重放，不是新独立测试。',
           f'具体机制案例：{examples}。完整共同前缀、动作和合法后续排程在resource_conflict_cases/。未出现的类别明确为None，不补造。',
           '',
           '## Q2 站序与共享资源协调',
           '|arm / order|工厂平均Cmax|相对B0均值|改善/退化/相同|',
           '|---|---:|---:|---:|']
    for key,v in order_stats.items():
        lines.append(f'|{key}|{v["mean_Cmax"]:.3f}|{v["mean_delta"]:+.3f}|{v["better"]}/{v["worse"]}/{v["same"]}|')
    lines += ['','完整系统（各厂最大Cmax）的站序配对：','',
              '|arm / order|平均全局Cmax|相对B0|改善/退化/相同|',
              '|---|---:|---:|---:|']
    for key,v in order_global.items():
        lines.append(f'|{key}|{v["mean_global_Cmax"]:.3f}|{v["mean_delta"]:+.3f}|{v["improved"]}/{v["degraded"]}/{v["same"]}|')
    lines += [f'共享资源两条合法优先路径{len(conflict)}对，原先顺序有正条件性损失{summary["conflict_positive_loss"]}对，平均L_coord={summary["mean_coord_loss"] if conflict else "N/A"}。',
              f'D3QN同物理状态兼容{d3qn["compatible"]}/{d3qn["states"]}；其中同物理状态D3QN START经合法提前PASS再由A共同续策可执行{len(d3qn_cf)}条，{len(d3qn_cf_audit["blocked"])}条因全厂WAIT/当前轮次不可映射而不比较；条件性Cmax差均值={_mean(d3qn_cf,"delta")}。只比较动作覆盖/同续策，不将Q值与PPO概率对比，也不把PASS当WAIT。',
              '站序改变会造成冻结策略观测分布偏移；B1-B3只是诊断反事实，不是已训练的新算法。',
              '',
              '## Q3 回报和信用分配',
              f'终局C0非零微决策比例{reward["C0_nonzero_ratio"]:.4f}；离线物理时间增量C1比例{reward["C1_nonzero_ratio"]:.4f}。同一完整轨迹两者总和均为 -Cmax/Tref。',
              f'冻结Critic对成对随机续策MC均值的MAE={reward["critic_MAE"]:.4f}、RMSE={reward["critic_RMSE"]:.4f}；MC样本非精确真值。',
              f'按实例聚类的描述性MAE 95% bootstrap区间={reward["critic_cluster_MAE_95pct"]}；A/B explained variance={reward["critic_strata"][ARMS[0]]["explained_variance"]:.3f}/{reward["critic_strata"][ARMS[1]]["explained_variance"]:.3f}。本次MC晚期状态0，不能外推到终局附近。',
              f'诊断采样rollout的同状态CF配对{reward["matched_full_mass"]}条，raw优势与CF方向一致比例={reward["direction_agreement"]}；false positive={reward["false_positive"]}、有益PASS false negative={reward["false_negative_beneficial_PASS"]}。',
              f'raw与fixed_active_normalized优势符号改变{reward["raw_to_fixed_sign_changes"]}条；与CF优势的Pearson={reward["cf_raw_advantage_pearson"]}，样本量小且条件性续策不同，不作为训练失败的因果证据。',
              '实际代码为gamma=1回合回报、old Critic状态价值与fixed_active_normalized；没有GAE。该诊断采样轨迹不是历史RP5训练buffer，无法直接反推出当时每个未保存状态的优势。',
              '',
              '## 证据界限与RP7',
              '|结论|证据级别|',
              '|---|---|',
              '|站序使先站START即时占用共享资源并刷新后站掩码|源码事实及真实EventEnv重放|',
              '|同状态换动作或换站序可改变Cmax|冻结后续策略下的条件性反事实|',
              '|RP5质量退化唯一由Actor、站序或稀疏奖励造成|仍未知；本轮无法唯一归因|',
              '|增量奖励可提高正式模型表现|未证明；本轮没有重训|',
              '',
              '下一轮RP7建议只对**工作站轮次优先权**做单变量受控训练：保持原31维Actor/Critic、原终局奖励与PPO更新，先用本轮隔离OrderMixin中的B2轮换作为预注册干预，复制到独立lower/rp7_order_env.py；在训练入口仅替换站序环境类，保持模型初值、训练实例、预算、验证规则相同。先验证动作覆盖与合法性，再在全新冻结测试集比较B0/B2。B2在本轮冻结策略下的收益较小且存在退化，不保证重训后有效。不要同时改奖励或Actor输入；若验证无稳定收益即停止该方向。',
              '',
              '全部动作、日历、排程、失败与退化记录在本目录jsonl.gz/CSV；本报告的平均值只描述相关配对单元，不把同轨迹状态当独立样本。真实suffix wall_seconds逐结果保留；扫描、诊断采样与C3分支未逐条计时，是本轮计时归档限制，不可据此比较算法速度。',
              '']
    (dest/'RP6_机制诊断总报告.md').write_text('\n'.join(lines),encoding='utf-8')
    paths=[p for p in dest.rglob('*') if p.is_file() and p.name!='sha_manifest.json']
    write(dest/'sha_manifest.json',{p.relative_to(dest).as_posix():sha256(p) for p in sorted(paths)})
    return str(dest/'RP6_机制诊断总报告.md')
