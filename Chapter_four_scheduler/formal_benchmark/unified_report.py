"""Record-derived diagnostics and descriptive F0-RP2 precheck report."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
import platform
import statistics
import sys
import numpy as np
from model import load_instance
from .unified import ROOT,RP1,OUT,read,write,jsonl


def union_length(intervals):
    end=None;total=0
    for start,stop in sorted(intervals):
        if stop<=start:continue
        if end is None or start>end:total+=stop-start;end=stop
        elif stop>end:total+=stop-end;end=stop
    return total


def stage_diagnostics(instance,result):
    q={q.id:q for q in instance.alternatives};stages={s.id:s for s in instance.stages}
    records={r['stage_id']:r for r in result['schedule']['records']};orders={o.id:o for o in instance.orders}
    factories={};details=[]
    for fid,run in result['factory_runs'].items():
        durations=[];minimum=[];modes=[];stage_rows=[];resource_time=Counter()
        buckets={}
        for occupancy in run['occupations']:
            key=(occupancy['resource']['kind'],occupancy['resource']['id'])
            buckets.setdefault(key,[]).append(occupancy)
            resource_time[key[0]]+=occupancy['end']-occupancy['start']
        for record in run['records']:
            s=stages[record['stage_id']];alt=q[record['chosen_alternative_id']]
            shortest=min(x.duration for x in instance.alternatives if x.stage_id==s.id and x.factory_id==fid)
            ready=max([orders[s.order_id].release_time]+[records[p]['end'] for p in s.predecessors])
            keys=[('STATION',alt.station_id)]+[('OBJECT',g) for g in s.object_ids]
            if alt.worker_id:keys.append(('WORKER',alt.worker_id))
            if alt.robot_id:keys.append(('ROBOT',alt.robot_id))
            blockers=[(max(ready,o['start']),min(record['start'],o['end'])) for key in keys for o in buckets.get(key,[]) if o['stage_id']!=s.id]
            blocked=union_length(blockers)
            row=dict(stage_id=s.id,order_id=s.order_id,alternative_id=alt.id,mode=alt.mode,
                     station_id=alt.station_id,worker_id=alt.worker_id,robot_id=alt.robot_id,
                     start=record['start'],end=record['end'],duration=alt.duration,shortest_in_assigned_factory=shortest,
                     chosen_duration_excess=alt.duration-shortest,predecessors=s.predecessors,object_ids=s.object_ids,
                     precedence_ready=ready,ready_to_start_wait=record['start']-ready,
                     chosen_resource_busy_union_during_wait=blocked,
                     chosen_resource_free_time_during_wait=record['start']-ready-blocked)
            # Free fragments do not prove an earlier continuous duration was feasible.
            stage_rows.append(row);details.append(dict(factory_id=fid,**row))
            durations.append(alt.duration);minimum.append(shortest);modes.append(alt.mode)
        decisions=run.get('decisions',[])
        if decisions and 'action_kind' in decisions[0]:
            # MAPPO cycles stations; PASS itself is not a global WAIT.
            n=sum(s.factory_id==fid for s in instance.stations);active=[]
            for at in range(0,len(decisions),n):
                group=decisions[at:at+n]
                if any(d.get('global_advance') for d in group) and any(d.get('action_kind')=='PASS' and any(d.get('mask',[])[1:]) for d in group):
                    active.append(sum(d['dt'] for d in group))
            wait_count=sum(d.get('global_advance',False) for d in decisions)
            pass_count=sum(d.get('action_kind')=='PASS' for d in decisions)
            active_count=len(active);active_time=sum(active)
            semantics='MAPPO full station round advances with at least one legal-start PASS in that round'
        else:
            wait_count=sum(d.get('kind')=='WAIT' for d in decisions);pass_count=0
            active_count=sum(d.get('active_wait',False) for d in decisions)
            active_time=sum(d['next_time']-d['time'] for d in decisions if d.get('active_wait',False))
            semantics='D3QN: legal global START exists; DE: chosen candidate START exists; original flags preserved'
        factories[fid]=dict(Cmax=run['Cmax'],bottleneck=run['Cmax']==result['Cmax'],
                            orders=sorted({stages[x['stage_id']].order_id for x in run['records']}),stages=len(stage_rows),
                            selected_duration_sum=sum(durations),sum_stage_minimum_in_assigned_factory=sum(minimum),
                            candidate_excess_sum=sum(durations)-sum(minimum),modes=dict(Counter(modes)),
                            resource_time=dict(resource_time),ready_wait_sum=sum(x['ready_to_start_wait'] for x in stage_rows),
                            chosen_busy_wait_union_sum=sum(x['chosen_resource_busy_union_during_wait'] for x in stage_rows),
                            chosen_free_fragments_sum=sum(x['chosen_resource_free_time_during_wait'] for x in stage_rows),
                            global_WAIT_count=wait_count,local_PASS_count=pass_count,active_WAIT_count=active_count,
                            active_WAIT_elapsed=active_time,active_wait_semantics=semantics,
                            execution_order=[r['stage_id'] for r in sorted(run['records'],key=lambda r:(r['start'],r['end'],r['stage_id']))])
    return dict(Cmax=result['Cmax'],assignment=result['schedule']['assignments']['order_to_factory'],factories=factories,stages=details,
                notes='Duration excess is descriptive; shortest candidates can conflict. Summed waits double count concurrent stages. Free fragments are not guaranteed feasible starts.')


def csv_file(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json_value(v) for k,v in r.items()})


def json_value(value):
    if isinstance(value,(dict,list,tuple)):
        import json
        return json.dumps(value,ensure_ascii=False,separators=(',',':'))
    return value


def table(head,rows):
    return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+
                     ['|'+'|'.join(map(str,r))+'|' for r in rows])


def profile(path):
    i=load_instance(path)
    return dict(path=str(Path(path).resolve().relative_to(ROOT)),id=i.id,orders=len(i.orders),stages=len(i.stages),
                factories=len(i.factories),factory_resources=[dict(factory=f.id,workers=len(f.worker_ids),robots=len(f.robot_ids),stations=len(f.station_ids)) for f in i.factories],
                release_times=sorted({o.release_time for o in i.orders}),duration_range=[min(q.duration for q in i.alternatives),max(q.duration for q in i.alternatives)])


def build_report():
    protocol=read(OUT/'protocol.json');runs=list(jsonl(OUT/'runs.jsonl.gz'));stats=read(OUT/'statistics.json')
    write(OUT/'training_configs.json',dict(
        historical_H3_RP1_protocol=read(ROOT/'reports/P4_C03_H3_RP1/protocol.json'),
        historical_lower_quality=read(ROOT/'configs/l2_rp1_quality.json'),
        F0_D3QN_DE_protocol=read(RP1/'protocol.json'),
        H2_initialization_configs={str(s):read(ROOT/f'reports/P4_C03_H2/seed_{20261311+s-20261611}/config.json')
                                   for s in (20261611,20261612,20261613)}))
    indexed={x['algorithm']:x for x in stats};simple=[];factories=[];gaps=[]
    timed=list(jsonl(OUT/'isolated_timing.jsonl.gz')) if (OUT/'isolated_timing.jsonl.gz').exists() else []
    timed_by={(r['algorithm'],r['seed'],r['instance']):r for r in timed}
    for r in runs:
        flat={k:v for k,v in r.items() if k!='result'}
        if (r['algorithm'],r['seed'],r['instance']) in timed_by:
            flat['isolated_inference_s']=timed_by[(r['algorithm'],r['seed'],r['instance'])]['inference_s']
        simple.append(flat)
        for f,x in r['result']['factory_runs'].items():
            factories.append(dict(algorithm=r['algorithm'],seed=r['seed'],instance=r['instance'],factory=f,Cmax=x['Cmax'],
                                  bottleneck=x['Cmax']==r['Cmax'],stages=len(x['records']),idle=x['idle']))
    write(OUT/'per_seed_results.json',simple);csv_file(OUT/'per_seed_results.csv',simple);csv_file(OUT/'factory_Cmax.csv',factories)
    comparison=[]
    for case in [x['id'] for x in protocol['tests']]:
        row=dict(instance=case)
        for algorithm,s in indexed.items():
            x=next(r for r in s['per_instance'] if r['instance']==case)
            row[algorithm]=x['mean'];row[algorithm+'_std']=x['std_population'];row[algorithm+'_n']=x['n']
        comparison.append(row)
        for baseline in ('D3QN','DE'):
            p=row['PPO-MAPPO'];b=row[baseline]
            gaps.append(dict(instance=case,baseline=baseline,proposed_mean=p,baseline_mean=b,
                             gap_proposed_minus_baseline=p-b,proposed_improvement_pct=100*(b-p)/b))
    overall={a:s['mean_Cmax'] for a,s in indexed.items()}
    for baseline in ('D3QN','DE'):
        gaps.append(dict(instance='overall',baseline=baseline,proposed_mean=overall['PPO-MAPPO'],baseline_mean=overall[baseline],
                         gap_proposed_minus_baseline=overall['PPO-MAPPO']-overall[baseline],
                         proposed_improvement_pct=100*(overall[baseline]-overall['PPO-MAPPO'])/overall[baseline]))
    write(OUT/'comparison.json',comparison);csv_file(OUT/'comparison.csv',comparison);write(OUT/'relative_gaps.json',gaps);csv_file(OUT/'relative_gaps.csv',gaps)
    regressions=[]
    for r in simple:
        if r['algorithm']!='PPO-MAPPO':continue
        for baseline in ('D3QN','DE'):
            b=next(x['mean'] for x in indexed[baseline]['per_instance'] if x['instance']==r['instance'])
            if r['Cmax']>b:regressions.append(dict(instance=r['instance'],proposed_seed=r['seed'],Cmax=r['Cmax'],baseline=baseline,baseline_seed_mean=b,gap=r['Cmax']-b))
    write(OUT/'performance_regressions.json',regressions)
    bank={x['id']:load_instance(ROOT/x['path']) for x in protocol['tests']}
    detailed=[dict(algorithm=r['algorithm'],seed=r['seed'],instance=r['instance'],
                   **stage_diagnostics(bank[r['instance']],r['result'])) for r in runs]
    write(OUT/'stage_diagnostics.json',detailed)
    stage_rows=[];resource_rows=[];choice_summary=[]
    for r in detailed:
        identity={k:r[k] for k in ('algorithm','seed','instance')}
        stage_rows.extend(dict(**identity,**s) for s in r['stages'])
        resource_rows.extend(dict(**identity,factory=f,Cmax=v['Cmax'],**v['resource_time']) for f,v in r['factories'].items())
    csv_file(OUT/'stage_records.csv',stage_rows);csv_file(OUT/'factory_resource_time.csv',resource_rows)
    for a in indexed:
        group=[r for r in detailed if r['algorithm']==a]
        choice_summary.append(dict(algorithm=a,
            mean_selected_duration_sum=statistics.mean(sum(f['selected_duration_sum'] for f in r['factories'].values()) for r in group),
            mean_candidate_excess=statistics.mean(sum(f['candidate_excess_sum'] for f in r['factories'].values()) for r in group)))
    write(OUT/'candidate_choice_summary.json',choice_summary)
    decompositions=read(OUT/'gap_decomposition.json');decomp=[]
    for baseline in ('D3QN','DE'):
        rows=[x for x in decompositions if x['baseline']==baseline]
        item=dict(baseline=baseline,pair_comparisons=len(rows),
                           mean_total_gap=statistics.mean(r['gap_proposed_minus_baseline'] for r in rows),
                           mean_allocation_component_under_MAPPO=statistics.mean(r['allocation_effect_under_frozen_MAPPO'] for r in rows),
                           mean_lower_component_at_baseline_assignment=statistics.mean(r['lower_effect_at_baseline_assignment'] for r in rows))
        if baseline=='D3QN':
            item.update(reverse_mean_allocation_under_D3QN=statistics.mean(r['allocation_effect_under_D3QN'] for r in rows),
                        reverse_mean_lower_at_proposed_assignment=statistics.mean(r['lower_effect_at_proposed_assignment'] for r in rows))
        decomp.append(item)
    write(OUT/'gap_summary.json',decomp)
    old=read(ROOT/'reports/P4_C03_H3_RP1/protocol.json');distribution=[]
    for name in old['splits']['train']:
        base=ROOT/('reports/P4_C03_H3_RP1' if name.startswith('rp1_') else 'reports/P4_C03_H2')
        distribution.append(dict(split='historical_upper_train',**profile(base/'instances'/(name+'.json'))))
    for p in sorted((ROOT/'reports/P4_C03_L2_RP1/quality/instances').glob('*.json')):
        distribution.append(dict(split='historical_lower_archive_train_or_heldout',**profile(p)))
    for x in protocol['tests']:distribution.append(dict(split='F0_precheck',**profile(ROOT/x['path'])))
    write(OUT/'distribution_profiles.json',distribution)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5));x=np.arange(3);width=.24
    for k,algorithm in enumerate(('PPO-MAPPO','D3QN','DE')):
        means=[r[algorithm] for r in comparison];std=[r[algorithm+'_std'] for r in comparison]
        bars=ax.bar(x+(k-1)*width,means,width,yerr=std,capsize=3,label=f'{algorithm} (n={indexed[algorithm]["seed_count"]})')
        ax.bar_label(bars,labels=[f'{v:.2f}' for v in means],padding=3,fontsize=8)
    ax.set_xticks(x,['f0_test_1','f0_test_2','f0_test_3']);ax.set_ylabel('Actual global Cmax (lower is better)')
    ax.set_title('Unified precheck: frozen weights / archived DE search')
    ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.text(.5,-.2,'Bars: mean across actual seeds; error bars: population SD. No seed duplication.',transform=ax.transAxes,ha='center',fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'Cmax_comparison.png',dpi=160,bbox_inches='tight');fig.savefig(OUT/'Cmax_comparison.svg',bbox_inches='tight');plt.close(fig)
    comparisons_table=table(['实例','PPO–MAPPO（3个上层种子）','D3QN（2个种子）','DE（2个种子）'],
            [[r['instance']]+[f"{r[a]:.2f} ± {r[a+'_std']:.2f}" for a in ('PPO-MAPPO','D3QN','DE')] for r in comparison]+
            [['平均Cmax']+[f"{indexed[a]['mean_Cmax']:.2f} ± {indexed[a]['std_seed_mean_population']:.2f}" for a in ('PPO-MAPPO','D3QN','DE')]])
    individual_table=table(['算法','seed','test_1','test_2','test_3','三实例均值'],
            [[a,s]+[next(r['Cmax'] for r in simple if r['algorithm']==a and r['seed']==s and r['instance']==case['id']) for case in protocol['tests']]+
             [f"{next(x['mean'] for x in indexed[a]['per_seed'] if x['seed']==s):.2f}"]
             for a in indexed for s in sorted({r['seed'] for r in simple if r['algorithm']==a})])
    timing=[]
    for a in indexed:
        for s in sorted({r['seed'] for r in simple if r['algorithm']==a}):
            rows=[r for r in simple if r['algorithm']==a and r['seed']==s]
            if a=='PPO-MAPPO':
                model=next(r for r in protocol['proposed'] if r['seed']==s)
                train=model['upper_continuation_training_s'];scope='仅上层继续训练240回合含验证；H2和MAPPO预训练耗时未归档'
            elif a=='D3QN':
                model=next(r for r in protocol['d3qn'] if r['seed']==s);train=sum(model['original_training_s'].values())
                scope='下层300+上层240，含周期验证，初始验证不在计时内'
            else:train=None;scope='无神经训练；报告原PR12完整搜索计时'
            timing.append(dict(algorithm=a,seed=s,known_training_s=train,training_scope=scope,
                               mean_single_inference_s=statistics.mean(r.get('isolated_inference_s',r['inference_s']) for r in rows) if a!='DE' else None,
                               inference_timing_source='separate sequential timing pass' if timed and a!='DE' else 'original primary execution/archive',
                               mean_original_search_s=statistics.mean(r['search_s'] for r in rows) if a=='DE' else None))
    write(OUT/'timing_summary.json',timing)
    timing_table=table(['算法','seed','可核实训练秒数','单次完整推断均值秒','原完整搜索均值秒'],
            [[r['algorithm'],r['seed'],'未记录/不适用' if r['known_training_s'] is None else f"{r['known_training_s']:.3f}",
              '不适用' if r['mean_single_inference_s'] is None else f"{r['mean_single_inference_s']:.4f}",
              '不适用' if r['mean_original_search_s'] is None else f"{r['mean_original_search_s']:.3f}"] for r in timing])
    gaps_text='；'.join(f"相对{x['baseline']}差{x['gap_proposed_minus_baseline']:+.2f}，改善率{x['proposed_improvement_pct']:+.2f}%" for x in gaps if x['instance']=='overall')
    decomposed_table=table(['对照','平均PPO减对照差距','MAPPO固定时的分厂分量','对照分配下的厂内策略分量'],
            [[r['baseline']]+[f"{r[k]:+.3f}" for k in ('mean_total_gap','mean_allocation_component_under_MAPPO','mean_lower_component_at_baseline_assignment')] for r in decomp])
    choice_table=table(['算法','平均所选候选总工时','相对各已分配厂最短候选的平均超额'],
                       [[r['algorithm'],f"{r['mean_selected_duration_sum']:.3f}",f"{r['mean_candidate_excess']:.3f}"] for r in choice_summary])
    worse=any(overall['PPO-MAPPO']>overall[b] for b in ('D3QN','DE'))
    suggestion=('建议先暂停把现有冻结权重直接扩展为正式优越性实验，另立训练/验证协议开展针对性的算法或训练域检查；本轮只归档诊断，不改权重、不调参。可以继续扩展统一评测工具和独立实例，但不宜将当前性能称为已验证优势。'
                if worse else '本轮未发现总体排名劣势，可继续扩展正式对比协议和全新独立测试集；仍须控制训练数据、预算和种子，不依据这三个实例继续调参。')
    selected_table=table(['上层seed','历史验证最佳回合','原验证平均Cmax','配套下层'],
                          [[m['seed'],m['selection']['episode'],f"{m['selection']['mean']:.3f}",'L2-RP1 seed20261251 final'] for m in protocol['proposed']])
    report=f'''# P4-C04-F0-RP2：统一评测预检报告

本轮是已使用过F0实例的算法性能预检，不是最终论文独立测试，也不是等训练数据/算力的正式优越性实验。未重新训练任何模型，未修改D3QN网络、DE参数或编码，未运行新的DE搜索；正式分数完全保留预定权重/旧搜索自身的结果。

## 先固定模型，再执行测试

Proposed采用H2真实反馈框架，选择H3-RP1的upper_only验证最佳，三个独立上层种子共享原L2-RP1 seed51末下层。逐条核对原validation.jsonl.gz的mean与实际记录，依原严格下降/最早同分规则得到检查点；同时在原六例验证集实际重放，全部复现历史均值，特征及候选映射兼容，无需退回H2旧权重。未使用A/B/C交替或瓶颈采样模型。协议及SHA在任何F0成绩生成前固定于protocol.json。

{selected_table}

D3QN固定PR12两个种子的upper_best.pt/lower_best.pt，不改其全局单智能体Stage–Alternative/WAIT机制。DE仅复用PR12两个种子、每例24个体20代504评价的旧结果；六份原评价日志共3024次逐项核实历史最佳、目标值、最佳向量与完整排程，并用原解码器只解码最佳向量一次，和旧记录完全一致，未重新搜索。

## 统一结果

{comparisons_table}

各实例“±”是该算法实际种子间总体标准差；平均Cmax行的“±”是每个种子三实例均值之间的总体标准差。Proposed的3个上层种子共享同一份下层权重，不是3个完全独立下层训练。没有重复结果凑齐DE/D3QN的第三个种子，加载复测不增加n。

{individual_table}

PPO–MAPPO平均真实Cmax为**{overall['PPO-MAPPO']:.3f}**；{gaps_text}。改善率定义为(对照均值−Proposed均值)/对照均值，负值表示Proposed较差。逐实例和全部种子结果保留于CSV/JSON；不能用每例最优种子替代算法均值。

![Cmax预检对比](Cmax_comparison.png)

## 可行性、重复性与冻结

三算法全部21个主结果（9/6/6）经过同一validation/consistency.py对原始JSON独立检查，实际Cmax取最终阶段最大结束时间；所有订单、DAG、释放时刻、人机/工位/对象互斥、合法候选与完成性均通过，可行率均100%。另外15次重新加载复测结果完全相同，不作为额外种子；D3QN的完整结果与PR12归档best输出经JSON容器规范化后逐字段一致。所有前缀检查只含已分配订单。源JSON没有重新生成、调整资源或工时。

首次运行因内存元组与JSON数组的比较格式不同触发归档适配异常，已修正只比较相同JSON表示，不改变任何动作或数值；首次9个PPO主结果、错误日志保留于attempt_01，未合并到正式种子统计。正式执行无调度失败。独立计时再执行的15个结果也与主结果一致，不增加种子数量。

冻结文件及现有算法源码执行前后SHA256完全相同，见freeze_audit.json。原独立检查器针对最终记录，不是完整trace审计器或最优性证明器。完整主排程、事件、资源占用、前缀及重新加载排程分别保存在runs.jsonl.gz、repeat_runs.jsonl.gz；DE完整旧日志通过路径和SHA保留引用，不重复伪造为新搜索。

## 差距来源：受控重放及阶段证据

事先约定对所有Proposed与对照种子组合进行固定分配重放，不挑有利种子：保留MAPPO，分别执行Proposed原分配和对照原分配；另保留每个D3QN下层，执行Proposed原分配。原实例与权重不变，所有重放独立检查，只作事后诊断，不替换主表。

{decomposed_table}

上表为参考依赖的精确恒等分解：PPO总差距=[MAPPO(PPO分配)−MAPPO(对照分配)]+[MAPPO(对照分配)−对照原排程]。正分量增加Proposed劣势，负分量抵消；这不证明某分配在所有厂内算法下普遍较好。相对D3QN，固定MAPPO参考下分厂分量为{decomp[0]['mean_allocation_component_under_MAPPO']:+.3f}、厂内分量为{decomp[0]['mean_lower_component_at_baseline_assignment']:+.3f}；换成固定D3QN参考，分厂分量为{decomp[0]['reverse_mean_allocation_under_D3QN']:+.3f}、厂内分量为{decomp[0]['reverse_mean_lower_at_proposed_assignment']:+.3f}。两种参考均支持当前订单分配是需要优先检查的来源，但厂内分量随分配而变号，不能声称MAPPO在所有同分配下都劣于D3QN。相对DE，DE分配交给MAPPO平均反而降低{abs(decomp[1]['mean_lower_component_at_baseline_assignment']):.3f}（仅该参考），所以本轮不支持把总体差距全部归咎于下层候选组合。反向参考及逐种子结果完整保留。重放沿用与上层终局完全相同的subset(all orders)尺度，避免直接投影原JSON时改变D3QN观测归一化。

stage_diagnostics.json按每厂记录所选工时总和、厂内最短候选总和、H/R/HR模式、真实起止、DAG可开始时刻、已选资源忙区间、PASS/WAIT和占用。工时超额说明存在较慢候选选择，但“全部最短”可能争用同一资源，不能视为可行最优解；等待可能同时重叠，不能直接相加解释全局Cmax。未做固定候选/固定顺序的完整因果干预，因此**人机组合与阶段排序/等待各自独立贡献仍未确认**，不凭最终Cmax强行断言哪个是唯一主因。所有逐种子对比及比对照均值更差的条目均保留于performance_regressions.json，无执行失败被隐藏。

{choice_table}

这些为实际阶段记录的描述量，条件是各算法自身分配。DE的平均工时超额更高但全局Cmax更低，说明本批记录不能用“是否总选最短工时”单独解释排名；仍需结合资源组合、并行与分厂。stage_records.csv保留全部434条主结果阶段记录（含前驱、对象组、H/R/HR及起止），factory_resource_time.csv为42个工厂结果的资源时间汇总，factory_Cmax.csv保留各厂Cmax。资源时间是占用量，不冒充利用率。

## 泛化和规模适应

三个规模为12/20/30阶段，全部策略可以完成合法调度，未发现本轮范围内的结构性规模拒绝。性能随规模和分配/候选变化，只有三个已接触实例，无法分离纯规模效应、工艺结构、异构资源和工时差异。distribution_profiles.json保留历史上层/下层实例与本轮静态分布；历史上层训练为全零释放时刻，本轮为0/1/2，上层与下层的训练任务分布也不同。D3QN使用同一F0配方的训练/验证兄弟实例，而Proposed为历史权重迁移，因此若有差距，只能称当前冻结系统的迁移表现，不能据此判定PPO算法本身劣于D3QN或否定所有跨规模能力。

## 时间与预算

{timing_table}

Proposed上表训练秒数只覆盖H3-RP1 upper_only继续训练含验证，早期H2初始化与MAPPO预训练没有归档秒数，**完整训练总耗时未知**，不得按0或文件修改时间补算。D3QN训练分层秒数见protocol.json，范围为原训练循环及周期验证。DE为原PR12实际搜索秒数，包含原评价与日志写入、当时并行资源竞争；不把本轮解码或复核时间当成搜索时间。

初次执行与部分单元测试并行，原始计时照常保留；上表使用所有回归进程结束后另行顺序执行的独立计时记录（isolated_timing.jsonl.gz），输出逐字段复现主结果，不替换分数。CPU单Torch线程；上层/模型的显式预加载单独计时，单次推断包括完整前缀重调度、环境执行和原路径内部检查。MAPPO协调器仍按原实现每个子排程加载下层，相关I/O在推断内；D3QN使用预加载Agent。两者是实际现有系统延迟，不是仅神经网络forward速度。训练、离线搜索与在线推断不能简单用一列时间宣称等算力公平。

## 下一步判断

{suggestion}

正式实验应预先统一训练域与验证选择、建立从未用于开发的新测试银行、记录共享预训练成本、扩大种子与规模，并区分完整系统推断和离线搜索成本。当前优先检查上层分配对训练域变化的适应，已有证据不足以要求重建事件内核或推翻整个下层MAPPO。本轮不据预检成绩调整已有模型或评价标准，也不宣称提出方法必须排名第一。

运行：`python -m formal_benchmark.run_unified_evaluation --prepare-only`固定历史选优和输入SHA；`python -m formal_benchmark.run_unified_evaluation`实际执行；回归结束后`python -m formal_benchmark.run_unified_evaluation --timing-only`执行独立计时。已存在对应归档时拒绝覆盖。回归测试见pytest.txt。源码版本与模型路径见protocol.json和source_versions.json。
'''
    (OUT/'统一评测报告.md').write_text(report,encoding='utf-8')
    from importlib.metadata import version
    write(OUT/'source_versions.json',dict(base_commit=protocol['base_commit'],current_change='evaluation wrappers only, no algorithm updates',
            models=protocol['proposed']+protocol['d3qn'],protected_sources={p:h for p,h in protocol['protected'].items() if p.endswith('.py')},
            python=sys.version,platform=platform.platform(),torch=version('torch'),numpy=version('numpy'),
            tianshou='local source snapshot 2.1.0; unchanged',scipy_optimizer='local pure-Python 2.0.0.dev0 snapshot; unchanged'))


def manifest():
    write(OUT/'manifest.json',[dict(path=p.relative_to(OUT).as_posix(),size=p.stat().st_size,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(OUT.rglob('*'))
            if p.is_file() and p.name!='manifest.json'])
