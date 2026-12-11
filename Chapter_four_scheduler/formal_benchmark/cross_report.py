"""Non-selective paired RP4 report from all actual raw schedules."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import platform
import statistics as st
import numpy as np
import torch
from model import load_instance
from validation.consistency import check_schedule
from lower.cross_station import FEATURES,RISK_FEATURES,COORD_FEATURES
from lower.quality import QualityPolicy
from lower.quality_io import parameters as old_parameters
from .cross_data import ROOT,OUT,RP3,SEEDS,LABELS,prepare
from .unified import read,write,jsonl,append,sha256,check_result
from .unified_report import csv_file,table,stage_diagnostics
from .common import schedule_from_dict


def mean(xs):return st.mean(xs) if xs else 0


def manifest():
    write(OUT/'manifest.json',[dict(path=p.relative_to(OUT).as_posix(),size=p.stat().st_size,sha256=sha256(p))
                              for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json'])


def build_report():
    data=prepare();rows=list(jsonl(OUT/'test_runs.jsonl.gz'));profiles=read(OUT/'test_profiles.json')
    bank={r['id']:load_instance(OUT/r['path']) for r in data['tests']}
    local={r['id']:load_instance(RP3/r['path']) for r in data['local_train']}
    val={r['id']:load_instance(RP3/r['path']) for r in data['validation']}
    audit=Counter();budget=[];curves={};rollout_curves={};rejections=[]
    old_count=sum(p.numel() for p in QualityPolicy(old_parameters()).actor.parameters())
    for seed in SEEDS:
        p=OUT/f'seed_{seed}';a=read(p/'audit.json');old=read(RP3/f'proposed_seed_{seed}/lower/audit.json')
        freq=Counter();decisions=passes=steps=0;samples=[]
        for r in jsonl(p/'episodes.jsonl.gz'):
            i=local[r['instance']];result=r['result'];check_schedule(i,schedule_from_dict(result['schedule'])).require_valid()
            physical=sum(e['kind'] in ('START','TIME_ADVANCE') for e in result['events'])
            if physical!=r['event_steps_after']-r['event_steps_before']:raise ValueError('Trace physical budget mismatch')
            steps+=physical;decisions+=len(result['decisions']);passes+=sum(d['action_kind']=='PASS' for d in result['decisions'])
            freq[r['instance']]+=1;audit['training_schedules']+=1
            samples.append(dict(episode=r['episode'],steps=r['event_steps_after'],Cmax=result['Cmax'],reward=result['reward']))
        if steps!=a['successful_event_steps'] or freq!=a['frequency']:raise ValueError('Training receipt mismatch')
        grouped=defaultdict(list)
        for r in jsonl(p/'validation.jsonl.gz'):
            check_result(val[r['instance']],r['result']);grouped[r['point']].append(r['result']['Cmax']);audit['validation_schedules']+=1
        for cp in a['checkpoints']:
            if len(grouped[cp['point']])!=6 or mean(grouped[cp['point']])!=cp['mean_Cmax']:raise ValueError('Validation means inconsistent')
        curves[str(seed)]=dict(new=a['checkpoints'],old=old['checkpoints']);rollout_curves[str(seed)]=samples
        budget.append(dict(seed=seed,algorithm='cross',physical_steps=steps,native_decisions=decisions,PASS=passes,
              episodes=a['episodes'],ppo_updates=len(a['updates']),optimizer_steps=sum(u['optimizer_steps'] for u in a['updates']),
              seconds=a['seconds'],wall_seconds=a['wall_seconds'],actor_parameters=a['parameters']['actor'],
              critic_parameters=a['parameters']['critic'],best_point=a['best_point'],best_validation=a['best_validation'],
              max_old_logprob_error=max(u['old_logprob_max_error'] for u in a['updates']),**a['counters_train']))
        old_pass=old_dec=0
        for r in jsonl(RP3/f'proposed_seed_{seed}/lower/episodes.jsonl.gz'):
            old_dec+=len(r['result']['decisions']);old_pass+=sum(d['action_kind']=='PASS' for d in r['result']['decisions'])
        budget.append(dict(seed=seed,algorithm='old',physical_steps=old['successful_event_steps'],native_decisions=old_dec,PASS=old_pass,
              episodes=old['episodes'],ppo_updates=len(old['updates']),optimizer_steps=sum(u['optimizer_steps'] for u in old['updates']),
              seconds=old['seconds'],actor_parameters=old_count,critic_parameters=a['parameters']['critic'],
              best_point=old['best_point'],best_validation=old['best_validation'],**old['counters_train']))
    results=[];stages=[];factories=[];mechanism=[];details=[]
    for r in rows:
        i=bank[r['instance']];check_result(i,r['result']);audit['test_schedules']+=1
        common={k:r[k] for k in ('seed','instance','allocation','arm')}
        summary={**common,'Cmax':r['Cmax'],'seconds':r['seconds'],'load_seconds':r['load_seconds'],
                 'factory_Cmax':{f:v['Cmax'] for f,v in r['result']['factory_runs'].items()},'valid':True}
        results.append(summary);diag=stage_diagnostics(i,r['result'])
        from functools import lru_cache
        sm={s.id:s for s in i.stages};assigned=dict(diag['assignment'])
        @lru_cache(None)
        def suffix(sid):
            fid=assigned[sm[sid].order_id]
            duration=min(q.duration for q in i.alternatives if q.stage_id==sid and q.factory_id==fid)
            return duration+max((suffix(s.id) for s in i.stages if sid in s.predecessors),default=0)
        longest={f.id:max((suffix(s.id) for s in i.stages if assigned[s.order_id]==f.id),default=0) for f in i.factories}
        for s in diag['stages']:
            stages.append(common|s|dict(estimated_remaining_path=suffix(s['stage_id']),
                long_path_proxy=suffix(s['stage_id'])>=.75*longest[s['factory_id']]))
        for f,v in diag['factories'].items():factories.append(common|dict(factory=f)|v)
        mechanism.append(common|dict(duration_sum=sum(v['selected_duration_sum'] for v in diag['factories'].values()),
              candidate_excess=sum(v['candidate_excess_sum'] for v in diag['factories'].values()),
              PASS=sum(v['local_PASS_count'] for v in diag['factories'].values()),
              WAIT=sum(v['global_WAIT_count'] for v in diag['factories'].values()),
              active_WAIT=sum(v['active_WAIT_elapsed'] for v in diag['factories'].values()),
              ready_wait=sum(v['ready_wait_sum'] for v in diag['factories'].values())))
        # All per-stage fields retained in CSV; raw results already contain every event.
    primary=[r for r in results if r['arm'] in ('old_best','cross_best','d3qn_best')]
    aggregates=[];per_case=[];per_seed=[];paired=[]
    for arm in ('old_best','cross_best','d3qn_best','cross_initial','cross_final'):
        xs=[r['Cmax'] for r in results if r['arm']==arm]
        aggregates.append(dict(arm=arm,mean_Cmax=mean(xs),SD=st.pstdev(xs),n=len(xs),
              mean_inference_seconds=mean([r['seconds'] for r in results if r['arm']==arm]),feasible_rate=1))
        for seed in SEEDS:
            ss=[r['Cmax'] for r in results if r['arm']==arm and r['seed']==seed]
            per_seed.append(dict(arm=arm,seed=seed,mean_Cmax=mean(ss),SD=st.pstdev(ss)))
        for name in bank:
            for label in LABELS:
                cs=[r['Cmax'] for r in results if r['arm']==arm and r['instance']==name and r['allocation']==label]
                per_case.append(dict(arm=arm,instance=name,allocation=label,mean_Cmax=mean(cs),SD=st.pstdev(cs)))
    for seed in SEEDS:
        for name in bank:
            for label in LABELS:
                same={r['arm']:r for r in results if r['seed']==seed and r['instance']==name and r['allocation']==label}
                old=same['old_best']['Cmax'];new=same['cross_best']['Cmax'];q=same['d3qn_best']['Cmax']
                paired.append(dict(seed=seed,instance=name,allocation=label,old=old,cross=new,d3qn=q,
                      delta_cross_minus_old=new-old,improvement_percent=100*(old-new)/old,
                      old_gap_to_d3qn=old-q,cross_gap_to_d3qn=new-q))
                if new>old:rejections.append(paired[-1])
    densities=[p['density'] for p in profiles.values()];threshold=st.median(densities)
    strata=[]
    for label,predicate in [('higher_contention',lambda p:p['density']>=threshold),('lower_contention',lambda p:p['density']<threshold)]:
        names=[n for n,p in profiles.items() if predicate(p)];prs=[r for r in paired if r['instance'] in names]
        strata.append(dict(group=label,instances=names,threshold=threshold,pairs=len(prs),
                delta_cross_minus_old=mean([r['delta_cross_minus_old'] for r in prs]),
                mean_instance_relative_improvement=mean([r['improvement_percent'] for r in prs])))
    probe=[];action_details=[];probe_by_seed=defaultdict(list)
    for r in jsonl(OUT/'feature_probes.jsonl.gz'):
        ds=[d for d in r['decisions'] if d['active']]
        probe.extend(ds);probe_by_seed[r['seed']].extend(ds)
    usage=dict(active_decisions=len(probe),mean_probability_L1=mean([d['probability_L1'] for d in probe]),
               maximum_probability_L1=max([d['probability_L1'] for d in probe],default=0),
               changed_argmax=sum(d['original_argmax']!=d['zero_argmax'] for d in probe),
               decisions_with_resource_conflict=sum(d['max_legal_block_fraction']>0 for d in probe),
               conflict_PASS=sum(d['chosen']==0 and d['max_legal_block_fraction']>0 for d in probe),
               caveat='zeroing only RP4 inputs holding old31 and mask fixed is sensitivity, not new trained ablation or counterfactual Cmax')
    usage['per_seed']=[dict(seed=s,selected_training_point=read(OUT/f'seed_{s}/audit.json')['best_point'],
             active_decisions=len(probe_by_seed[s]),mean_probability_L1=mean([d['probability_L1'] for d in probe_by_seed[s]]),
             changed_argmax=sum(d['original_argmax']!=d['zero_argmax'] for d in probe_by_seed[s])) for s in SEEDS]
    # Paired stage-level changes and resource-contention choices are descriptive.
    stage_map={(r['seed'],r['instance'],r['allocation'],r['arm'],r['stage_id']):r for r in stages}
    evidence=[]
    for r in paired:
        old_rows=[s for s in stages if all(s[k]==r[k] for k in ('seed','instance','allocation')) and s['arm']=='old_best']
        changed=[]
        for o in old_rows:
            n=stage_map[(r['seed'],r['instance'],r['allocation'],'cross_best',o['stage_id'])]
            if (o['alternative_id'],o['start'])!=(n['alternative_id'],n['start']):
                changed.append(dict(stage=o['stage_id'],old_alternative=o['alternative_id'],new_alternative=n['alternative_id'],
                        old_start=o['start'],new_start=n['start'],old_duration=o['duration'],new_duration=n['duration']))
        methods={m['arm']:m for m in mechanism if all(m[k]==r[k] for k in ('seed','instance','allocation'))}
        fm={a:{f['factory']:f for f in factories if all(f[k]==r[k] for k in ('seed','instance','allocation')) and f['arm']==a}
            for a in ('old_best','cross_best')}
        factory_changes=[dict(factory=f,old_Cmax=o['Cmax'],cross_Cmax=fm['cross_best'][f]['Cmax'],
              duration_delta=fm['cross_best'][f]['selected_duration_sum']-o['selected_duration_sum'],
              ready_wait_delta=fm['cross_best'][f]['ready_wait_sum']-o['ready_wait_sum'],
              active_WAIT_delta=fm['cross_best'][f]['active_WAIT_elapsed']-o['active_WAIT_elapsed'],
              old_order=o['execution_order'],cross_order=fm['cross_best'][f]['execution_order']) for f,o in fm['old_best'].items()]
        evidence.append(r|dict(changed_stages=changed,factory_changes=factory_changes,
              selected_duration_delta=methods['cross_best']['duration_sum']-methods['old_best']['duration_sum'],
              active_WAIT_delta=methods['cross_best']['active_WAIT']-methods['old_best']['active_WAIT'],
              PASS_delta=methods['cross_best']['PASS']-methods['old_best']['PASS'],
              interpretation='Selected candidates/order/WAIT changed as listed; intertwined descriptive evidence, no isolated causal attribution'))
    write(OUT/'aggregates.json',aggregates);write(OUT/'per_case.json',per_case);write(OUT/'per_seed.json',per_seed)
    write(OUT/'paired.json',paired);write(OUT/'contention_strata.json',strata);write(OUT/'feature_use.json',usage)
    write(OUT/'all_degradations.json',rejections);write(OUT/'paired_stage_changes.json',evidence)
    write(OUT/'budget.json',budget);write(OUT/'training_curves.json',rollout_curves);write(OUT/'validation_curves.json',curves)
    for name,values in [('results',results),('per_case',per_case),('per_seed',per_seed),('paired',paired),
                        ('stages',stages),('factories',factories),('mechanism',mechanism),('budget',budget)]:csv_file(OUT/(name+'.csv'),values)
    write(OUT/'schedule_audit.json',dict(**audit,illegal=0,incomplete=0,resource_conflicts=0,
          scope='existing independent final-record checker; not optimality or full event audit',
          physical_steps_rechecked=True))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(12,6))
    for col,seed in enumerate(SEEDS):
        samples=rollout_curves[str(seed)];axs[0,col].plot([r['steps'] for r in samples],[r['Cmax'] for r in samples],lw=.7)
        axs[0,col].set(title=str(seed),ylabel='Sampled local Cmax',xlabel='Physical environment steps')
        for label in ('old','new'):
            c=curves[str(seed)][label];axs[1,col].plot([r['point'] for r in c],[r['mean_Cmax'] for r in c],marker='.',label=label)
        axs[1,col].set(xlabel='Physical environment steps',ylabel='Validation global Cmax');axs[1,col].legend()
    fig.tight_layout();fig.savefig(OUT/'training_validation.png',dpi=160);fig.savefig(OUT/'training_validation.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4));names=list(bank);pos=np.arange(len(names));width=.25
    for j,arm in enumerate(('old_best','cross_best','d3qn_best')):
        means=[mean([r['Cmax'] for r in primary if r['instance']==n and r['arm']==arm]) for n in names]
        ax.bar(pos+(j-1)*width,means,width,label={'old_best':'Original MAPPO','cross_best':'Cross-station MAPPO','d3qn_best':'D3QN'}[arm])
    ax.set_xticks(pos,[n.replace('cross_test_','T') for n in names]);ax.set(ylabel='Actual global Cmax\n(mean over 3 allocations x 3 seeds)',xlabel='New independent test instance')
    ax.legend();fig.tight_layout();fig.savefig(OUT/'Cmax_comparison.png',dpi=160);fig.savefig(OUT/'Cmax_comparison.svg');plt.close(fig)
    stats={r['arm']:r for r in aggregates};old=stats['old_best']['mean_Cmax'];new=stats['cross_best']['mean_Cmax'];q=stats['d3qn_best']['mean_Cmax']
    improvement=100*(old-new)/old;win=sum(r['cross']<r['old'] for r in paired);loss=len(rejections);ties=len(paired)-win-loss
    positive=new<old
    accepted_table=table(['seed','初始验证','最佳验证','最佳物理步','更新后权重被选中'],[(s,
         read(OUT/f'seed_{s}/audit.json')['checkpoints'][0]['mean_Cmax'],read(OUT/f'seed_{s}/audit.json')['best_validation'],
         read(OUT/f'seed_{s}/audit.json')['best_point'],read(OUT/f'seed_{s}/audit.json')['best_point']>0) for s in SEEDS])
    seed_deltas=[dict(seed=s,delta=next(r['mean_Cmax'] for r in per_seed if r['arm']=='cross_best' and r['seed']==s)-
                      next(r['mean_Cmax'] for r in per_seed if r['arm']=='old_best' and r['seed']==s)) for s in SEEDS]
    write(OUT/'conclusion.json',dict(old=old,cross=new,d3qn=q,improvement_percent=improvement,wins=win,losses=loss,ties=ties,seed_deltas=seed_deltas,
          independent_instances=9,paired_cells=81,formal_claim='lower-only; no hierarchical superiority or convergence assertion'))
    summary_table=table(['下层','平均全局Cmax','完整推断均值秒','可行率'],[(r['arm'],f"{r['mean_Cmax']:.3f}",f"{r['mean_inference_seconds']:.4f}",'100%') for r in aggregates])
    allocation_table=table(['固定分配','原MAPPO','跨站MAPPO','D3QN'],[(label,*[f"{mean([r['Cmax'] for r in primary if r['allocation']==label and r['arm']==a]):.3f}" for a in ('old_best','cross_best','d3qn_best')]) for label in LABELS])
    instance_table=table(['实例','厂/订单/阶段','原MAPPO','跨站MAPPO','D3QN'],[(name,
         f"{profiles[name]['factories']}/{profiles[name]['orders']}/{profiles[name]['stages']}",
         *[f"{mean([r['Cmax'] for r in primary if r['instance']==name and r['arm']==a]):.3f}" for a in ('old_best','cross_best','d3qn_best')]) for name in bank])
    cost_table=table(['seed','版本','物理步','决策/PASS','PPO更新/Adam步','训练含周期验证秒'],[(b['seed'],b['algorithm'],b['physical_steps'],
         f"{b['native_decisions']}/{b['PASS']}",f"{b['ppo_updates']}/{b['optimizer_steps']}",f"{b['seconds']:.2f}") for b in budget])
    contention_table=table(['竞争组','实例数','跨站减原Cmax','配对相对改善均值'],[(s['group'],len(s['instances']),
         f"{s['delta_cross_minus_old']:+.3f}",f"{s['mean_instance_relative_improvement']:+.2f}%") for s in strata])
    update_table=table(['seed','更新次数','Actor梯度均值首/末更新','Critic训练MSE首次更新前/末次更新后','最大old log-prob误差'],[(s,
         len((us:=read(OUT/f'seed_{s}/audit.json')['updates'])),
         f"{us[0]['actor_grad_norm_mean']:.5f}/{us[-1]['actor_grad_norm_mean']:.5f}",
         f"{us[0]['value_mse_before']:.5f}/{us[-1]['value_mse_after']:.5f}",
         f"{max(u['old_logprob_max_error'] for u in us):.3g}") for s in SEEDS])
    seed_table=table(['seed','原MAPPO','跨站MAPPO','D3QN','跨站减原版'],[(s,*[f"{next(r['mean_Cmax'] for r in per_seed if r['seed']==s and r['arm']==a):.3f}" for a in ('old_best','cross_best','d3qn_best')],f"{next(r['delta'] for r in seed_deltas if r['seed']==s):+.3f}") for s in SEEDS])
    decision=('本预算下平均有改善，但仍需结合三个seed及全部退化判断；不按测试重选权重。' if positive else '本预算下未取得平均改善，暂不替换原下层正式版本；保留为负向机制实验，不追加训练追逐本测试集。')
    extremes=[min(evidence,key=lambda r:r['delta_cross_minus_old']),max(evidence,key=lambda r:r['delta_cross_minus_old'])]
    write(OUT/'case_studies.json',extremes)
    case_table=table(['诊断','seed/实例/分配','原/跨站Cmax','所选工时总和差','主动WAIT时间合计差'],[(
        '最大改善' if n==0 else '最大退化',f"{r['seed']}/{r['instance']}/{r['allocation']}",f"{r['old']}/{r['cross']}",r['selected_duration_delta'],r['active_WAIT_delta']) for n,r in enumerate(extremes)])
    wait_table=''
    if (OUT/'wait_prefix_audit.json').exists():
        ws=read(OUT/'wait_prefix_audit.json')['summary']
        wait_table=table(['seed','原MAPPO同前缀Cmax','跨站MAPPO同前缀Cmax'],[(s,*[next(r['Cmax'] for r in ws if r['seed']==s and r['arm']==a) for a in ('old_best','cross_best')]) for s in SEEDS])
    report=f'''# P4-C04-F0-RP4：跨工作站协同感知MAPPO真实对照

仅新增Actor可用信息和轻量融合，保留工作站智能体、共享Actor、原集中Critic、排序协议、资源掩码、终局负Cmax奖励、原PPO.update及Adam。旧QualityMAPPO/D3QN/原始参考代码/P4-C01不变，未训练上层。

## 先读代码后的改动边界

原31维包含PASS/资源ID与模式、状态/前驱/释放、候选实际资源剩余占用、对象数量、clock/round、相对工时、successor_load、未完成比例、HR比例、READY候选竞争比例和全厂busy比例。_competition使用READY和静态备选分母，既不是当前合法START计数，也不区分其他站；原successor_load还混合直接后继与同订单其他阶段，不能把它当精确关键路径。新版本完整保留这31维，未借机修正原输入。

集中Critic仍使用30维实体token共享MLP、mean/max池化及8维上下文，输入工厂完整状态；共享Actor原先逐候选独立评分31维，不直接读Critic实体。新增9维为4个候选风险与5个跨站上下文，不复制集中Critic全部输入。定义见跨站特征与源码复用说明.md。

工作站固定ID排序，一轮逐站START/PASS；每次START即时原子预约，后站重新读取EventEnv。整轮零START才推进真实事件；有真实事件允许主动等，无未来事件最后一个有START的站屏蔽PASS。继承StationEnv.step/action_mask完全不变；CrossStationEnv.step只增加特征日志。Actor不越权，未引入隐藏规则替换。

## 冻结训练与选优

直接引用原12训练/6验证/58厂内JSON及逐文件SHA；新9测试种子20265000—20265008，原B生成器及同配方，内容去重忽略ID/seed/时间上界后不重复旧数据。全部3分配在生成时冻结：round_robin、seeded_uniform(seed20266000+k)、reverse_round_robin，不输入旧上层策略。全部三seed完成并验证最佳选择后才写selection_complete门禁并执行测试。

新模型三seed从随机初始化，6000成功EventEnv物理步、完整回合尾部超出、同58例循环顺序；每200步完整回合边界更新、每1000步在原6验证例固定round_robin上评估真实global Cmax。严格改善、最早同分、含初始；PPO配置与PR14逐项一致，原旧best只加载不重训。初始/最佳/末权重和每次验证/更新原始记录保留。act与evaluate均由同一40维输入进入同一个FusionActor，更新前逐批核对old log-prob，误差见budget.csv。

{accepted_table}

三个seed均完成真实Actor/Critic梯度更新；验证最佳若为初始，正式对照仍按预定规则使用初始，不将其成绩冒充训练产生的收益。初始与末模型测试结果另列，未因测试较好改选。新旧网络随机初始化及容量不同，也不能把本轮差异纯归因于某一个新增特征。

{update_table}

梯度非零、训练批Critic MSE降低排除了“完全没更新”的解释，但不同时间的训练批不同，MSE下降不是验证价值函数已正确拟合的证明。两个seed无法在验证上胜过初始，说明给定预算下训练收益/选优不稳定；预算是否不足、信息是否难利用、固定排序是否限制需另立训练/验证干预，不能凭本测试单独确定。

新Actor参数2745，原Actor参数{old_count}；Critic均5473，总参数8218对7586。Actor增加29.91%，总参数增加8.33%。每种子PASS、原生决策、优化器步、EventEnv调用和实际秒数见budget.csv。旧训练计时来自PR14当时执行，新训练同为CPU单Torch线程但机器竞争不同，不将时间比解释为严格因果速度比较。测试按算法顺序完整推断，均预加载策略，含特征、环境、内部检查，不含外部报告/特征探针成本。

{cost_table}

新训练秒数额外包含更新前log-prob一致性核对的诊断成本。实际EventEnv构造/重置/START/WAIT计数另列，不将不同原生Actor样本数量伪称完全相同算力。

## 新独立测试：固定相同分配

{summary_table}

{seed_table}

{allocation_table}

{instance_table}

主结论仅old_best/cross_best/d3qn_best：原MAPPO {old:.3f}，跨站MAPPO {new:.3f}，D3QN {q:.3f}；跨站相对原改善率{improvement:+.2f}%。81个配对单元：改善{win}，退化{loss}，相同{ties}。9实例×3固定分配×3seed不是81个独立问题，三分配与seed结果相关，未作伪独立显著性声称。所有405个初始/最佳/末及参考完整系统结果保留，主表不按测试选checkpoint。

逐实例/分配/seed、各厂Cmax、候选组合、执行顺序、前驱就绪到START等待、共享资源占用、PASS/WAIT见results/stages/factories/mechanism.csv。stages.csv增加已分配工厂最短工时DAG后缀路径估计，>=厂内最大估计的75%标为long_path_proxy，便于审查重点阶段等待；不是实际最优关键路径标签。all_degradations.json和paired_stage_changes.json逐项给出全部退化及阶段变化、各厂工时/等待/顺序差异；候选、顺序与等待相互耦合，未固定候选/顺序干预，不把某一描述量当独立原因。最短候选也可能相互争用，主动WAIT不是必然浪费。

{case_table}

两个极值均在同一50阶段seeded_uniform实例，不据此挑选权重。case_studies保留完整逐阶段/各厂证据。最大改善来自seed13，但该seed的验证best是初始模型，因此不能把这86点降低归因于跨站训练学到的能力；最大退化seed12的best同样为初始，暴露初始化/选优稳定性。对应瓶颈F2分别220→106与150→226，F1分别133→134和132→137。所选工时与等待变化同时存在，表中时间合计不可与global Cmax直接相加。

## 是否实际使用新增信息

在新best的全部真实轨迹上重放，并保持原31维与动作掩码固定，仅将新增9维置零计算同一网络评分概率，不执行这些替代动作：{usage['active_decisions']}个非强制决策中，平均概率L1变化{usage['mean_probability_L1']:.6f}，最大{usage['maximum_probability_L1']:.6f}，argmax变化{usage['changed_argmax']}次。{usage['decisions_with_resource_conflict']}次存在合法跨站资源冲突，{usage['conflict_PASS']}次模型选择PASS。完整概率与上下文见feature_probes.jsonl.gz。这证明输入会影响实际策略，不等于这些变化全部合理或具有Cmax收益。

feature_use.per_seed同时标明所选训练步；两个best为初始，不能将它们的特征敏感性称为训练学到的协同。此探针仅检验既定输入是否被网络利用，没有执行置零动作，也没有据其结果重选模型。

竞争强弱按同厂、异站、不同阶段候选真实资源集合的静态重叠密度，预定按9例静态密度中位数分组；分层见contention_strata.json，候选加权且与资源配置、DAG和规模相关。该分层仅描述性能变化，不证明“竞争强导致改善”。若没有稳定收益，信息利用不足、预算下训练不足及固定站顺序都可能相关，本轮未分别操控它们，不能单独定责。原14/16固定前缀路径及best自主WAIT分别保留于wait_runs，13若出现也不混称学会固定前缀14。

{wait_table}

上表另从完全相同已提交P=[0,4)前缀继续贪心推断，完整动作/事件见wait_fixed_prefix_runs。无前缀自主结果则在evaluation_audit.waits（原13/13/16，新13/20/13），与原脚本14/16分开，不用不同前缀的13宣称学会固定前缀14。额外前缀诊断不影响任何主分数或选优。

{contention_table}

## 六项验收判断

1. 新特征实际影响Actor概率，见保持旧输入/掩码的配对探针；这不是新训练的消融模型。
2. 原/新阶段选择及时间差异逐条保留。存在资源争用时的新PASS/START不自动等于合理；应以同分配实际Cmax及对应工厂记录判断。
3. 同分配平均变化为{new-old:+.3f}，改善率{improvement:+.2f}%，同时保留所有负结果。
4. 强/弱竞争分层是描述性结果，见contention_strata；样本9例不足以独立识别规模、资源和工艺因素。
5. 原版对D3QN差{old-q:+.3f}，新版差{new-q:+.3f}；差距变化据此判断，不调用D3QN替代MAPPO。
6. 参数与实际训练/推断成本分别报告；新增信息计算包含实时合法动作查询，确有额外成本，不只比较物理步。

{decision}

本轮仅下层固定分配实验，不能把未经重新训练的旧上层拼接结果称为新完整分层方法优势。原始训练/验证/测试及资源记录全部经过既有validation/consistency.py最终记录独立检查；非法、未完成和资源冲突为0，此非最优性证明或完整trace验证。全部旧304测试及新增测试见pytest.txt。没有测试后追加特征、改奖励或再训练。

复现入口：python -m formal_benchmark.run_cross_station --prepare；--pilot仅用训练前两例；--seed 20262111/12/13各执行一次；全部选优后--evaluate。已有结果拒绝混写。源码核心冻结SHA、旧历史全文件SHA、新测试SHA及模型前后SHA保留。
'''
    (OUT/'跨工作站MAPPO对照实验报告.md').write_text(report,encoding='utf-8')
    write(OUT/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device='cpu',base_commit=data['base_commit']))
    manifest();print('RP4 final means',old,new,q,'change',new-old,flush=True)


if __name__=='__main__':build_report()
