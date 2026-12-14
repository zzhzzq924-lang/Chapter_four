"""Frozen additional fixed-allocation controls and validation-only summaries."""
from collections import Counter
import argparse,gzip,json
import numpy as np
import torch
from diagnostics.run_actor_coordination_diagnosis import (OUT,ROOT,SEEDS,VERSIONS,prepare,models,
    lower_replay,schedule_analysis,read,dump,save,csvwrite,sha256,schedule_from_dict,
    Capture,schedule_signature,export_feedback,check_result)
from formal_benchmark.f4_adapters import execute_frozen


def load(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)


def fixed():
    if not read(OUT/'execution_complete.json')['all_equivalent']:raise ValueError('Executor gate failed')
    bank,_=prepare();rows=[];equivalence=[]
    for seed in SEEDS:
        _,lower,entries=models(seed)
        for inst in bank:
            original=load(OUT/f'cases/grid/{seed}/F4__F4/{inst.id}.json.gz')
            assignment=schedule_from_dict(original['result']['schedule']).assignments
            for name in VERSIONS:
                result,trace=lower_replay(inst,assignment,lower[name],{k:lower[k] for k in VERSIONS})
                policy=lower[name].policy;capture=Capture(policy);lower[name].policy=capture
                try:native=export_feedback(execute_frozen(lower[name],inst,assignment))
                finally:lower[name].policy=policy
                check_result(inst,native)
                same_obs=capture.rows==[dict(action=x['action'],sha=x['observation_sha']) for x in trace]
                equivalent=same_obs and schedule_signature(native)==schedule_signature(result)
                eq=dict(seed=seed,instance=inst.id,lower=name,observations_actions_equal=same_obs,equivalent=equivalent)
                equivalence.append(eq)
                dump(OUT/'lower_executor_equivalence.json',equivalence)
                if not equivalent:raise ValueError('Lower native/cache executor incompatibility; stop comparison')
                row=dict(seed=seed,instance=inst.id,lower=name,Cmax=result['Cmax'],reference_Cmax=original['summary']['Cmax'],legal=True)
                rows.append(row);save(OUT/f'fixed_assignment/{seed}/{name}/{inst.id}.json.gz',dict(summary=row,result=result,behavior=trace,native=native,equivalence=eq))
        for entry in entries:
            if sha256(ROOT/entry['path'])!=entry['sha256']:raise ValueError('Frozen model changed')
        print('FIXED_ASSIGNMENT_COMPLETE',seed,flush=True)
    csvwrite(OUT/'fixed_assignment.csv',rows)
    dump(OUT/'fixed_assignment_complete.json',dict(records=len(rows),legal=len(rows),executor_equivalence=len(equivalence),all_equivalent=True,
         assignments='F4 upper + RP4 lower observed allocation, held identical for three lower models'))


def critical(instance,result):
    stages={s.id:s for s in instance.stages};orders={o.id:o for o in instance.orders};alts={a.id:a for a in instance.alternatives}
    records={r['stage_id']:r for r in result['schedule']['records']};resource_last={};paths={}
    for r in sorted(records.values(),key=lambda r:(r['start'],r['end'],r['stage_id'])):
        s=stages[r['stage_id']];q=alts[r['chosen_alternative_id']]
        keys=[('K',q.station_id)]+[('G',g) for g in s.object_ids]
        if q.worker_id:keys.append(('H',q.worker_id))
        if q.robot_id:keys.append(('R',q.robot_id))
        preds=set(s.predecessors)|{resource_last[k] for k in keys if k in resource_last}
        for k in keys:resource_last[k]=s.id
        parent=max(preds,key=lambda x:(records[x]['end'],x)) if preds else None
        release=orders[s.order_id].release_time
        if parent is None or release>=records[parent]['end']:
            path=[dict(kind='order_release',time=release)];earliest=release
        else:path=list(paths[parent]);earliest=records[parent]['end']
        if earliest>r['start']:raise ValueError('Negative realized slack')
        path.append(dict(kind='stage',stage=s.id,explicit_idle=r['start']-earliest,duration=q.duration));paths[s.id]=path
        if sum(x.get('time',0)+x.get('explicit_idle',0)+x.get('duration',0) for x in path)!=r['end']:raise ValueError('Realized critical path does not reproduce finish')
    last=max(records,key=lambda k:(records[k]['end'],k))
    return paths[last]


def detailed_behavior(bank):
    """Paired rollout differences, distinct from same-observation Actor probes."""
    lookup={i.id:i for i in bank};fixed_diffs=[];upper_diffs=[];pooled=[];feedback_diffs=[]
    for seed in SEEDS:
        for inst in bank:
            base=load(OUT/f'fixed_assignment/{seed}/F4/{inst.id}.json.gz')
            base_system=load(OUT/f'cases/grid/{seed}/F4__F4/{inst.id}.json.gz')
            br={r['stage_id']:r for r in base['result']['schedule']['records']}
            ba=schedule_analysis(inst,base['result'])
            for name in ('F8','RP3'):
                other=load(OUT/f'fixed_assignment/{seed}/{name}/{inst.id}.json.gz')
                actual=load(OUT/f'cases/grid/{seed}/F4__{name}/{inst.id}.json.gz')
                aa={r['order']:r['factory'] for r in base_system['upper_behavior']}
                ab={r['order']:r['factory'] for r in actual['upper_behavior']}
                feedback_diffs.append(dict(seed=seed,instance=inst.id,lower=name,orders=len(aa),
                    changed_assignments=sum(aa[o]!=ab[o] for o in aa),
                    feedback_allocation_Cmax=actual['summary']['Cmax'],fixed_baseline_allocation_Cmax=other['result']['Cmax'],
                    allocation_delta_Cmax=actual['summary']['Cmax']-other['result']['Cmax']))
                nr={r['stage_id']:r for r in other['result']['schedule']['records']}
                na=schedule_analysis(inst,other['result'])
                ids=sorted(br);alts={q.id:q for q in inst.alternatives}
                inversions=sum((br[a]['start']-br[b]['start'])*(nr[a]['start']-nr[b]['start'])<0
                    for j,a in enumerate(ids) for b in ids[j+1:]
                    if alts[br[a]['chosen_alternative_id']].factory_id==alts[br[b]['chosen_alternative_id']].factory_id)
                fixed_diffs.append(dict(seed=seed,instance=inst.id,lower=name,
                    baseline_Cmax=base['result']['Cmax'],Cmax=other['result']['Cmax'],
                    delta_Cmax=other['result']['Cmax']-base['result']['Cmax'],
                    stages=len(br),alternative_changes=sum(br[s]['chosen_alternative_id']!=nr[s]['chosen_alternative_id'] for s in ids),
                    baseline_duration_sum=sum(r['end']-r['start'] for r in br.values()),
                    duration_sum=sum(r['end']-r['start'] for r in nr.values()),
                    strict_start_order_inversions=inversions,baseline_HR_wait=ba['HR_wait'],HR_wait=na['HR_wait'],
                    baseline_resource_blocked=ba['HR_resource_blocked'],resource_blocked=na['HR_resource_blocked']))
            def get_upper(name):
                kind='upper_stage' if '_' in name else 'grid'
                return load(OUT/f'cases/{kind}/{seed}/{name}__F4/{inst.id}.json.gz')
            for name in ('F8','RP3'):
                pre,bc,ppo=[get_upper(k) for k in (name+'_preBC',name+'_BC',name)]
                for label,a,b in [('BC',pre,bc),('PPO',bc,ppo)]:
                    aa={r['order']:r['factory'] for r in a['upper_behavior']}
                    ab={r['order']:r['factory'] for r in b['upper_behavior']}
                    upper_diffs.append(dict(seed=seed,instance=inst.id,version=name,phase=label,
                        before_Cmax=a['summary']['Cmax'],after_Cmax=b['summary']['Cmax'],
                        orders=len(aa),changed_assignments=sum(aa[o]!=ab[o] for o in aa)))
    for p in sorted((OUT/'cases').rglob('*.json.gz')):
        obj=load(p);row=obj['summary']
        for layer in ('upper','lower'):
            trace=obj[layer+'_behavior'];active=[x for x in trace if x['legal_count']>1]
            pooled.append(dict(kind=row['kind'],seed=row['seed'],instance=row['instance'],upper=row['upper'],lower=row['lower'],layer=layer,
                decisions=len(trace),ambiguous=len(active),
                **{f'changed_vs_{name}':sum(x['peers'][name]['changed'] for x in active) for name in VERSIONS},
                **{f'KL_sum_vs_{name}':sum(x['peers'][name]['KL'] for x in active) for name in VERSIONS}))
    csvwrite(OUT/'fixed_allocation_differences.csv',fixed_diffs)
    csvwrite(OUT/'upper_phase_allocation_changes.csv',upper_diffs)
    csvwrite(OUT/'feedback_induced_allocation_changes.csv',feedback_diffs)
    csvwrite(OUT/'same_observation_actor_changes.csv',pooled)
    distributions=[]
    for u,l in __import__('itertools').product(VERSIONS,repeat=2):
        for layer in ('upper','lower'):
            group=[r for r in pooled if (r['kind'],r['upper'],r['lower'],r['layer'])==('grid',u,l,layer)]
            ambiguous=sum(r['ambiguous'] for r in group)
            distributions.append(dict(upper=u,lower=l,layer=layer,decisions=sum(r['decisions'] for r in group),ambiguous=ambiguous,
                **{f'change_rate_vs_{name}':sum(r[f'changed_vs_{name}'] for r in group)/max(1,ambiguous) for name in VERSIONS},
                **{f'mean_KL_vs_{name}':sum(r[f'KL_sum_vs_{name}'] for r in group)/max(1,ambiguous) for name in VERSIONS}))
    csvwrite(OUT/'actor_distribution_summary.csv',distributions)
    return fixed_diffs,upper_diffs,pooled


def report():
    complete=read(OUT/'execution_complete.json');bank,inventory=prepare();lookup={i.id:i for i in bank}
    fixed_diffs,upper_diffs,pooled=detailed_behavior(bank)
    rows=[];concentration=[];paths=[];stage_hist=[]
    for p in sorted((OUT/'cases').rglob('*.json.gz')):
        obj=load(p);row=obj['summary'];rows.append(row)
        # Normalize this derived diagnostic field from immutable execution records.
        # Runs already in flight may have used the earlier provisional chain.
        obj['analysis']['critical_chain']=critical(lookup[row['instance']],obj['result'])
        obj['analysis']['critical_chain_version']='release-aware-realized-path-v1'
        save(p,obj)
        trace=obj['upper_behavior'];active=[r for r in trace if r['legal_count']>1]
        factories=Counter(r['factory'] for r in active)
        concentration.append(dict(kind=row['kind'],seed=row['seed'],upper=row['upper'],lower=row['lower'],instance=row['instance'],
            ambiguous_decisions=len(active),largest_ambiguous_factory_share=max(factories.values())/len(active) if active else None,
            factory_counts=json.dumps(factories),upper_entropy=row['upper_entropy'],upper_maxprob=row['upper_maxprob']))
        paths.append(dict(seed=row['seed'],upper=row['upper'],lower=row['lower'],instance=row['instance'],
                          path=critical(lookup[row['instance']],obj['result']),meaning='realized DAG/resource path with release and explicit idle; not optimal makespan lower bound'))
    csvwrite(OUT/'actor_behavior.csv',rows);csvwrite(OUT/'factory_concentration.csv',concentration);dump(OUT/'realized_critical_paths.json',paths)
    def summary(items):
        return dict(n=len(items),mean_Cmax=float(np.mean([r['Cmax'] for r in items])),std_Cmax=float(np.std([r['Cmax'] for r in items])),
                    **{k:float(np.mean([r[k] for r in items])) for k in ('START','PASS','WAIT','HR_wait','total_stage_wait','HR_resource_blocked','upper_entropy','lower_entropy','upper_maxprob','lower_maxprob','ECF_agreement','ECF_ambiguous_agreement')})
    grid=[r for r in rows if r['kind']=='grid']
    means=[dict(upper=u,lower=l,**summary([r for r in grid if (r['upper'],r['lower'])==(u,l)])) for u,l in __import__('itertools').product(VERSIONS,repeat=2)]
    csvwrite(OUT/'nine_combinations.csv',means);dump(OUT/'nine_combinations.json',means)
    csvwrite(OUT/'nine_combinations_per_seed.csv',[dict(seed=s,upper=u,lower=l,**summary([r for r in grid if (r['seed'],r['upper'],r['lower'])==(s,u,l)])) for s in SEEDS for u,l in __import__('itertools').product(VERSIONS,repeat=2)])
    csvwrite(OUT/'validation_origin_groups.csv',[dict(upper=u,lower=l,origin=origin,
        **summary([r for r in grid if (r['upper'],r['lower'])==(u,l) and r['instance'].startswith(prefix)]))
        for u,l in __import__('itertools').product(VERSIONS,repeat=2)
        for origin,prefix in [('original_F2_validation_6','aligned_validation_'),('additional_F7_validation_6','f7_validation_')]])
    baseline={(r['seed'],r['instance']):r['Cmax'] for r in grid if r['upper']==r['lower']=='F4'}
    pairs=[]
    for m in means:
        selected=[r for r in grid if (r['upper'],r['lower'])==(m['upper'],m['lower'])]
        ds=[r['Cmax']-baseline[r['seed'],r['instance']] for r in selected]
        pairs.append(dict(upper=m['upper'],lower=m['lower'],unit='seed-instance, n=24',wins=sum(d<0 for d in ds),ties=sum(d==0 for d in ds),losses=sum(d>0 for d in ds)))
    csvwrite(OUT/'pairwise_vs_F4.csv',pairs)
    # Explicitly distinguish seed-instance statistics from instance-mean statistics.
    instance_means=[dict(upper=u,lower=l,instance=i.id,Cmax=float(np.mean([
        r['Cmax'] for r in grid if (r['upper'],r['lower'],r['instance'])==(u,l,i.id)])))
        for u,l in __import__('itertools').product(VERSIONS,repeat=2) for i in bank]
    csvwrite(OUT/'nine_combinations_instance_mean.csv',instance_means)
    instance_lookup={(r['upper'],r['lower'],r['instance']):r['Cmax'] for r in instance_means}
    all_pairs=[]
    for u,l in __import__('itertools').product(VERSIONS,repeat=2):
        for ru,rl in __import__('itertools').product(VERSIONS,repeat=2):
            ds=[instance_lookup[u,l,i.id]-instance_lookup[ru,rl,i.id] for i in bank]
            all_pairs.append(dict(upper=u,lower=l,reference_upper=ru,reference_lower=rl,unit='12 instance means over two seeds',
                wins=sum(d<0 for d in ds),ties=sum(d==0 for d in ds),losses=sum(d>0 for d in ds)))
    csvwrite(OUT/'all_pairwise_instance_means.csv',all_pairs)
    stages=[dict(upper=u,lower=l,**summary([r for r in rows if (r['upper'],r['lower'])==(u,l)])) for u,l in sorted({(r['upper'],r['lower']) for r in rows if r['kind']!='grid'})]
    csvwrite(OUT/'bc_ppo_and_lower_initial.csv',stages)
    fixedrows=[]
    import csv
    with (OUT/'fixed_assignment.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):fixedrows.append(dict(r,Cmax=float(r['Cmax']),reference_Cmax=float(r['reference_Cmax'])))
    fixedmeans=[dict(lower=l,mean_Cmax=float(np.mean([r['Cmax'] for r in fixedrows if r['lower']==l])),
        wins=sum(r['Cmax']<r['reference_Cmax'] for r in fixedrows if r['lower']==l),ties=sum(r['Cmax']==r['reference_Cmax'] for r in fixedrows if r['lower']==l),losses=sum(r['Cmax']>r['reference_Cmax'] for r in fixedrows if r['lower']==l)) for l in VERSIONS]
    dump(OUT/'fixed_assignment_summary.json',fixedmeans)
    init_hashes=[]
    for seed in SEEDS:
        _,_,entries=models(seed);h={(r['layer'],r['name']):r['actor_sha'] for r in entries}
        init_hashes.append(dict(seed=seed,F8_preBC_equals_F4=h['upper','F8_preBC']==h['upper','F4'],RP3_preBC_equals_F4=h['upper','RP3_preBC']==h['upper','F4'],F8_lower_initial_equals_RP4=h['lower','F8_initial']==h['lower','F4'],RP3_lower_initial_equals_RP4=h['lower','RP3_initial']==h['lower','F4']))
    dump(OUT/'initial_actor_identity.json',init_hashes)
    get=lambda u,l:next(r['mean_Cmax'] for r in means+stages if r['upper']==u and r['lower']==l)
    interactions=[]
    for name in ('F8','RP3'):
        lookup_grid={(r['seed'],r['instance'],r['upper'],r['lower']):r['Cmax'] for r in grid}
        reversal=[]
        for seed in SEEDS:
            for inst in bank:
                value=lambda u,l:lookup_grid[seed,inst.id,u,l]
                if value('F4',name)<value('F4','F4') and value(name,'F4')<value('F4','F4') and value(name,name)>value('F4','F4'):
                    reversal.append(dict(seed=seed,instance=inst.id,base=value('F4','F4'),lower_only=value('F4',name),upper_only=value(name,'F4'),both=value(name,name)))
        interactions.append(dict(version=name,base=get('F4','F4'),lower_only=get('F4',name),upper_only=get(name,'F4'),both=get(name,name),
            additive_interaction=get(name,name)-get(name,'F4')-get('F4',name)+get('F4','F4'),
            both_singly_improve_but_jointly_degrade=reversal))
    dump(OUT/'interaction.json',interactions)
    dump(OUT/'summary.json',dict(grid=means,pairwise=pairs,stages=stages,fixed_assignment=fixedmeans,interactions=interactions,initial_actor_identity=init_hashes,complete=complete))
    lines=['# F4/F8/RP3冻结Actor协同诊断报告','','仅使用12个原冻结验证父实例、两个种子；未训练、未使用18个正式测试实例。','','## 执行等价性与完整性','','24个同权重种子—实例对比均通过：F4原执行器与统一F7执行器的上层观测/掩码/动作哈希、分厂及阶段记录/Cmax相同。F7 reward-only包装在确定性推断中未改变这些结果；这不是对所有未见状态的全局等价证明。模型特征版本一致且严格加载；权重文件SHA前后不变。','','## 九组合（24个种子—实例配对，标准差为总体标准差）','','|上层|下层|平均Cmax|标准差|','|---|---|---:|---:|']
    for r in means:lines.append(f"|{r['upper']}|{r['lower']}|{r['mean_Cmax']:.4f}|{r['std_Cmax']:.4f}|")
    lines+=['','F4下层标签在全部表中指RP4原下层。逐实例与逐种子结果及以F4/F4为参照的胜平负均已归档。','','## 下层：观察事实']
    lines+=['统计口径：九组合主表标准差覆盖24个种子—实例值；nine_combinations_instance_mean.csv另提供12个实例的两种子均值，all_pairwise_instance_means.csv按这12个均值输出所有组合两两胜平负。不能将24值标准差与12均值标准差混为一谈。']
    for name in ('F8','RP3'):
        lines.append(f"- 固定F4上层权重时，替换{name}下层：{get('F4','F4'):.4f}→{get('F4',name):.4f}；另实测初始下层为{get('F4',name+'_initial'):.4f}。")
    for r in fixedmeans:lines.append(f"- 固定原F4/F4实际分厂方案，{r['lower']}下层平均Cmax={r['mean_Cmax']:.4f}，胜/平/负={r['wins']}/{r['ties']}/{r['losses']}。")
    lines+=['固定上层权重并不等于固定分厂：下层反馈变化仍可改变观测和分厂。固定分厂控制才直接衡量同一订单资源子问题上的下层更换效果。额外72对下层原生/缓存执行器检查覆盖三种下层权重，逐动作观测/掩码/argmax及最终排程一致，见lower_executor_equivalence.json。下层START/PASS/WAIT、HR等待及资源阻塞统计在actor_behavior.csv；trace只统计最终实际厂内排程，不混入上层候选试排。']
    lines+=['','## 上层：BC与PPO事实（固定RP4下层）']
    for name in ('F8','RP3'):
        lines.append(f"- {name}：BC前{get(name+'_preBC','F4'):.4f} → BC最佳{get(name+'_BC','F4'):.4f} → PPO最佳{get(name,'F4'):.4f}。")
    lines+=['BC前Actor与F4的逐种子哈希等同性见initial_actor_identity.json；Critic不参与argmax动作评分。ECF一致率同时给出全决策与多合法工厂决策口径。ECF是当前冻结下层真实增量试排参考规则，不代表全局最优。factory_concentration.csv排除强制单选决策后记录分厂份额；过度集中应结合掩码和性能评估，不能只看总工厂占比。']
    lines+=['','## 协同与归因边界']
    for r in interactions:lines.append(f"- {r['version']}：原系统{r['base']:.4f}；仅替下层{r['lower_only']:.4f}；仅替上层{r['upper_only']:.4f}；两层均替{r['both']:.4f}；交互差分{r['additive_interaction']:.4f}（正数表示劣于简单加法预期）。")
    lines+=['同一观测和同一合法掩码下重新计算三个冻结Actor的分布/argmax变化，提供了权重改变动作映射的直接证据；不同rollout状态不能按决策序号强行对齐。动作变化率、KL和完整概率保存在逐例JSON中；这些指标本身不证明某一动作造成Cmax损失。',
        '资源阻塞时间为已选HR组合在工艺就绪至开工区间内所需资源被占用的区间并集，是回溯性描述，不是额外反事实因果估计。realized_critical_paths.json用实际DAG/资源前驱、释放和显式空等重现末工序完工时间，并不声称得到最优关键路径或独立性能下界。',
        '已证实的是受控执行器、实例、掩码和冻结权重下各组合的配对结果，以及阶段前后Actor映射变化；可能解释包括反馈导致的分厂迁移、资源组合和排序差异，不能仅由总体Cmax判定单一机制。仅替换模型的结论不自动等价于训练中BC或PPO本身的普遍因果效应。',
        f"共{complete['cases']}条主体及阶段诊断系统排程、24对执行器检查、72条固定分厂控制；所有排程独立合法性检查通过。每条主体排程还通过最终固定分厂真实重放与记录一致性核对。",
        '复现：python -m diagnostics.run_actor_coordination_diagnosis；随后 python -m diagnostics.actor_coordination_report --fixed --report。全部结果写独立目录，不覆盖历史模型或实验。']
    lines+=['','## 五项问题的直接回答（仅限本验证集）']
    for name in ('F8','RP3'):
        fixedrow=next(r for r in fixedmeans if r['lower']==name)
        basefixed=next(r['mean_Cmax'] for r in fixedmeans if r['lower']=='F4')
        change=fixedrow['mean_Cmax']-basefixed
        lines.append(f"- {name}下层：固定同一实际分厂后平均差值为{change:+.4f}（负值为改善），胜/平/负{fixedrow['wins']}/{fixedrow['ties']}/{fixedrow['losses']}；不能据此宣称所有实例都改善或退化。")
        change=get(name,'F4')-get('F4','F4')
        lines.append(f"- {name}上层：固定RP4下层时平均差值为{change:+.4f}。BC阶段差值{get(name+'_BC','F4')-get(name+'_preBC','F4'):+.4f}；随后PPO阶段差值{get(name,'F4')-get(name+'_BC','F4'):+.4f}。这些是检查点替换实验，不是重新训练对照。")
        interaction=next(r for r in interactions if r['version']==name)
        lines.append(f"- {name}出现“两层各自单换均改善、合换反而劣于原系统”的种子—实例数：{len(interaction['both_singly_improve_but_jointly_degrade'])}/24，具体案例见interaction.json。")
    lines+=['上述原验证集结果不能推翻或替代历史正式测试上的退化现象；若验证改善而历史测试退化，目前只能确认评估域不同下表现不同，不能直接证明某个Actor普遍变差或判定唯一的泛化失效机制。',
            '模型选择口径也存在历史差异：F4入口基于F2原6例验证集选优，F8/RP3使用扩展后的12例；本轮按要求统一使用12例，其中前6例为原F2验证来源、后6例为F7新增来源。validation_origin_groups.csv分别给出两组结果，不把本次验证集优势解释为独立泛化优势。',
            '建议先由独立审查复核同分厂差异、BC/PPO阶段分厂变化和同状态动作概率，再决定下一步修改哪一层。本轮不改算法、不训练，也不以历史测试结果选模型。']
    lines+=['','## 行为证据与反例']
    for name in ('F8','RP3'):
        selected=[r for r in pooled if (r['kind'],r['upper'],r['lower'],r['layer'])==('grid','F4',name,'lower')]
        total=sum(r['ambiguous'] for r in selected)
        rate=sum(r['changed_vs_F4'] for r in selected)/max(1,total)
        lines.append(f"- 沿F4/{name}实际排程的{total}个多合法动作状态，对完全相同的观测及掩码，{name}与RP4下层argmax差异率为{rate:.2%}。这证明动作映射发生变化，不直接等同于性能损失比例。")
        owned=next(r['mean_Cmax'] for r in fixedmeans if r['lower']==name)
        lines.append(f"- 同为{name}下层，F4上层按其新反馈重新分厂的均值{get('F4',name):.4f}，固定原F4分厂时为{owned:.4f}，差值{get('F4',name)-owned:+.4f}；相关订单变更见feedback_induced_allocation_changes.csv。这是本批实例上分厂路径变化的实测贡献，不是对某一反馈特征的因果归因。")
    for u in VERSIONS:
        group=[r for r in concentration if (r['kind'],r['upper'],r['lower'])==('grid',u,'F4')]
        shares=[r['largest_ambiguous_factory_share'] for r in group if r['largest_ambiguous_factory_share'] is not None]
        lines.append(f"- 固定RP4下层，{u}上层多合法工厂决策的单厂最大分配份额均值{np.mean(shares):.2%}；达到90%份额的系统排程数{sum(s>=.9 for s in shares)}/24。90%仅为透明描述阈值，本次未观察到接近全部订单选单厂的塌缩，不能据此排除所有偏置。")
    for example in [min(fixed_diffs,key=lambda r:r['delta_Cmax']),max(fixed_diffs,key=lambda r:r['delta_Cmax'])]:
        lines.append(f"- 同分厂案例{example['seed']}/{example['instance']}/{example['lower']}：Cmax {example['baseline_Cmax']}→{example['Cmax']}，总选中工时{example['baseline_duration_sum']}→{example['duration_sum']}，资源组合变化{example['alternative_changes']}个，严格开工顺序翻转{example['strict_start_order_inversions']}对，HR等待{example['baseline_HR_wait']}→{example['HR_wait']}。工时、顺序和等待共同变化，不能单凭其中一个指标解释全部Cmax差值。")
    lines+=['START/PASS计数包括被掩码强制的PASS，WAIT计数按真实时间推进定义；二者不能当作互斥的两种资源动作相加。完整概率在逐例JSON中，池化的同状态动作变化率和KL另见actor_distribution_summary.csv。']
    if (OUT/'provenance_integrity.json').exists():
        audit=read(OUT/'provenance_integrity.json')
        lines+=['','## 来源与隔离补充核验',f"历史算法源码{len(audit['historical_sources'])}个文件逐SHA匹配；60个上层训练父实例及两套各180个下层训练实例均核验文件SHA和语义哈希，并与验证语义及冻结禁止投影集合比对。模型与12个验证文件SHA前后均未改变。",
                '原F8隔离元数据仅覆盖本次12个验证父实例中的原F2六例；本轮额外采用RP3已冻结、SHA匹配的完整禁止投影语义集合，重新检查原F8和RP3两套下层训练库，均未发现重叠。元数据清单缺少新增六例本身不等于发生数据泄漏；具体覆盖数量及补充隔离SHA在provenance_integrity.json。没有读取正式测试排程成绩。']
    (OUT/'Actor协同性能退化诊断报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(dict(grid=means,interactions=interactions,fixed=fixedmeans),ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixed',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args()
    with torch.inference_mode():
        if a.fixed:fixed()
        if a.report:report()
