"""Full raw-record admission, budget accounting and non-selective RP3 analysis."""
from collections import Counter,defaultdict
import hashlib
import statistics
import sys
import numpy as np
from model import load_instance
from validation.consistency import check_schedule
from formal_benchmark.common import schedule_from_dict
from formal_benchmark.unified import read,write,jsonl,check_result,check_prefixes,sha256
from formal_benchmark.unified_report import csv_file,table,stage_diagnostics
from .aligned_data import ROOT,OUT,SEEDS,freeze_data,dataset


def trace_steps(result):
    return sum(e['kind'] in ('START','TIME_ADVANCE') for e in result['events'])


def global_trace_steps(result):
    return sum(trace_steps(r) for r in result['factory_runs'].values() if not r['idle'])


def manifest():
    write(OUT/'manifest.json',[dict(path=p.relative_to(OUT).as_posix(),size=p.stat().st_size,sha256=sha256(p))
        for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json'])


def build_report():
    data=freeze_data();protocol=read(OUT/'protocol.json');bank=dataset('test',evaluation=True)
    test=list(jsonl(OUT/'test_runs.jsonl.gz'));best=[r for r in test if r['checkpoint']=='best']
    summaries=[];budgets=[];audit=Counter();curves={};failures=[];training_initial=[];job_times=[]
    raw={r['id']:load_instance(OUT/r['path']) for r in data['instances'] if r['split']!='test'}
    local={r['id']:load_instance(OUT/r['path']) for r in data['local_train']}
    for kind in ('proposed','d3qn'):
        for seed in SEEDS:
            folder=OUT/f'{kind}_seed_{seed}';lower=read(folder/'lower/audit.json');upper=read(folder/'upper/audit.json')
            complete=read(folder/'complete.json')
            job_times.append(dict(algorithm=kind,seed=seed,wall_seconds=complete['wall_seconds'],
                                  scope='whole seed pipeline, including initial validation and saves; parallel jobs overlap'))
            native=0;observed_event=0;frequency=Counter()
            for row in jsonl(folder/'lower/episodes.jsonl.gz'):
                i=local[row['instance']];r=row['result'];checked=check_schedule(i,schedule_from_dict(r['schedule'])).require_valid()
                if checked.Cmax!=r['Cmax']:raise ValueError('Local Cmax differs from actual records')
                n=trace_steps(r)
                if n!=row['event_steps_after']-row['event_steps_before']:raise ValueError('Physical budget differs from trace')
                observed_event+=n;native+=row['native_decisions'];frequency[row['instance']]+=1;audit['lower_training_schedules']+=1
            if observed_event!=lower['successful_event_steps'] or dict(frequency)!=lower['frequency']:
                raise ValueError('Lower counters/sampling mismatch')
            prefix_steps=0;upper_decisions=0
            for row in jsonl(folder/'upper/episodes.jsonl.gz'):
                i=raw[row['instance']];r=row['result'];check_result(i,r);audit['upper_training_schedules']+=1
                upper_decisions+=len(i.orders);audit['training_prefixes']+=check_prefixes(i,r)
                prefix_steps+=sum(global_trace_steps(p.get('result',p.get('feedback'))) for p in r['prefixes'])
            if prefix_steps!=upper['counters_train']['successful_event_steps']:raise ValueError('Upper EventEnv counts differ from prefix traces')
            for layer in ('lower','upper'):
                a=lower if layer=='lower' else upper
                for row in jsonl(folder/layer/'validation.jsonl.gz'):
                    i=raw[row['instance']];check_result(i,row['result']);check_prefixes(i,row['result']);audit['validation_schedules']+=1
                update_count=sum(u.get('optimizer_steps',1) for u in a['updates'])
                budgets.append(dict(algorithm=kind,seed=seed,layer=layer,seconds=a['seconds'],
                    complete_training_episodes=a.get('episodes'),native_policy_decisions=native if layer=='lower' else upper_decisions,
                    successful_EventEnv_steps=a['counters_train']['successful_event_steps'],
                    EventEnv_constructs=a['counters_train']['event_env_constructs'],EventEnv_resets=a['counters_train']['event_env_resets'],
                    optimizer_steps=update_count,update_calls=len(a['updates']),validation_checkpoints=len(a['checkpoints']),
                    validation_full_systems=len(a['checkpoints'])*6,best_point=a.get('best_point',a.get('best_episode')),
                    initial_validation=a['checkpoints'][0]['mean_Cmax'],best_validation=a['best_validation'],final_validation=a['checkpoints'][-1]['mean_Cmax'],
                    counters_validation=a['counters_validation'],initial_hash=a['initial_hash'],final_hash=a['final_hash']))
                curves[f'{kind}_{seed}_{layer}']=a['checkpoints']
            training_initial.append(dict(algorithm=kind,seed=seed,lower_initial=lower['initial_hash'],upper_initial=upper['initial_hash'],
                       lower_updated=lower['updated'],upper_updated=upper['updated'],frozen_lower_before=upper['lower_sha_before'],frozen_lower_after=upper['lower_sha_after']))
    for row in test:
        i=bank[row['instance']];check_result(i,row['result']);check_prefixes(i,row['result']);audit['test_schedules']+=1
    csv_file(OUT/'training_budget.csv',budgets);write(OUT/'training_budget.json',budgets);write(OUT/'initialization_and_freeze.json',training_initial)
    write(OUT/'job_wall_times.json',job_times)
    write(OUT/'validation_curves.json',curves)
    flat=[{k:v for k,v in r.items() if k!='result'} for r in test]
    csv_file(OUT/'test_all_checkpoints.csv',flat);write(OUT/'test_all_checkpoints.json',flat)
    per_case=[];per_seed=[]
    for kind in ('proposed','d3qn'):
        for seed in SEEDS:
            for checkpoint in ('initial','best','final'):
                r=[x['Cmax'] for x in test if x['algorithm']==kind and x['seed']==seed and x['checkpoint']==checkpoint]
                per_seed.append(dict(algorithm=kind,seed=seed,checkpoint=checkpoint,mean_Cmax=statistics.mean(r),std_instances=statistics.pstdev(r)))
        for name,i in bank.items():
            values=[r['Cmax'] for r in best if r['algorithm']==kind and r['instance']==name]
            per_case.append(dict(algorithm=kind,instance=name,mean_Cmax=statistics.mean(values),std_seed_population=statistics.pstdev(values),
                                 cv_seed_population=statistics.pstdev(values)/statistics.mean(values),n=3,
                                 factories=len(i.factories),orders=len(i.orders),stages=len(i.stages),release='nonzero' if any(o.release_time for o in i.orders) else 'all_zero'))
        values=[r['mean_Cmax'] for r in per_seed if r['algorithm']==kind and r['checkpoint']=='best']
        summaries.append(dict(algorithm=kind,mean_Cmax=statistics.mean(values),std_seed_means=statistics.pstdev(values),
                              seed_means=values,n=3,feasibility=1.0))
    write(OUT/'aggregate.json',summaries);write(OUT/'per_case.json',per_case);write(OUT/'per_seed.json',per_seed)
    csv_file(OUT/'per_case.csv',per_case);csv_file(OUT/'per_seed.csv',per_seed)
    fixed=read(OUT/'fixed_comparison.json');csv_file(OUT/'fixed_comparison.csv',fixed)
    fixed_summary=[]
    for label in ('round_robin','seeded_uniform','actual_proposed','actual_d3qn'):
        for kind in ('proposed','d3qn'):
            values=[r['Cmax'] for r in fixed if r['allocation']==label and r['lower_algorithm']==kind]
            fixed_summary.append(dict(allocation=label,lower=kind,mean_Cmax=statistics.mean(values),n=len(values)))
    write(OUT/'fixed_summary.json',fixed_summary)
    stages=[];factory_rows=[];diagnostics=[];fixed_details={};fixed_stage_rows=[];fixed_factory_rows=[]
    for row in best:
        detail=stage_diagnostics(bank[row['instance']],row['result']);diagnostics.append(dict(algorithm=row['algorithm'],seed=row['seed'],instance=row['instance'],**detail))
        identity={k:row[k] for k in ('algorithm','seed','instance')}
        stages.extend(dict(**identity,**s) for s in detail['stages'])
        for f,r in detail['factories'].items():factory_rows.append(dict(**identity,factory=f,**r))
    for row in jsonl(OUT/'fixed_executions.jsonl.gz'):
        check_result(bank[row['instance']],row['result']);audit['fixed_schedules']+=1
        detail=stage_diagnostics(bank[row['instance']],row['result'])
        fixed_details[row['id']]=detail
        identity=dict(execution_id=row['id'],algorithm=row['algorithm'],seed=row['seed'],instance=row['instance'])
        fixed_stage_rows.extend(dict(**identity,**s) for s in detail['stages'])
        fixed_factory_rows.extend(dict(**identity,factory=f,**r) for f,r in detail['factories'].items())
        diagnostics.append(dict(execution_id=row['id'],algorithm=row['algorithm'],seed=row['seed'],instance=row['instance'],scope='fixed diagnostic',**detail))
    write(OUT/'stage_diagnostics.json',diagnostics);csv_file(OUT/'primary_stage_records.csv',stages);csv_file(OUT/'primary_factory_records.csv',factory_rows)
    csv_file(OUT/'fixed_stage_records.csv',fixed_stage_rows);csv_file(OUT/'fixed_factory_records.csv',fixed_factory_rows)
    mechanisms=[]
    for label in ('round_robin','seeded_uniform','actual_proposed','actual_d3qn'):
        for kind in ('proposed','d3qn'):
            details=[fixed_details[r['execution_id']] for r in fixed if r['allocation']==label and r['lower_algorithm']==kind]
            metrics={key:statistics.mean(sum(f[key] for f in d['factories'].values()) for d in details)
                     for key in ('selected_duration_sum','candidate_excess_sum','active_WAIT_elapsed','global_WAIT_count','local_PASS_count')}
            mechanisms.append(dict(allocation=label,lower=kind,**metrics))
    write(OUT/'fixed_mechanism_summary.json',mechanisms)
    for row in best:
        counterpart=next(r for r in best if r['algorithm']!=row['algorithm'] and r['seed']==row['seed'] and r['instance']==row['instance'])
        initial=next(r for r in test if r['algorithm']==row['algorithm'] and r['seed']==row['seed'] and r['instance']==row['instance'] and r['checkpoint']=='initial')
        if row['Cmax']>counterpart['Cmax']:failures.append(dict(type='paired_algorithm_loss',algorithm=row['algorithm'],seed=row['seed'],instance=row['instance'],Cmax=row['Cmax'],counterpart=counterpart['Cmax']))
        if row['Cmax']>initial['Cmax']:failures.append(dict(type='worse_than_fresh_initial',algorithm=row['algorithm'],seed=row['seed'],instance=row['instance'],Cmax=row['Cmax'],initial=initial['Cmax']))
    for row in [r for r in test if r['checkpoint']=='final']:
        selected=next(r for r in best if r['algorithm']==row['algorithm'] and r['seed']==row['seed'] and r['instance']==row['instance'])
        initial=next(r for r in test if r['algorithm']==row['algorithm'] and r['seed']==row['seed'] and r['instance']==row['instance'] and r['checkpoint']=='initial')
        if row['Cmax']>selected['Cmax']:failures.append(dict(type='final_worse_than_validation_selected',algorithm=row['algorithm'],seed=row['seed'],instance=row['instance'],Cmax=row['Cmax'],selected=selected['Cmax']))
        if row['Cmax']>initial['Cmax']:failures.append(dict(type='final_worse_than_initial',algorithm=row['algorithm'],seed=row['seed'],instance=row['instance'],Cmax=row['Cmax'],initial=initial['Cmax']))
    write(OUT/'all_degradations.json',failures)
    strata=[]
    for field in ('factories','orders','release'):
        for value in sorted({str(r[field]) for r in per_case}):
            for kind in ('proposed','d3qn'):
                rows=[r for r in per_case if str(r[field])==value and r['algorithm']==kind]
                strata.append(dict(field=field,value=value,algorithm=kind,instances=len(rows),mean_Cmax=statistics.mean(r['mean_Cmax'] for r in rows),
                                    mean_within_case_seed_SD=statistics.mean(r['std_seed_population'] for r in rows),
                                    mean_within_case_CV=statistics.mean(r['cv_seed_population'] for r in rows)))
    write(OUT/'strata.json',strata);csv_file(OUT/'strata.csv',strata)
    history=list(jsonl(OUT/'historical_same_bank.jsonl.gz'));historical=[]
    for r in history:check_result(bank[r['instance']],r['result']);audit['historical_diagnostic_schedules']+=1
    for kind in ('proposed','d3qn'):
        values=[r['Cmax'] for r in history if r['algorithm']==kind]
        historical.append(dict(algorithm=kind,mean_Cmax=statistics.mean(values),n_seeds=len({r['seed'] for r in history if r['algorithm']==kind})))
    write(OUT/'historical_comparison.json',historical)
    gaps=read(OUT/'gap_decomposition.json');gap_summary={k:statistics.mean(r[k] for r in gaps) for k in ('gap','allocation_under_MAPPO','lower_at_D3QN_allocation','allocation_under_D3QN','lower_at_MAPPO_allocation')}
    write(OUT/'gap_summary.json',gap_summary)
    write(OUT/'schedule_audit.json',dict(audit,illegal=0,incomplete=0,resource_conflicts=0,
          lower_trace_steps_match=True,upper_prefix_trace_steps_match=True,scope='same independent final-record checker; no optimality or complete trace audit claim'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,4.5));x=np.arange(len(bank));width=.36
    for j,kind in enumerate(('proposed','d3qn')):
        rows=[r for r in per_case if r['algorithm']==kind]
        ax.bar(x+(j-.5)*width,[r['mean_Cmax'] for r in rows],width,yerr=[r['std_seed_population'] for r in rows],capsize=2,label=kind)
    ax.set_xticks(x,[n.replace('aligned_test_','') for n in bank]);ax.set(xlabel='New independent test instance',ylabel='Actual global Cmax',title='Aligned training: validation-selected models, three seeds')
    ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(OUT/'Cmax_comparison.png',dpi=150);fig.savefig(OUT/'Cmax_comparison.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for kind in ('proposed','d3qn'):
        for seed in SEEDS:
            for index,layer in enumerate(('lower','upper')):
                rows=curves[f'{kind}_{seed}_{layer}'];axes[index].plot([r['point'] for r in rows],[r['mean_Cmax'] for r in rows],label=f'{kind} {seed}')
    axes[0].set(xlabel='Successful lower EventEnv steps',ylabel='Validation global Cmax',title='Fixed-allocation lower validation')
    axes[1].set(xlabel='Full upper training episodes',ylabel='Validation global Cmax',title='Hierarchical upper validation')
    for a in axes:a.legend(fontsize=6);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'validation_curves.png',dpi=150);fig.savefig(OUT/'validation_curves.svg');plt.close(fig)
    curves_training={};fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for kind in ('proposed','d3qn'):
        for seed in SEEDS:
            for index,layer in enumerate(('lower','upper')):
                rows=list(jsonl(OUT/f'{kind}_seed_{seed}'/layer/'episodes.jsonl.gz'))
                points=[r['event_steps_after'] if layer=='lower' else r['episode'] for r in rows];values=[r['result']['Cmax'] for r in rows]
                curves_training[f'{kind}_{seed}_{layer}']=[dict(point=p,Cmax=c) for p,c in zip(points,values)]
                if len(values)>=12:axes[index].plot(points[11:],np.convolve(values,np.ones(12)/12,mode='valid'),label=f'{kind} {seed}')
    axes[0].set(title='Sampled local training Cmax (12-episode mean)',xlabel='Successful EventEnv steps',ylabel='Local Cmax')
    axes[1].set(title='Sampled global training Cmax (12-episode mean)',xlabel='Full upper episodes',ylabel='Global Cmax')
    for a in axes:a.legend(fontsize=6);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'training_curves.png',dpi=150);fig.savefig(OUT/'training_curves.svg');plt.close(fig)
    write(OUT/'training_curves.json',curves_training)
    means={r['algorithm']:r['mean_Cmax'] for r in summaries};gap=means['proposed']-means['d3qn']
    average_case_SD={k:statistics.mean(r['std_seed_population'] for r in per_case if r['algorithm']==k) for k in ('proposed','d3qn')}
    average_case_CV={k:statistics.mean(r['cv_seed_population'] for r in per_case if r['algorithm']==k) for k in ('proposed','d3qn')}
    stable='PPO–MAPPO' if average_case_SD['proposed']<average_case_SD['d3qn'] else ('D3QN' if average_case_SD['proposed']>average_case_SD['d3qn'] else '两者同分')
    historical_means={r['algorithm']:r['mean_Cmax'] for r in historical};old_gap=historical_means['proposed']-historical_means['d3qn']
    case_table=table(['新测试实例','厂/订单/阶段','PPO–MAPPO均值±SD','D3QN均值±SD'],
        [[name,f'{len(i.factories)}/{len(i.orders)}/{len(i.stages)}']+
          [f"{next(r for r in per_case if r['instance']==name and r['algorithm']==k)['mean_Cmax']:.2f} ± {next(r for r in per_case if r['instance']==name and r['algorithm']==k)['std_seed_population']:.2f}" for k in ('proposed','d3qn')] for name,i in bank.items()])
    seed_table=table(['算法','seed','初始测试均值','验证最佳测试均值','末上层/最佳下层测试均值'],
        [[k,s]+[f"{next(r for r in per_seed if r['algorithm']==k and r['seed']==s and r['checkpoint']==c)['mean_Cmax']:.3f}" for c in ('initial','best','final')] for k in ('proposed','d3qn') for s in SEEDS])
    stability_table=table(['算法','九例平均Cmax','三个seed均值的SD','九例内seed SD的平均','九例内CV的平均'],
        [[r['algorithm'],f"{r['mean_Cmax']:.3f}",f"{r['std_seed_means']:.3f}",f"{average_case_SD[r['algorithm']]:.3f}",f"{100*average_case_CV[r['algorithm']]:.2f}%"] for r in summaries])
    budget_table=table(['算法','seed','下层物理步','下层原生决策','下层回合','上层回合','下/上验证完整系统数','下/上训练秒'],
        [[k,s,next(r for r in budgets if r['algorithm']==k and r['seed']==s and r['layer']=='lower')['successful_EventEnv_steps'],
          next(r for r in budgets if r['algorithm']==k and r['seed']==s and r['layer']=='lower')['native_policy_decisions'],
          next(r for r in budgets if r['algorithm']==k and r['seed']==s and r['layer']=='lower')['complete_training_episodes'],240,'42/36',
          '/'.join(f"{next(r for r in budgets if r['algorithm']==k and r['seed']==s and r['layer']==l)['seconds']:.1f}" for l in ('lower','upper'))] for k in ('proposed','d3qn') for s in SEEDS])
    fixed_table=table(['相同分配方案','下层MAPPO平均全局Cmax','下层D3QN平均全局Cmax'],
        [[label]+[f"{next(r for r in fixed_summary if r['allocation']==label and r['lower']==k)['mean_Cmax']:.3f}" for k in ('proposed','d3qn')] for label in ('round_robin','seeded_uniform','actual_proposed','actual_d3qn')])
    mechanism_table=table(['固定分配','下层','平均所选工时总和','平均候选超额','平均主动WAIT时间合计'],
        [[r['allocation'],r['lower']]+[f"{r[k]:.3f}" for k in ('selected_duration_sum','candidate_excess_sum','active_WAIT_elapsed')]
         for r in mechanisms if r['allocation'] in ('round_robin','seeded_uniform')])
    fixed_delta={label:next(r['mean_Cmax'] for r in fixed_summary if r['allocation']==label and r['lower']=='proposed')-
                      next(r['mean_Cmax'] for r in fixed_summary if r['allocation']==label and r['lower']=='d3qn')
                 for label in ('round_robin','seeded_uniform')}
    diagnosis=('两种独立固定分配下MAPPO均较慢，说明本轮确有厂内质量差距，不能仅沿用RP2“主要是历史上层分厂迁移”的解释。上层分厂分量也须保留；在不同下层参考下两者权重会变化，不给出唯一因果百分比。'
               if gap>0 and all(v>0 for v in fixed_delta.values()) else
               '厂内差异随相同分配控制结果判断，不能只用总体排名断言唯一原因；上层分厂与下层策略存在耦合，参考依赖分解不能当作唯一因果比例。')
    winner='PPO–MAPPO' if gap<0 else ('D3QN' if gap>0 else '两者同分')
    recommendation=('当前同域最佳权重未获得总体优势，建议先依据已保存分厂/厂内诊断确认瓶颈，不直接改奖励或新增网络。可以进入正式负向/中性比较，但不应以本轮宣称提出方法优越。'
                    if gap>=0 else '同域预检中PPO–MAPPO获得平均优势，可以准备扩大正式独立实例和统计协议；仅3种子9例，尚不能宣称普遍优越或最终收敛。')
    report=f'''# P4-C04-F0-RP3：同域训练、公平性与真实调度质量

本轮从随机初始化分别训练下层MAPPO/单智能体D3QN，再冻结各自验证最佳下层，训练H2反馈PPO/上层D3QN。没有加载历史权重冒充新训练，没有H3交替、瓶颈采样、DE新搜索、新网络或奖励改写。原事件环境和算法核心SHA保持不变。

## 冻结数据和选择协议

12训练、6验证、9新测试原始JSON，生成种子分离，内容去重忽略ID、seed元数据及松弛时间上界后仍完全不同，并核对旧H2/H3-RP1/F0内容无重复。覆盖2/3厂、4—10订单、3—6阶段/订单、chain/fork_join/random、1—3站、异构H/R和0/非零释放。B生成器配置及释放时刻后处理规则完整保存，未改P4-C01。

共同厂内训练库58例，由12训练原实例的round_robin和固定seed均匀合法分配投影得到；两算法同一顺序循环。下层以原EventEnv成功START/WAIT步数6000为主预算，完整回合边界停止，原生工作站PASS不冒充物理步；不同排程每回合物理步不同，因此局部回合数及尾部曝光频次略有差异，全部保存，不声称原生Actor样本/算力完全相等。上层每种子240个完整回合，每训练原实例20次；所有6个训练任务结束前测试加载器拒绝调度，selection_complete.json记录选择门禁。

每1000下层物理步及48上层回合在相同6例验证集评分；下层固定同一round_robin分配，以真实全局Cmax选优；上层用自己的冻结下层执行完整分配。严格更低才替换，同分保留最早，初始可选。各阶段保留初始/最佳/末权重与真实梯度。预检仅用训练前两例：两算法四个阶段均更新，随后冻结6000/240预算；测试后没有追加回合。

算法结构、特征和原奖励保持原实现：MAPPO为共享Actor/集中Critic/站点顺序协调，终局厂内负Cmax/Tref；D3QN为Tianshou Double+Dueling/Replay/target/Adam，厂内增量时间奖励望远镜和为负Cmax/Tref。二者归一化尺度和信用分配方式仍是原算法的一部分，不宣称除了算法名外所有设计完全相同。参数配置取原L2-RP1/H2及F0实现，预检后固定；旧D3QN网络参数结构不变，静态最大228候选使用256容量，1024回放容量用于CPU内存预算。

## 独立测试结果

{case_table}

验证最佳正式均值：PPO–MAPPO **{means['proposed']:.3f}**，D3QN **{means['d3qn']:.3f}**，PPO减D3QN为**{gap:+.3f}**；相对改善率( D3QN−PPO )/D3QN为**{-100*gap/means['d3qn']:+.2f}%**。本轮平均较优者为{winner}。每例SD为3个真实训练种子总体标准差，不复制结果凑样本。

{seed_table}

{stability_table}

正式分数仅使用验证最佳上层及其训练时冻结的最佳下层；末上层同样配最佳下层，未将未配套的lower_final擅自用于选分。lower_final的表现另保留在固定验证轨迹。初始和末测试均只诊断，不依据其测试成绩改选。全部测试完整可行，单次推断时间、各厂Cmax、候选、顺序、WAIT/PASS、资源占用和原始trace全部归档。

## 真实交互及成本

{budget_table}

训练预算及优化器步数、EventEnv构造/重置/成功step、每阶段验证调用均在training_budget.csv/json；job_wall_times.json另记录各作业包含初始验证、模型保存的全流程墙钟时间。下层物理步由原始trace的START+TIME_ADVANCE重新逐回合核对，上层物理步由全部前缀trace核对，避免重复计算最终前缀与最终结果。上层每回合的订单数和前缀次数相同，但已分配活动工厂数随策略而变，实际EventEnv次数并非强制相等，已如实记录。PPO原FactoryCoordinator方法计数与D3QN投影包装不同，不能以该单一方法调用数代替统一EventEnv口径。

原生MAPPO微决策、Q更新与PPO更新机制不同，梯度次数不强求相等；实际预算记录表明控制的是物理环境交互和完整系统评估，不是所有计算开销完全相同。计时含周期验证，不含初始验证；多个CPU单线程进程交错运行，阶段秒数不能相加当作总墙钟或纯算法速度排名。配置、调用及原始日志允许复核全部差异。

## 固定相同订单分配的下层对照

{fixed_table}

统一round_robin下MAPPO减D3QN为{fixed_delta['round_robin']:+.3f}，固定seed合法分配下为{fixed_delta['seeded_uniform']:+.3f}。这两类未经过上层择优的控制直接检验厂内质量；正数表示此分配集合下MAPPO较慢，负数表示更快。结合下面两种分厂参考分解，而非仅凭总排名定位差距。

{diagnosis}

同一测试实例、同一seed的两种下层均执行四类完全相同合法分配，216个诊断标签仅作分析，不替换主成绩；重复分配仅去重实际执行。正负差距的两种参考恒等分解：平均总差{gap_summary['gap']:+.3f} = 固定MAPPO下分厂{gap_summary['allocation_under_MAPPO']:+.3f} + D3QN分配下厂内{gap_summary['lower_at_D3QN_allocation']:+.3f}；反向为固定D3QN分厂{gap_summary['allocation_under_D3QN']:+.3f} + PPO分配下厂内{gap_summary['lower_at_MAPPO_allocation']:+.3f}。分量依赖参考分配，不能推广为某算法所有场景的独立因果效应。

stage_diagnostics.json保留候选总工时及相对同厂最短候选的超额、真实执行顺序、所选资源忙等待区间、PASS及实际WAIT。不同候选会改变竞争和可并行性，最短候选集合未必可行。未做固定候选/固定顺序的额外训练或穷举，故候选与排序/等待各自独立贡献仍未确认；不只凭Cmax归因。全部paired_algorithm_loss及较随机初始更差条目保存在all_degradations.json。

{mechanism_table}

上表是同分配、同stage集合的实际记录描述量：工时差值反映具体候选选择不同，主动WAIT是有合法START时仍推进真实事件的证据。它们不是可相加的Cmax因果分量；不同工厂并行，且合法主动WAIT有时能够改善最终Cmax（既有14/16案例仍保留）。不能把所有WAIT直接叫作浪费。fixed_stage_records.csv和fixed_factory_records.csv可逐一复核人机组合、顺序、DAG等待与占用。

## 稳定性、规模、释放与资源配置

strata.csv/json按工厂数、订单数和零/非零释放分层给出均值及每实例种子波动。不同维度在这9例配方中相关，分层只是描述，不构成独立因果检验；不能把工时、DAG及人机配置差异都归咎于规模。两算法3种子均合法，性能稳定性须结合每实例SD、每seed九例均值与各层波动，不凭单次最好结果判断。

按“每实例三个seed总体SD再对九例平均”的描述指标，本轮{stable}波动较小（PPO–MAPPO {average_case_SD['proposed']:.3f}，D3QN {average_case_SD['d3qn']:.3f}）；尺度归一化的平均CV分别为{100*average_case_CV['proposed']:.2f}%和{100*average_case_CV['d3qn']:.2f}%，两种指标均完整报告。这不是普遍稳定性结论；每个资源/释放分层的原始波动都保留，不能用平均掩盖某一规模退化。

## 原先差距有多少来自训练域

RP2在旧3例中的差距为PPO减D3QN +4.167，不能直接和新9例结果相减解释域效应。本轮另外固定旧RP2全部历史模型，在同一新9例事后推断：旧PPO均值{historical_means['proposed']:.3f}（3上层seed）、旧D3QN {historical_means['d3qn']:.3f}（2seed），差{old_gap:+.3f}；新同域差{gap:+.3f}，同一测试银行上的差距变化为{old_gap-gap:+.3f}。该变化同时包含重新随机训练、训练预算、样本量/种子及训练域变化，**不能将其某个百分比单独归因为训练域**。纯域效应还需同预算同初始化的旧域重新训练对照，本轮未扩大为该实验。

## 最终判断及边界

{recommendation}

实现层面已具备真实完整调度比较、固定分配诊断与验证选优能力。公平性已明显优于直接比较历史权重，但仅9独立实例、3种子和固定的一轮预算，不能据此宣称收敛、普遍稳定或严格等算力。若仍落后，优先依上述受控分配和厂内记录定位，不自动改奖励、堆叠网络或修改模型，也不追加第二轮追逐测试表现。

全部使用原EventEnv和validation/consistency.py；本报告的独立检查是最终记录一致性，不是最优性证明或完整trace审计。DE保持原源代码，旧DE结果只作历史资料，未混入本轮主表。运行入口python -m formal_benchmark.run_aligned_training，数据/试验/选择/测试与模型SHA均保存，测试见pytest.txt。

执行记录另保留两个外层PowerShell队列在全部Python训练结束后发生的重定向语法错误（orchestration目录）。控制台原文已恢复归档；六份训练完成凭据、模型和原始训练/验证日志均成功且通过检查，没有因日志重定向重训或更换成绩。这是外层日志包装问题，非隐藏的调度不可行或算法失败。
'''
    (OUT/'同域训练与公平性验证报告.md').write_text(report,encoding='utf-8')
    write(OUT/'environment.json',dict(python=sys.version,torch=__import__('torch').__version__,numpy=np.__version__,device='cpu',base_commit=protocol['base_commit']))
    manifest()
    print('aligned report',means,'gap',gap,flush=True)


if __name__=='__main__':build_report()
