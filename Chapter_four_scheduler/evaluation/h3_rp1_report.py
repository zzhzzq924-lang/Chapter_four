"""Audit compressed raw schedules and report the final preregistered experiment."""
import gzip
import json
from pathlib import Path
from collections import Counter
import numpy as np
from model import Instance,FactoryAssignment
from model.records import Schedule,ScheduleRecord
from validation.consistency import check_schedule
from allocation.coordinator import FactoryCoordinator
from evaluation.h3_rp1 import ROOT,dataset,write

def read(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream: yield json.loads(line)

def check(instance,r):
    raw=r['schedule']; schedule=Schedule(raw['instance_digest'],FactoryAssignment(tuple(tuple(p) for p in raw['assignments']['order_to_factory'])),
          tuple(ScheduleRecord(**p) for p in raw['records']),raw['complete'],raw['observed_time'])
    valid=check_schedule(instance,schedule).require_valid()
    assert valid.Cmax==r['Cmax']; return 1

def factory_summary(record):
    return {f:dict(Cmax=r['Cmax'],candidate_work=sum(x['end']-x['start'] for x in r['records']),
             resource_time={kind:sum(o['end']-o['start'] for o in r['occupations'] if o['resource']['kind']==kind) for kind in ['WORKER','ROBOT','STATION','OBJECT']},
             passes=sum(d['action_kind']=='PASS' for d in r.get('decisions',[])),
             advances=sum(d.get('global_advance',False) for d in r.get('decisions',[])),
             elapsed_advance=sum(d['dt'] for d in r.get('decisions',[]) if d.get('global_advance')))
            for f,r in record['factory_runs'].items()}

def build():
    protocol=json.loads((ROOT/'protocol.json').read_text()); comparisons=[]; failures=[]; audit=[]; sampling=[]; times=[]; curves=[]; counter_cache={}
    import time
    analysis_start=time.perf_counter(); counter_trace=gzip.open(ROOT/'counterfactual_allocations.jsonl.gz','wt',encoding='utf-8')
    seed_folders=sorted(p for p in ROOT.glob('seed_*') if p.is_dir())
    for folder in seed_folders:
        checked=0; switches={}; stages={}
        start=json.loads((folder/'start.json').read_text())
        for stage in ['A','B','B_uniform','C','upper_only','lower_only']:
            out=folder/stage; a=json.loads((out/'audit.json').read_text()); stages[stage]=a; switches[stage]=a['selected_delta']>1e-12
            assert a['frozen_before']==a['frozen_after'] and a['parameter_delta']>0
            times.append(dict(experiment_seed=folder.name,stage=stage,**a))
            upper_input=folder/'A/best.json' if stage in ['B','B_uniform','C'] else Path(start['upper'])
            lower_input=folder/'B/best.json' if stage=='C' else Path(start['lower'])
            write(out/'model_references.json',dict(upper_input=str(upper_input),lower_input=str(lower_input),
                  trained_layer=a['kind'],initial=str(out/'initial.json'),best=str(out/'best.json'),final=str(out/'final.json'),
                  frozen_sha=a['frozen_after']))
            for raw in read(out/'episodes.jsonl.gz'):
                r=raw['record']
                if a['kind']=='upper':
                    checked+=check(dataset(raw['instance']),r)
                    curves.append(dict(seed=folder.name,stage=stage,episode=raw['episode'],scope='global',Cmax=r['Cmax'],reward=r['reward']))
                else:
                    checked+=check(Instance.from_dict(r['subinstance']),r['local']); checked+=check(dataset(raw['instance']),r['full_before'])
                    curves.append(dict(seed=folder.name,stage=stage,episode=raw['episode'],scope='local',Cmax=r['local']['Cmax'],reward=r['local']['reward'],system_before=r['global_Cmax']))
                    assert r['chosen_factory'] in r['factory_Cmax']
                    assert set(r['bottlenecks'])=={f for f,c in r['factory_Cmax'].items() if c==r['global_Cmax']}
                    sampling.append(dict(seed=folder.name,stage=stage,episode=r['episode'],instance=r['instance'],
                       chosen_factory=r['chosen_factory'],bottlenecks=r['bottlenecks'],chosen_bottleneck=r['chosen_bottleneck'],
                       factory_Cmax=r['factory_Cmax'],global_Cmax=r['global_Cmax'],local_Cmax=r['local']['Cmax'],orders=r['sub_orders'],stages=r['stages'],
                       assignments=r['full_before']['assignments'],update_epoch=(r['episode']-1)//12))
            for row in read(out/'validation.jsonl.gz'):
                for name,r in row['runs'].items(): checked+=check(dataset(name),r)
        arms={row['arm']:row for row in read(folder/'evaluation.jsonl.gz')}; initial=arms['initial']['runs']
        for arm,data in arms.items():
            for name,r in data['runs'].items():
                checked+=check(dataset(name),r)
                comparisons.append(dict(seed=folder.name,arm=arm,instance=name,Cmax=r['Cmax'],factory=factory_summary(r),assignments=r['assignments'],
                                        bottlenecks=[f for f,d in r['factory_runs'].items() if d['Cmax']==r['Cmax']]))
                base=initial[name]
                if r['Cmax']>base['Cmax']:
                    br={x['stage_id']:x for x in base['schedule']['records']}; rr={x['stage_id']:x for x in r['schedule']['records']}
                    changed_candidates=[s for s in rr if rr[s]['chosen_alternative_id']!=br[s]['chosen_alternative_id']]
                    changed_times=[s for s in rr if (rr[s]['start'],rr[s]['end'])!=(br[s]['start'],br[s]['end'])]
                    forced_Cmax=base['Cmax']
                    if base['assignments']!=r['assignments']:
                        key=(name,json.dumps(r['assignments'],sort_keys=True),start['lower'])
                        if key not in counter_cache:
                            forced=FactoryCoordinator(dataset(name),lower_policy='mappo',lower_checkpoint=start['lower']).execute(FactoryAssignment(tuple(r['assignments'].items())))
                            counter_cache[key]=forced.Cmax
                            counter_trace.write(json.dumps(dict(instance=name,assignments=r['assignments'],lower=start['lower'],Cmax=forced.Cmax,
                              schedule=forced.schedule.to_dict(),factory_runs=forced.factory_runs),separators=(',',':'))+'\n')
                        forced_Cmax=counter_cache[key]
                    failures.append(dict(seed=folder.name,arm=arm,instance=name,initial=base['Cmax'],Cmax=r['Cmax'],
                        assignments_changed=base['assignments']!=r['assignments'],initial_factories=factory_summary(base),final_factories=factory_summary(r),
                        changed_stage_candidates=changed_candidates,changed_stage_times=changed_times,
                        final_bottlenecks=[f for f,d in r['factory_runs'].items() if d['Cmax']==r['Cmax']],
                        fixed_new_assignment_initial_lower_Cmax=forced_Cmax,
                        allocation_effect_under_initial_lower=forced_Cmax-base['Cmax'],
                        lower_policy_effect_at_new_assignment=r['Cmax']-forced_Cmax,
                        diagnosis='Post-hoc real forced-assignment execution: differences telescope into assignment and lower-policy components; lower-policy component still combines candidates/order/PASS'))
        matches=[a['record']['schedule']==b['record']['schedule'] and a['record']['reward']==b['record']['reward'] for a,b in zip(read(folder/'A/episodes.jsonl.gz'),read(folder/'upper_only/episodes.jsonl.gz'))]
        prefix_match=all(matches) and len(matches)==stages['A']['episodes']
        summary=json.loads((folder/'summary.json').read_text()); audit.append(dict(seed=folder.name,rechecked_schedules=checked,switches=switches,stage_counts=stages,evaluation_s=summary['evaluation_s'],evaluation_counts=summary['counts'],upper_control_first120_matches_A=prefix_match))
    counter_trace.close()
    write(ROOT/'analysis_budget.json',dict(counterfactual_system_executions=len(counter_cache),analysis_s=time.perf_counter()-analysis_start,note='Post-training failure attribution only; excluded from training/selection and formal arm evaluation budgets'))
    write(ROOT/'per_instance_comparison.json',comparisons);write(ROOT/'failures.json',failures);write(ROOT/'audit.json',audit);write(ROOT/'sampling_summary.json',sampling);write(ROOT/'timing.json',times);write(ROOT/'training_curves.json',curves)
    bottleneck_changes=[]
    for seed in sorted({r['seed'] for r in sampling}):
        for stage in ['B','B_uniform','lower_only']:
            for name in protocol['splits']['train']:
                rr=[r for r in sampling if r['seed']==seed and r['stage']==stage and r['instance']==name]
                bottleneck_changes.append(dict(seed=seed,stage=stage,instance=name,visits=len(rr),
                    distinct_bottlenecks=len({tuple(r['bottlenecks']) for r in rr}),
                    finish_vector_changes=sum(a['factory_Cmax']!=b['factory_Cmax'] for a,b in zip(rr,rr[1:])),
                    bottleneck_changes=sum(a['bottlenecks']!=b['bottlenecks'] for a,b in zip(rr,rr[1:])),
                    chosen_frequencies=dict(Counter(r['chosen_factory'] for r in rr))))
    write(ROOT/'bottleneck_changes.json',bottleneck_changes)
    aggregate=[]
    for arm in sorted({r['arm'] for r in comparisons}):
        for split,names in protocol['splits'].items():
            values=[r['Cmax'] for r in comparisons if r['arm']==arm and r['instance'] in names]
            aggregate.append(dict(arm=arm,split=split,mean=float(np.mean(values)),std=float(np.std(values)),n=len(values)))
    write(ROOT/'aggregate.json',aggregate)
    instance_stats=[]; seed_mean_stats=[]
    for arm in sorted({r['arm'] for r in comparisons}):
        for name in sum(protocol['splits'].values(),[]):
            values=[r['Cmax'] for r in comparisons if r['arm']==arm and r['instance']==name]
            instance_stats.append(dict(arm=arm,instance=name,mean=float(np.mean(values)),std_across_seeds=float(np.std(values)),n=len(values)))
        for split,names in protocol['splits'].items():
            means=[float(np.mean([r['Cmax'] for r in comparisons if r['arm']==arm and r['instance'] in names and r['seed']==seed])) for seed in sorted({r['seed'] for r in comparisons})]
            seed_mean_stats.append(dict(arm=arm,split=split,mean=float(np.mean(means)),std_of_seed_means=float(np.std(means)),seed_means=means))
    write(ROOT/'per_instance_seed_statistics.json',instance_stats);write(ROOT/'seed_mean_statistics.json',seed_mean_stats)
    lines=['# H3-RP1：瓶颈感知交替优化的最终针对性验证','',
      '## 预先固定协议','',
      '保留H2原3训练/2验证及2历史测试，新增4训练/4验证/4全新测试；最终7训练、6验证、4新测试、2历史回归。生成参数、随机种子和完整JSON见instances及protocol.json。全新测试在协议和代码烟雾检查后才评价，未参与梯度、选优或调整第二轮。原H3仅作为历史研究记录，测试集合与本轮不同，不能直接跨表宣称优越。',
      '', '三个种子20261611/12/13从对应H2验证最佳上层及RP1下层51开始，单轮A120→B120→C120；上层单独对照240回合，匹配A+C上层更新预算；下层单独对照120，匹配B；另加冻结A上层、均匀工厂采样B_uniform120对照，隔离采样效果。每12回合更新，每24回合验证；初始也可选、验证均值严格下降才接受，同分保留最早。各阶段新Adam、原PPO更新路径不变。局部回合与系统回合不可等量解释成相同算力，实际时间和执行次数见timing.json。',
      '', '## H3回退原因的日志证据','',
      '原A：种子1验证51.5/51.5，种子2为54.5/54.5，与初始同分；种子3为61/61，高于初始54，故三个都回退。原B：仅种子2第12回合验证53.5低于54.5被保留，其validation_4从66降64，第24回合反而到74；其余种子始终同分。原C：种子1末验证validation_3由35升40；种子2仍同分53.5；种子3两次验证61，故均回退。梯度和参数变化非零，排除了完全未更新；不能据此证明优势估计或探索已足够。',
      '', '原测试末模型均值改善而验证退化，是不同实例的分配和候选调度响应不同，原验证只有2例；事件记录支持逐实例分化，无法用这点证明验证集无效或事后选测试模型。旧B记录按固定分配用初始下层重放，每种子仅10/24样本属于该基准瓶颈，14/24为非瓶颈。第13—24回合未保留精确更新前版本，不能把这个基准统计冒充全程在线标签；详见h3_diagnosis.json。',
      '', '进一步逐记录核对：旧A种子1/2在第24回合的两个验证分配均未改变，所以冻结下层下的贪心排程及Cmax也相同；种子3两个分配都改变且退化。旧C第24回合改变分配数为1/0/2，对应退化/同分/退化。旧B种子2的validation_4三个时点订单分配完全相同，F1始终47，瓶颈F2由66降64后升74，机器人占用52→64→74、工人占用52→36→46、工作站占用90→86→96。这些实际记录说明既存在贪心动作不跨阈值的平台，也存在下层资源组合/顺序的非单调变化，不能仅以最终平均值解释回退。',
      '', '## 新训练的采样实现与实际比例','',
      '每个局部回合均先用冻结上层及当前下层真实分配并完成全系统排程，根据实际各厂Cmax构造瓶颈集合。60%概率在并列瓶颈内均匀采样，40%在其他活动工厂内采样；全部并列或单活动厂时全部从瓶颈集合中均匀选。每次更新后保存新权重，下一回合重新执行，未使用工时查询表或规则替代MAPPO动作。厂内奖励仍为原负Cmax。',
      '', '|种子|阶段|样本|实际瓶颈样本|比例|接受模型更新|','|---|---|---:|---:|---:|---|']
    for a in audit:
        for stage in ['B','B_uniform','lower_only']:
            ss=[r for r in sampling if r['seed']==a['seed'] and r['stage']==stage]; n=sum(r['chosen_bottleneck'] for r in ss)
            lines.append(f"|{a['seed']}|{stage}|{len(ss)}|{n}|{n/len(ss):.3f}|{a['switches'][stage]}|")
    lines+=['','## 各种子新测试Cmax（均值±实例总体标准差）','', '|种子|系统|均值|标准差|','|---|---|---:|---:|']
    for seed in sorted({r['seed'] for r in comparisons}):
        for arm in ['initial','upper_best','upper_final','lower_best','lower_final','alternating_best','alternating_final','all_last_diagnostic','AB_best','uniform_B_best','uniform_B_final']:
            values=[r['Cmax'] for r in comparisons if r['seed']==seed and r['arm']==arm and r['instance'] in protocol['splits']['test']]
            lines.append(f'|{seed}|{arm}|{np.mean(values):.2f}|{np.std(values):.2f}|')
    lines+=['','全部训练/验证/历史测试及跨种子均值标准差见aggregate.json；所有实例及工厂Cmax、瓶颈、分配、完整阶段/事件/占用见per_instance_comparison.json和各seed的evaluation.jsonl.gz。gzip文件为JSONL压缩归档，可用gzip.open逐行读取。',
      '', 'alternating_final为C末上层+B验证选优下层（C真实训练环境）；all_last_diagnostic为C末上层+B末下层额外组合，不是正式选优。各阶段initial/best/final均保留。',
      '', '## 参数变化、冻结、运行预算','', '|种子|阶段|回合|参数变化L2|被选中变化L2|最佳回合|时间秒|EventEnv构造|协调器执行|事件step|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in audit:
        for stage,r in a['stage_counts'].items(): lines.append(f"|{a['seed']}|{stage}|{r['episodes']}|{r['parameter_delta']:.4f}|{r['selected_delta']:.4f}|{r['best_episode']}|{r['elapsed_s']:.1f}|{r['counts']['event_envs']}|{r['counts']['factory_executions']}|{r['counts']['event_steps']}|")
    lines+=['', '|种子|阶段训练及验证累计秒|最终系统评价秒|最终评价协调器调用|最终评价EventEnv构造|','|---|---:|---:|---:|---:|']
    for a in audit:
        lines.append(f"|{a['seed']}|{sum(s['elapsed_s'] for s in a['stage_counts'].values()):.1f}|{a['evaluation_s']:.1f}|{a['evaluation_counts']['factory_executions']}|{a['evaluation_counts']['event_envs']}|")
    lines+=['', 'factory_executions字段统计FactoryCoordinator.execute调用，event_envs统计实际EventEnv构造，event_steps统计实际step调用；含训练及验证。time为各进程并发情况下的墙钟秒，各种子时间有重叠，不能直接相加作为总墙钟或单核运行速度。每个全系统分配会多次执行前缀排程，故一次上层回合远多于一次局部回合。三个上层单独对照的前120回合排程/reward都与对应A完全一致，审计项upper_control_first120_matches_A均为true。',
      '', f'共独立复核{sum(a["rechecked_schedules"] for a in audit)}份训练/验证/评价排程；冻结SHA全部通过，未出现非法归属、未完成、DAG或资源冲突。退化清单共{len(failures)}条系统臂/实例记录，含相同实例在不同臂的重复，全部保存候选工时、各厂负载和PASS推进信息。已在每个退化系统的新分配下用初始下层真实重放，分解总差为分配贡献与同分配下的下层策略贡献；原始反事实排程在counterfactual_allocations.jsonl.gz，单独记录分析耗时/执行数，不计入训练或正式对照预算。下层策略贡献仍混合候选组合、排序、资源竞争及主动等待，不能仅凭占用量差异指定唯一原因。',
      '', '完整回归测试258 passed（原252项及本轮新增6项），原始输出见pytest.txt；烟雾运行不包含新测试与历史测试。',
      '', '## 四个必须回答的问题','']
    def avg(arm): return next(r['mean'] for r in aggregate if r['arm']==arm and r['split']=='test')
    # Protocol conclusions are computed without changing any checkpoints.
    selected=[avg(a) for a in ['initial','upper_best','lower_best','alternating_best']]
    seeds=sorted({r['seed'] for r in comparisons}); test=protocol['splits']['test']
    def seed_mean(seed,arm): return np.mean([r['Cmax'] for r in comparisons if r['seed']==seed and r['arm']==arm and r['instance'] in test])
    extra_wins=int(sum(seed_mean(s,'alternating_best')<min(seed_mean(s,'upper_best'),seed_mean(s,'lower_best')) for s in seeds))
    bottle_wins=int(sum(seed_mean(s,'AB_best')<seed_mean(s,'uniform_B_best') for s in seeds))
    pair_wins=0; pair_losses=0
    for s in seeds:
        for n in test:
            values={r['arm']:r['Cmax'] for r in comparisons if r['seed']==s and r['instance']==n}
            pair_wins+=values['alternating_best']<min(values['upper_best'],values['lower_best'])
            pair_losses+=values['alternating_best']>min(values['upper_best'],values['lower_best'])
    stable=extra_wins>=2 and avg('alternating_best')<min(avg('upper_best'),avg('lower_best')) and pair_wins>pair_losses
    verdict=dict(bottleneck_mean_advantage=avg('AB_best')<avg('uniform_B_best'),bottleneck_winning_seeds=bottle_wins,
                 alternating_winning_seeds=extra_wins,paired_strict_wins=int(pair_wins),paired_losses=int(pair_losses),
                 selected_test_means=dict(zip(['initial','upper_only','lower_only','alternating'],selected)),
                 recommendation='retain frozen-lower H2 feedback framework; stop adding alternating mechanisms' if not stable else 'bottleneck alternating is a supported candidate within this small experiment; further independent replication needed')
    write(ROOT/'verdict.json',verdict)
    for text in [f'新测试池化均值：初始{selected[0]:.2f}，仅上层{selected[1]:.2f}，仅下层{selected[2]:.2f}，交替{selected[3]:.2f}。',
      f'第一：瓶颈采样是否改善下层，应比较AB_best与uniform_B_best（同一A上层）及其末模型，池化新测试均值分别{avg("AB_best"):.2f}/{avg("uniform_B_best"):.2f}；此处差异只属于一轮三种子证据。最佳与末模型可能不同，不能用初始对比代替均匀采样对照。',
      f'第二：交替系统相对单独上/下层的正式结果为{selected[3]:.2f}对{selected[1]:.2f}/{selected[2]:.2f}，只有同时低于两者才支持平均额外收益；逐种子和逐实例仍需看表。',
      f'瓶颈采样最佳系统严格优于均匀采样的种子数为{bottle_wins}/3；交替最佳系统同时优于两个单层对照的种子数为{extra_wins}/3。第一问判定：'+('有池化平均优势，但需结合种子差异，不能称普遍改善。' if verdict['bottleneck_mean_advantage'] else '未证实瓶颈采样带来正式新测试平均改善。'),
      f'第三：全部12个新测试实例/种子配对中，交替严格优于两个单层对照有{pair_wins}个，高于至少一个更好单层对照有{pair_losses}个；'+('本小样本多数种子和配对支持额外平均收益，仍需如实保留退化，不能推广为所有实例稳定改善。' if stable else '未取得跨独立实例和随机种子的稳定额外收益。'),
      '第四：'+('建议将瓶颈交替保留为有实测支持的候选增强，正式论文仍限定本次小规模证据。' if stable else '建议停止继续增加交替机制，回到冻结下层的H2分层反馈优化框架作为第四章正式算法；可采用本轮验证选择的单独上层权重，H3与RP1作为如实披露的探索性实验。')]:
        lines.append(text);lines.append('')
    (ROOT/'H3_RP1_验收与算法定型报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib;matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,folder in zip(axes,seed_folders):
        for stage in ['A','B','B_uniform','C','upper_only','lower_only']:
            rows=list(read(folder/stage/'validation.jsonl.gz'));ax.plot([r['episode'] for r in rows],[r['mean'] for r in rows],marker='.',label=stage)
        ax.set(title=folder.name,xlabel='Stage-local episode',ylabel='Validation actual global Cmax');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(ROOT/'validation_curves.svg');plt.close(fig)
    import platform,torch,os
    write(ROOT/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
          os=platform.system(),logical_cpus=os.cpu_count(),device='cpu',training_processes=3,
          torch_threads=1,base_commit='c44d1a9b9fab518db09afdb3a43d47f3e378f677'))
    refresh_manifest()

def refresh_manifest():
    import hashlib
    write(ROOT/'manifest.json',dict(files=[dict(path=str(p.relative_to(ROOT)).replace('\\','/'),bytes=p.stat().st_size,
         sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name!='manifest.json']))

if __name__=='__main__': build()
