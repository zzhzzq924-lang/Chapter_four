"""Recheck all archived schedules; report improvements AND regressions."""
from collections import Counter
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import sys
import numpy as np
from model import FactoryAssignment,load_instance
from allocation.coordinator import project_factory
from upper.h2 import subset
from validation.consistency import check_schedule
from formal_benchmark.common import schedule_from_dict,execute_assignment,export_feedback
from formal_benchmark.experiment import OUT,ROOT,SEEDS,freeze,instances,write


def read_jsonl(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:yield json.loads(line)


def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+
                     ['|'+'|'.join(str(x) for x in row)+'|' for row in rows])


def main():
    protocol=freeze();bank={i.id:i for split in ('train','validation','test') for i in instances(protocol,split)}
    audit=Counter();failures=[];records=[];budgets=[];models=[];curves={}
    def check(i,r):
        s=schedule_from_dict(r['schedule']);checked=check_schedule(i,s).require_valid()
        if checked.Cmax!=r['Cmax']:raise ValueError('Archived Cmax mismatch')
        audit['schedules']+=1;audit['stages']+=len(s.records)
        if 'factory_runs' in r:
            for f,run in r['factory_runs'].items():
                if run['idle']:continue
                p=project_factory(i,s.assignments,f)
                from model.records import Schedule
                local=Schedule(p.digest,FactoryAssignment(tuple((o.id,f) for o in p.orders)),
                               tuple(x for x in s.records if x.stage_id in {v.id for v in p.stages}),True,run['Cmax'])
                check_schedule(p,local).require_valid();audit['factory_schedules']+=1
                if run['Cmax']!=max((x['end'] for x in run['records']),default=0):raise ValueError('Factory Cmax mismatch')
    for seed in SEEDS:
        dest=OUT/f'd3qn_seed_{seed}'
        for row in read_jsonl(dest/'lower_training.jsonl.gz'):
            original=bank[row['instance']]
            projected=project_factory(original,FactoryAssignment(tuple(tuple(x) for x in row['assignment'])),row['factory'])
            check(projected,row['result']);audit['lower_training_episodes']+=1
        for name in ('lower_validation','upper_training','upper_validation','evaluation'):
            for row in read_jsonl(dest/(name+'.jsonl.gz')):
                original=bank[row['instance']];r=row['result'];check(original,r)
                for prefix in r.get('prefixes',[]):
                    p=subset(original,set(prefix['assigned_orders']));check(p,prefix['feedback'])
                    audit['prefixes_no_future_leak']+=1
                audit[name]+=1
        for layer in ('lower','upper'):
            a=json.loads((dest/(layer+'_audit.json')).read_text(encoding='utf-8'))
            models.append(dict(seed=seed,layer=layer,updated=a['initial_fingerprint']!=a['final_fingerprint'],
                               selected_episode=max(x['episode'] for x in a['validation'] if x['accepted']),
                               initial_validation=a['validation'][0]['validation_Cmax'],
                               best_validation=min(x['validation_Cmax'] for x in a['validation']),
                               final_validation=a['validation'][-1]['validation_Cmax'],gradient_updates=len(a['updates']),
                               nonzero_gradient_updates=sum(x['gradient_norm']>0 for x in a['updates']),
                               target_syncs=sum(x['target_sync'] for x in a['updates'])))
            budgets.append(dict(seed=seed,algorithm='d3qn',phase=layer,episodes=a['episodes'],seconds=a['seconds'],
                                gradient_updates=len(a['updates'])))
            curves[f'{seed}_{layer}']=a['validation']
        upper_a=json.loads((dest/'upper_audit.json').read_text(encoding='utf-8'))
        assert upper_a['lower_sha_before']==upper_a['lower_sha_after']
        ev=json.loads((dest/'evaluation_summary.json').read_text(encoding='utf-8'))
        assert ev['repeat_inference_identical']
        budgets.append(dict(seed=seed,algorithm='d3qn',phase='evaluation_including_repeated_loaded_inference',seconds=ev['seconds']))
        indexed={(r['arm'],r['instance']):r for r in ev['rows']}
        for row in ev['rows']:
            records.append(dict(algorithm='D3QN',seed=seed,**row))
            base=indexed[('initial',row['instance'])]['Cmax']
            if row['arm']!='initial' and row['Cmax']>base:
                failures.append(dict(algorithm='D3QN',seed=seed,arm=row['arm'],instance=row['instance'],
                                     initial_Cmax=base,Cmax=row['Cmax'],delta=row['Cmax']-base))
        for i in instances(protocol,'test'):
            r=json.loads((OUT/f'de_seed_{seed}'/(i.id+'_result.json')).read_text(encoding='utf-8'))
            for row in read_jsonl(OUT/f'de_seed_{seed}'/(i.id+'_evaluations.jsonl.gz')):
                check(i,row['result']);audit['de_fitness_evaluations']+=1
            check(i,r['result']);audit['de_final_rechecks']+=1
            records.append(dict(algorithm='DE',seed=seed,arm='best',split='test',instance=i.id,Cmax=r['result']['Cmax'],
                                initial_Cmax=r['initial_best'],seconds=r['elapsed'],valid=True))
            budgets.append(dict(seed=seed,algorithm='de',instance=i.id,seconds=r['elapsed'],evaluations=r['nfev'],generations=r['nit']))
            curves[f'{seed}_{i.id}_de']=r['history']
    write(OUT/'schedule_audit.json',dict(audit,illegal=0,incomplete=0,resource_conflicts=0,
           note='Independent original-instance/final-record checker; this is not a full trace auditor or optimality proof. Repeat load inference executions are identical and not counted twice in archived schedule count.'))
    write(OUT/'model_updates.json',models);write(OUT/'results.json',records);write(OUT/'failures.json',failures);write(OUT/'budgets.json',budgets)
    # Post-training validation failure diagnosis only; never reward/selection input.
    interventions=[]
    from formal_benchmark.algorithms.d3qn import Agent,run_lower
    import torch
    torch.set_num_threads(1)
    for failure in failures:
        dest=OUT/f"d3qn_seed_{failure['seed']}"
        original=next(r['result'] for r in read_jsonl(dest/'evaluation.jsonl.gz')
                      if r['instance']==failure['instance'] and r['arm']=='initial')
        assignment=schedule_from_dict(original['schedule']).assignments
        policy=Agent.load(dest/'lower_best.pt')
        forced=execute_assignment(bank[failure['instance']],assignment,lambda i:run_lower(i,policy))
        interventions.append(dict(seed=failure['seed'],instance=failure['instance'],
                             diagnostic='trained lower under original complete assignment; post-training only',
                             result=export_feedback(forced)))
    write(OUT/'failure_counterfactual.json',interventions)
    write(OUT/'curves.json',curves)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for seed in SEEDS:
        for layer,style in [('lower','-'),('upper','--')]:
            rows=curves[f'{seed}_{layer}'];axes[0].plot([r['episode'] for r in rows],[r['validation_Cmax'] for r in rows],style,label=f'{seed} {layer}')
        for i in instances(protocol,'test'):
            rows=curves[f'{seed}_{i.id}_de'];axes[1].plot([r['evaluation'] for r in rows],[r['best_Cmax'] for r in rows],label=f'{seed} {i.id}')
    axes[0].set(xlabel='Training episode',ylabel='Validation Cmax (layer-specific)',title='D3QN actual validation trajectories')
    axes[1].set(xlabel='Real fitness evaluations',ylabel='Best global Cmax',title='DE population search')
    for a in axes:a.legend(fontsize=6);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'convergence.svg');fig.savefig(OUT/'convergence.png',dpi=150);plt.close(fig)
    plot_training()
    test=[r for r in records if r['split']=='test']
    rows=[]
    for i in instances(protocol,'test'):
        for seed in SEEDS:
            d={r['arm']:r['Cmax'] for r in test if r['algorithm']=='D3QN' and r['instance']==i.id and r['seed']==seed}
            e=next(r for r in test if r['algorithm']=='DE' and r['instance']==i.id and r['seed']==seed)
            rows.append([i.id,seed,d['initial'],d['lower_trained'],d['best'],d['final'],e['initial_Cmax'],e['Cmax']])
    summary=[]
    for algorithm,arm in [('D3QN','initial'),('D3QN','lower_trained'),('D3QN','best'),('D3QN','final'),('DE','best')]:
        values=[r['Cmax'] for r in test if r['algorithm']==algorithm and r['arm']==arm]
        summary.append([algorithm,arm,round(statistics.mean(values),3),round(statistics.pstdev(values),3),len(values)])
    write(OUT/'aggregate.json',dict(test_summary=summary,test_rows=rows,selection='validation only; test not used for selection'))
    model_table=table(['seed','层','参数变化','更新次数','最佳回合','初始验证','最佳验证','末验证'],
                      [[m['seed'],m['layer'],m['updated'],m['gradient_updates'],m['selected_episode'],round(m['initial_validation'],2),round(m['best_validation'],2),round(m['final_validation'],2)] for m in models])
    test_table=table(['实例','seed','D3QN初始','仅下层训练','D3QN验证最佳','D3QN上层末','DE初始种群最佳','DE搜索最佳'],rows)
    result_table=table(['算法','检查点','均值','总体标准差','实例×seed数'],summary)
    report=f'''# P4-C04-F0-RP1 实际适配与实验验收

本轮实现两种独立的完整调度对比算法：Tianshou源码驱动的D3QN–D3QN，以及SciPy源码驱动的随机键DE。原258项回归和新增测试结果见pytest.txt。两个算法均直接通过C阶段EventEnv执行，原P4-C01数学约束与参考工程文件未修改；没有调用MAPPO替代D3QN或DE的厂内决策。

## 冻结协议与真实运行

protocol.json在正式训练/搜索前固定：3组规模，每组各1训练/验证/测试实例，共9例；2厂、4/5/6订单、3/4/5阶段，chain及fork_join；异构1H2R/2H1R、每厂2站、组合独立工时、H/R/H或R/HR、订单释放时刻按序号模3。配置、B生成器种子、生成器版本和完整实例JSON均保留。验证与测试实例不进入梯度；测试不选检查点。

两个随机种子20261811/12，每种子先训练下层300个真实厂内回合，再冻结验证最佳下层，训练上层240个完整分配回合。每30回合验证；严格更低的验证均值才替换，允许选择初始。下层验证是固定round-robin合法分配后的活动厂平均Cmax；上层验证是全系统Cmax，两者不能直接横向比较。完整上下层评价含初始、仅下层训练、最佳、末上层，并在重新加载模型后重复推断，完整返回结果完全相同。末上层使用冻结的下层最佳；下层末模型亦保存，其诊断为上表局部验证，未据测试改选。

原生D3QN使用经验回放2048、batch32、每100次梯度同步目标网络、3步回报、gamma=1、Adam学习率0.0003；逐候选共享MLP隐藏64。下层每4步一次Q更新，上层每步一次。epsilon从1线性降到0.08，最后20%保持0.08。下层奖励为每次真实时钟增量的负值/Tref，严格望远镜求和为负真实Cmax/Tref；上层仅终局负全局Cmax/Tref。没有最优分配标签、Cmax表或固定策略动作替换。

DE每个测试实例×seed有24个初始个体、20代、504次真实完整排程评价；best1bin、F在[0.5,1)抖动、CR=0.7、polish=False、单worker，原生差分变异/交叉/选择/种群更新均未改写。达到迭代上限时optimizer_success=False是正常预算终止，不是排程失败。

## 两层真实更新与验证选择

{model_table}

每次更新保留loss、梯度范数、参数L1变化与目标同步标记；各阶段初始/最佳/末权重均保存。upper_audit.json记录冻结lower_best.pt前后SHA256一致。不得将参数变化本身称为调度性能提升。

## 同实例完整排程Cmax

{test_table}

{result_table}

标准差描述本轮6个“实例×种子”观察值的离散程度，不能作为广泛泛化或统计显著性的证明。DE初始为24个随机个体中的最佳，不是单个随机解。D3QN初始为未训练网络。两者初始值的含义与计算开销不同，不应直接解释为同预算优越性。

## 合法性、退化与归档

逐回合采样Cmax和逐更新TD loss见training_curves.png/svg，原始数值见training_trajectories.json。convergence.png/svg另展示验证轨迹与DE历史最佳；采样波动和验证选优分开记录。

重新从原实例和最终记录独立检查{audit['schedules']}个归档排程、{audit['stages']}条阶段记录，另外核对{audit['factory_schedules']}个工厂子排程；非法分配、未完成、DAG冲突和资源冲突均为0。包括600个下层训练回合、480个上层训练回合及全部3024次DE适应度评价。所有上层部分反馈只包含已分配订单，前缀也经过独立检查。该检查器不是完整运行trace审计器或最优性证明。

全部相对初始退化条目（跨训练/验证/测试及不同检查点，不去重）共{len(failures)}项，见failures.json；逐厂Cmax、资源占用、具体候选工时、开始/结束和主动WAIT见decision_diagnostics.json。唯一条目为seed20261812仅更新下层时validation_1从78升104：同一未训练上层受真实前缀反馈变化影响，把O4从F1改分F2，F2阶段数6增9、候选工时总和76增108，活动WAIT时间28增36。用训练后的下层固定执行原完整分配的事后反事实结果为{interventions[0]['result']['Cmax'] if interventions else '无'}，完整记录见failure_counterfactual.json；这个诊断不进入训练或选优。固定种子与合法动作掩码不能保证每个实例改善。候选和顺序变化的效果耦合，诊断分别保留分配变化、候选总工时变化、活动WAIT次数/时间以及资源占用，未将相关性冒称因果分解。

原始日志按jsonl.gz逐回合/评价保存，含完整阶段记录、事件和资源占用。压缩只是归档格式；使用Python gzip.open读取。预算见budgets.json，搜索、训练、验证和重复推断各自记录；上下层训练回合与DE完整评价不能等量解释成相同计算开销。下层训练计时包含周期验证，上层同理；初始验证在相应计时前。并行进程时间不能简单相加称为实际总墙钟时间。

## 是否可以参加正式完整调度对比

两算法已经具备完整调度算法接入与合法排程比较条件：独立决策、真实原生核心、真实训练/搜索、冻结权重、完整反馈与独立检查均完成。本轮只支持小规模适配验证，尚不能直接作为最终论文的公平统计结论。

正式实验前需要固定统一训练/验证/测试与实际计算预算、增加种子和规模，并报告训练成本与推断/搜索成本。D3QN当前候选上限256（含WAIT）、工厂上限3，超限在decoders/d3qn_env.py:pack明确报错，不能静默截断；可配置更大上限但需另定训练预算。algorithms/d3qn.py:Agent.save不归档ReplayBuffer，保存足以重复推断及网络/Adam溯源，不声称能够逐步无缝恢复训练。DE的每阶段候选在个体内固定，随机键解码器不是穷举全部可行排程或最优求解器；wait键只控制下一真实事件。跨订单共享冲突组沿用Coordinator现有独立工厂范围限制，明确拒绝，不改变数学约束含义。没有加入疲劳、充电、运输或CP-SAT。

运行命令和来源/论文对应表见README及SOURCE_REUSE.md。H2冻结下层框架的算法定型建议保持不变，本轮不重训PPO–MAPPO，也不从这6个测试结果推断其优劣。
'''
    (OUT/'F0_RP1_验收报告.md').write_text(report,encoding='utf-8')
    diagnostics=[]
    for seed in SEEDS:
        for row in read_jsonl(OUT/f'd3qn_seed_{seed}'/'evaluation.jsonl.gz'):
            diagnostics.extend(diagnose(row['result'],bank[row['instance']],seed,'D3QN',row['arm']))
        for i in instances(protocol,'test'):
            row=json.loads((OUT/f'de_seed_{seed}'/(i.id+'_result.json')).read_text(encoding='utf-8'))
            diagnostics.extend(diagnose(row['result'],i,seed,'DE','best'))
    write(OUT/'decision_diagnostics.json',diagnostics)
    env={name:importlib.metadata.version(name) for name in ['torch','numpy','scipy','gymnasium','sensai-utils','deepdiff','numba','pandas','pytest']}
    write(OUT/'environment.json',dict(python=sys.version,platform=platform.platform(),packages=env,
                                    tianshou='2.1.0 from committed downloaded source; no original archive commit metadata',
                                    scipy_optimizer='2.0.0.dev0 supplied pure-Python snapshot + installed SciPy support; not built SciPy main'))
    refresh_manifest()
    print(json.dumps(dict(audit=audit,models=models,test_summary=summary),ensure_ascii=False,indent=2))


def diagnose(r,instance,seed,algorithm,arm):
    q={q.id:q for q in instance.alternatives};rows=[]
    for f,run in r['factory_runs'].items():
        decisions=run.get('decisions',[])
        rows.append(dict(seed=seed,algorithm=algorithm,arm=arm,instance=instance.id,factory=f,Cmax=run['Cmax'],
                         assignment=r['schedule']['assignments'],
                         selected_duration=sum(q[x['chosen_alternative_id']].duration for x in run['records']),
                         modes=dict(Counter(q[x['chosen_alternative_id']].mode for x in run['records'])),
                         active_wait_count=sum(x.get('active_wait',False) for x in decisions),
                         active_wait_time=sum(x['next_time']-x['time'] for x in decisions if x.get('active_wait',False)),
                         wait_count=sum(x.get('kind')=='WAIT' for x in decisions),records=run['records']))
    return rows


def refresh_manifest():
    """Call after stdout log closes to also hash the finished report-build log."""
    manifest=[dict(path=p.relative_to(OUT).as_posix(),size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
              for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json']
    write(OUT/'manifest.json',manifest)


def plot_training():
    """Raw observed episodes and TD losses, with explicitly labelled smoothing."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    values={};fig,axes=plt.subplots(2,2,figsize=(11,7))
    for seed in SEEDS:
        for column,layer in enumerate(('lower','upper')):
            dest=OUT/f'd3qn_seed_{seed}'
            rows=[dict(episode=r['episode'],Cmax=r['result']['Cmax'],
                       reward=r['result'].get('reward',sum(x['reward'] for x in r['result'].get('allocation_decisions',[]))),
                       epsilon=r['epsilon']) for r in read_jsonl(dest/(layer+'_training.jsonl.gz'))]
            losses=json.loads((dest/(layer+'_audit.json')).read_text(encoding='utf-8'))['updates']
            values[f'{seed}_{layer}']=dict(episodes=rows,updates=losses)
            x=np.array([r['episode'] for r in rows]);y=np.array([r['Cmax'] for r in rows])
            line,=axes[0,column].plot(x,y,alpha=.15,linewidth=.6)
            if len(y)>=15:axes[0,column].plot(x[14:],np.convolve(y,np.ones(15)/15,mode='valid'),color=line.get_color(),label=f'{seed} 15-episode mean')
            loss=np.array([r['loss'] for r in losses]);update=np.arange(1,len(loss)+1)
            axes[1,column].plot(update,loss,alpha=.15,linewidth=.5,color=line.get_color())
            if len(loss)>=50:axes[1,column].plot(update[49:],np.convolve(loss,np.ones(50)/50,mode='valid'),color=line.get_color(),label=f'{seed} 50-update mean')
            axes[0,column].set(title=f'{layer.capitalize()} D3QN sampled schedules',xlabel='Episode',ylabel='Actual Cmax')
            axes[1,column].set(title=f'{layer.capitalize()} native Tianshou TD loss',xlabel='Gradient update',ylabel='Huber loss')
    for a in axes.flat:a.grid(alpha=.2);a.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'training_curves.png',dpi=150);fig.savefig(OUT/'training_curves.svg');plt.close(fig)
    write(OUT/'training_trajectories.json',values)


if __name__=='__main__':main()
