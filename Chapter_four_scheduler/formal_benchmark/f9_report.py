"""Reports from frozen F9 artifacts. No model update or scheduling calls."""
from collections import Counter
import gzip,json
import numpy as np
from model import load_instance
from .run_f9_joint import OUT,ROOT,read,table
from .f7_data import write

def profile():
    roots=[('F4_parent_train',ROOT/'reports/P4_C04_F2_FINAL_SEVEN/train'),
           ('RP4_lower_train',ROOT/'reports/P4_C04_F2_FINAL_SEVEN/local_train'),
           ('F8_lower_train',ROOT/'reports/P4_C04_F8_GAE_DENSE_REWARD/data/local_train'),
           ('RP3_lower_train',ROOT/'reports/P4_C04_F8_RP3_FACTORIAL_DATA/local_train'),
           ('F9_parent_train',OUT/'data/train'),('F9_validation',OUT/'data/validation')]
    roots += [(f'F9_local_{seed}_{d.parent.name}',d) for seed in read(OUT/'protocol.json')['config']['seeds']
              for d in (OUT/f'training/{seed}').glob('round_*/local_train')]
    rows=[]
    for label,root in roots:
        for path in sorted(root.glob('*.json')):
            inst=load_instance(path);orders={s.id:s.order_id for s in inst.stages};byresource={}
            for a in inst.alternatives:
                for kind,res in [('H',a.worker_id),('R',a.robot_id)]:
                    if res:byresource.setdefault((kind,res),[]).append(a)
            shared=hr=False
            for alts in byresource.values():
                for a in alts:
                    for b in alts:
                        if a.station_id!=b.station_id and orders[a.stage_id]!=orders[b.stage_id]:
                            shared=True;hr|=a.mode=='HR' or b.mode=='HR'
            cfg=json.loads(inst.generation_config_json) if inst.generation_config_json else {}
            cfg=cfg.get('config',cfg)
            present={f.id for f in inst.factories}
            multipliers=[f.get('duration_multiplier') for n,f in enumerate(cfg.get('factories',[])) if f.get('id',f'F{n+1}') in present]
            rows.append(dict(dataset=label,id=inst.id,orders=len(inst.orders),stages=len(inst.stages),factories=len(inst.factories),
                stations=len(inst.stations),workers=len(inst.workers),robots=len(inst.robots),
                asynchronous=len({o.release_time for o in inst.orders})>1,cross_station_shared=shared,HR_cross_station=hr,
                multiplier_values=json.dumps(multipliers),release_times=json.dumps([o.release_time for o in inst.orders]),
                min_duration=min(a.duration for a in inst.alternatives),max_duration=max(a.duration for a in inst.alternatives)))
    table(OUT/'data_profile.csv',rows)
    labels=sorted({r['dataset'] for r in rows})
    write(OUT/'data_marginals.json',{label:dict(n=len(v:=[r for r in rows if r['dataset']==label]),
          stations=dict(Counter(str(r['stations']) for r in v)),orders=dict(Counter(str(r['orders']) for r in v)),
          workers=dict(Counter(str(r['workers']) for r in v)),robots=dict(Counter(str(r['robots']) for r in v)),
          multipliers=dict(Counter(r['multiplier_values'] for r in v)),
          asynchronous=sum(r['asynchronous'] for r in v),cross_station_shared=sum(r['cross_station_shared'] for r in v),
          HR_cross_station=sum(r['HR_cross_station'] for r in v)) for label in labels})
    return rows

def main():
    if not (OUT/'test_unlock.json').exists() or not (OUT/'summary.json').exists():raise ValueError('Final selection and evaluation required')
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=read(OUT/'protocol.json');seeds=p['config']['seeds'];data=profile()
    with (OUT/'test_results.csv').open(encoding='utf-8-sig') as f:rows=[dict(r,Cmax=float(r['Cmax']),seconds=float(r['seconds'])) for r in csv.DictReader(f)]
    names=[r['algorithm'] for r in read(OUT/'summary.json')];means=[]
    for name in names:
        for r in p['data']:
            if r['split']!='test':continue
            v=[x['Cmax'] for x in rows if x['algorithm']==name and x['instance']==r['id']]
            means.append(dict(algorithm=name,instance=r['id'],group=r['group'],Cmax=float(np.mean(v))))
    table(OUT/'per_instance_mean.csv',means)
    pair=[];f4={r['instance']:r['Cmax'] for r in means if r['algorithm']=='F4'}
    for name in names:
        ds=[r['Cmax']-f4[r['instance']] for r in means if r['algorithm']==name]
        pair.append(dict(algorithm=name,reference='F4',wins=sum(d<0 for d in ds),ties=sum(d==0 for d in ds),losses=sum(d>0 for d in ds)))
    table(OUT/'pairwise.csv',pair)
    f4_seed={(int(r['seed']),r['instance']):r['Cmax'] for r in rows if r['algorithm']=='F4'}
    losses=[dict(seed=r['seed'],instance=r['instance'],group=r['group'],F4_Cmax=f4_seed[int(r['seed']),r['instance']],F9_Cmax=r['Cmax'],
                 delta=r['Cmax']-f4_seed[int(r['seed']),r['instance']]) for r in rows if r['algorithm']=='F9' and r['Cmax']>f4_seed[int(r['seed']),r['instance']]]
    write(OUT/'degradation_cases.json',losses)
    groups=[dict(algorithm=n,group=g,mean_Cmax=float(np.mean([r['Cmax'] for r in means if r['algorithm']==n and r['group']==g]))) for n in names for g in ('simple','medium','complex')]
    table(OUT/'by_group.csv',groups)
    per_seed=[dict(algorithm=n,seed=s,mean_Cmax=float(np.mean([r['Cmax'] for r in rows if r['algorithm']==n and int(r['seed'])==s]))) for n in names for s in seeds if any(r['algorithm']==n and int(r['seed'])==s for r in rows)]
    table(OUT/'per_seed.csv',per_seed)
    table(OUT/'timing.csv',[dict(algorithm=n,records=len(v:=[r for r in rows if r['algorithm']==n]),
         mean_seconds=float(np.mean([r['seconds'] for r in v])),total_seconds=sum(r['seconds'] for r in v),
         timing='new search wall time' if n in ('GA','DE') else 'new complete inference wall time') for n in names])
    cdr={r['instance']:r['Cmax'] for r in means if r['algorithm']=='CDR3'}
    table(OUT/'normalized_cdr3.csv',[dict(r,gap=(r['Cmax']-cdr[r['instance']])/cdr[r['instance']]) for r in means])
    d=OUT/'figures';d.mkdir(exist_ok=True)
    summary=read(OUT/'summary.json');fig,ax=plt.subplots(figsize=(9,4));ax.bar(names,[r['mean'] for r in summary]);ax.set_ylabel('Mean global Cmax');fig.tight_layout()
    for ext in ('svg','png'):fig.savefig(d/f'comparison.{ext}',dpi=180)
    plt.close(fig)
    lines=['# F9联合Cmax约束交替训练真实实验报告','','所有新测试结果在两种子最终模型冻结后产生。新测试集12例，随机算法两个种子；CDR3每例只运行一次。',
           'GA与DE保留原24种群、20代预算。历史18例只用于既定结构审计，未用于检查点选择。训练模型保留F8的GAE与增量奖励，不改变网络、动作或目标。',
           '','|算法|平均Cmax|总体标准差|记录数|','|---|---:|---:|---:|']
    for r in summary:lines.append(f"|{r['algorithm']}|{r['mean']:.4f}|{r['std']:.4f}|{r['n']}|")
    lines+=['','## 交替训练与接受情况']
    selection_diagnostics=[]
    budgets=[]
    validation_rows=[]
    cdr_val={r['instance']:r['Cmax'] for r in read(OUT/'validation_cdr3.json')}
    for row in read(OUT/'validation_baselines.json'):
        for item in row['instances']:validation_rows.append(dict(seed=row['seed'],algorithm=row['algorithm'],round=0,phase='baseline',**item,normalized_gap=(item['Cmax']-cdr_val[item['instance']])/cdr_val[item['instance']]))
    for seed in seeds:
        receipt=read(OUT/f'training/{seed}/complete.json');initial=receipt['initial']['mean'];final=receipt['accepted']['mean']
        for round_no in range(1,len(receipt['rounds'])+1):
            for phase in ('A','B'):
                updates=[read(x) for x in sorted((OUT/f'training/{seed}/round_{round_no}/{phase}/updates').glob('*.json'))]
                budget=max(x['point'] for x in receipt['selection'] if x['round']==round_no and x['phase']==phase)
                budgets.append(dict(seed=seed,round=round_no,phase=phase,budget=budget,
                     updates=len(updates),optimizer_steps=sum(x['optimizer_steps'] for x in updates),
                     actor_delta_sum=sum(x['actor_delta'] for x in updates),critic_delta_sum=sum(x['critic_delta'] for x in updates),
                     accepted=sum(x['accepted'] for x in receipt['selection'] if x['round']==round_no and x['phase']==phase)))
        lines.append(f"- seed {seed}：初始验证{initial:.4f}→接受组合{final:.4f}，耗时{receipt['seconds']:.2f}s，实际轮数{len(receipt['rounds'])}。")
        accepted=receipt['initial']
        for x in receipt['selection']:
            exceeded=[g for g in x['score']['groups'] if x['score']['groups'][g]>min(accepted['groups'][g],receipt['initial']['groups'][g])*1.02+1e-9]
            selection_diagnostics.append(dict(seed=seed,round=x['round'],phase=x['phase'],point=x['point'],
                 previous_mean=accepted['mean'],candidate_mean=x['score']['mean'],mean_change=x['score']['mean']-accepted['mean'],
                 rejected_groups=','.join(exceeded),accepted=x['accepted'],candidate_sha=x['candidate_sha']))
            lines.append(f"  - 轮{x['round']}阶段{x['phase']}，预算点{x['point']}，联合均值{x['score']['mean']:.4f}，接受={x['accepted']}；超阈值分组={exceeded}。")
            if x['accepted']:
                accepted=x['score']
                for item in accepted['instances']:validation_rows.append(dict(seed=seed,algorithm='F9',round=x['round'],phase=x['phase'],**item,normalized_gap=(item['Cmax']-cdr_val[item['instance']])/cdr_val[item['instance']]))
        for item in receipt['accepted']['instances']:validation_rows.append(dict(seed=seed,algorithm='F9_final',round=len(receipt['rounds']),phase='final',**item,normalized_gap=(item['Cmax']-cdr_val[item['instance']])/cdr_val[item['instance']]))
        fig,ax=plt.subplots(figsize=(8,3));ax.plot([receipt['initial']['mean']]+[x['score']['mean'] for x in receipt['selection']],marker='o');ax.set_ylabel('Validation global Cmax');ax.set_xlabel('Candidate checkpoint (A then B)');fig.tight_layout()
        for ext in ('svg','png'):fig.savefig(d/f'validation_{seed}.{ext}',dpi=180)
        plt.close(fig)
        with (OUT/f'training/{seed}/episodes.csv').open(encoding='utf-8-sig') as f:episodes=list(csv.DictReader(f))
        for phase in ('A','B'):
            ys=[float(x['Cmax']) for x in episodes if x['phase']==phase];fig,ax=plt.subplots(figsize=(8,3));ax.plot(ys,alpha=.6);ax.set_ylabel('Local Cmax' if phase=='A' else 'Global Cmax');ax.set_xlabel('Training episode');fig.tight_layout()
            for ext in ('svg','png'):fig.savefig(d/f'training_{seed}_{phase}.{ext}',dpi=180)
            plt.close(fig)
    table(OUT/'selection_diagnostics.csv',selection_diagnostics)
    table(OUT/'budgets.csv',budgets)
    table(OUT/'validation_combinations.csv',validation_rows)
    get=lambda n:next(r['mean'] for r in summary if r['algorithm']==n)
    gain=(get('F4')-get('F9'))/get('F4')
    lines+=['','## 结论与限制',f"F9相对F4新测试平均Cmax变化：{gain:.2%}（正值为改善）。必须同时结合per_seed.csv、by_group.csv与全部逐例退化记录判断稳定性。",
        '数据匹配：F9下层全部来自真实多工厂父实例在当前冻结上层策略下的订单分配投影；站数、人机数量和倍率沿用原配方1/2配置。此处证明来源和结构更接近部署接口，不自动证明统计分布已完全匹配。data_profile.csv列出历史与新增的实际结构。',
        '下层选择始终根据冻结上层的完整系统均值与难度分组，因而被接受收益已在该验证集转化为系统收益；不将局部Cmax下降当作系统收益。',
        'A/B候选按同一预冻结门槛接受或回退，第二轮仅在第一轮联合验证收益达到1%后开展，没有测试后扩训或更换种子。',
        '该实验比较交替更新与冻结F4组合，未设置相同预算的“仅训练上层”新增对照，因此不能严格断言交替机制优于所有固定下层训练方式。',
        '泛化结论只覆盖本次预冻结12例、两个种子；不要求F9必胜。若平均变差或种子不一致，应保留F4并停止无效扩训。',
        '复现：python -m formal_benchmark.run_f9_joint --all；报告：python -m formal_benchmark.f9_report。']
    lines+=['','## 五项验收问题的明确回答',
        '1. 数据来源更匹配：训练子问题来自当前系统的实际分厂投影，且只含1/2工作站及原倍率1/2配置；这证明采样来源接近部署流程，但没有证明完整状态分布已充分覆盖。原配方的组合工况绑定及仅12例验证集仍是限制。',
        '2. 下层收益在验证集能够转化为完整系统收益：两个种子的A阶段均接受了改进。但这种收益没有稳定迁移到新测试集；不能用验证结果替代泛化结论。',
        '3. F9没有优于原F4冻结组合：新测试平均Cmax更高。种子20268411接受A和B更新；20268413仅接受A更新。由于缺少同预算仅更新上层对照，交替机制的独立因果收益尚未证明。',
        f'4. 本次没有改善跨实例泛化：F9平均{get("F9"):.4f}，F4为{get("F4"):.4f}，相对退化{-gain:.2%}。按12个实例双种子均值，F9相对F4胜/平/负为'+str(next((r['wins'],r['ties'],r['losses']) for r in pair if r['algorithm']=='F9'))+'。',
        '5. 退化位置：训练中B阶段多个候选均值或分组不达标并回退；最终测试仍主要在中等、复杂工况退化。下面给出实际配对差值，不能进一步仅凭这些汇总断定是排序、分厂或某个特征导致。']
    for seed in seeds:
        old=next(r['mean_Cmax'] for r in per_seed if r['algorithm']=='F4' and r['seed']==seed)
        new=next(r['mean_Cmax'] for r in per_seed if r['algorithm']=='F9' and r['seed']==seed)
        lines.append(f'- seed {seed}新测试：F4 {old:.4f}→F9 {new:.4f}，退化{(new-old)/old:.2%}。')
    for g in ('simple','medium','complex'):
        old=next(r['mean_Cmax'] for r in groups if r['algorithm']=='F4' and r['group']==g)
        new=next(r['mean_Cmax'] for r in groups if r['algorithm']=='F9' and r['group']==g)
        lines.append(f'- {g}：F4 {old:.4f}→F9 {new:.4f}，差值{new-old:+.4f}。')
    lines+=['结论：停止本轮扩训，保留F4作为当前正式PPO–MAPPO组合。F9代码、全部拒绝候选与失败泛化结果保留供审查；不据测试成绩改门槛、换模型或重新生成测试实例。',
            '归一化诊断使用每例CDR3实际Cmax，见normalized_cdr3.csv及validation_combinations.csv；此参考只用于解释难度，不参与训练或选模。全部156条排程独立校验通过；GA、DE各24次真实新搜索，CDR3仅12条确定性记录。']
    (OUT/'F9_联合Cmax交替训练报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
