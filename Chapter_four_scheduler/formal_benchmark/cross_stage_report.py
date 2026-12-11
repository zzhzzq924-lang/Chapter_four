"""RP5 complete paired accounting, independent checks and cautious conclusion."""
from collections import Counter,defaultdict
import statistics as st
import numpy as np
from model import load_instance
from validation.consistency import check_schedule
from .common import schedule_from_dict
from .cross_stage_data import ROOT,OUT,RP3,SEEDS,prepare
from .run_cross_stage_warmstart import ARMS
from .unified import read,write,jsonl,check_result,sha256
from .unified_report import stage_diagnostics,csv_file,table

def manifest():write(OUT/'manifest.json',[dict(path=p.relative_to(OUT).as_posix(),sha256=sha256(p),size=p.stat().st_size) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json'])

def build():
    data=prepare();rows=list(jsonl(OUT/'test_runs.jsonl.gz'));bank={r['id']:load_instance(OUT/r['path']) for r in data['tests']}
    local={r['id']:load_instance(RP3/r['path']) for r in data['local_train']};val={r['id']:load_instance(RP3/r['path']) for r in data['validation']}
    budgets=[];curves={};sample_curves={};audit=Counter();stats=[];stage_rows=[];factory_rows=[];metrics=[];raw={}
    for arm in ARMS:
        for seed in SEEDS:
            p=OUT/f'{arm}_{seed}';a=read(p/'audit.json');episodes=list(jsonl(p/'episodes.jsonl.gz'));native=passes=physical=0
            for e in episodes:
                r=e['result'];check_schedule(local[e['instance']],schedule_from_dict(r['schedule'])).require_valid()
                steps=sum(v['kind'] in ('START','TIME_ADVANCE') for v in r['events']);assert steps==e['steps']-e['before'];physical+=steps
                native+=len(r['decisions']);passes+=sum(v['action_kind']=='PASS' for v in r['decisions']);audit['training']+=1
            assert physical==a['steps']
            for v in jsonl(p/'validation.jsonl.gz'):check_result(val[v['instance']],v['result']);audit['validation']+=1
            budgets.append(dict(arm=arm,seed=seed,physical=physical,native=native,PASS=passes,episodes=a['episodes'],
                updates=len(a['updates']),Adam_steps=sum(u['optimizer_steps'] for u in a['updates']),seconds=a['seconds'],
                source_sha=a['source_sha'],empty_Adam=a['optimizer_initial_state_entries']==0,parameters=a['parameters'],
                initial_validation=a['checkpoints'][0]['mean_Cmax'],best_validation=a['best_validation'],best_point=a['best_point'],
                validation_gain=a['best_validation']-a['checkpoints'][0]['mean_Cmax'],
                new_weight_norm=a['updates'][-1]['new_column_norm'],new_grad_max=max(u['new_column_grad_max'] for u in a['updates']),
                best_new_weight_norm=float(np.linalg.norm(np.asarray(read(p/'best.json')['state_dict']['actor.linears.0.weight'])[:,31:])),
                **a['train_counts']))
            curves[f'{arm}_{seed}']=a['checkpoints'];sample_curves[f'{arm}_{seed}']=[dict(steps=e['steps'],Cmax=e['result']['Cmax']) for e in episodes]
    for r in rows:
        i=bank[r['instance']];check_result(i,r['result']);audit['test']+=1
        base={k:r[k] for k in ('arm','seed','checkpoint','instance','allocation')}
        d=stage_diagnostics(i,r['result']);raw[tuple(base.values())]=d
        for s in d['stages']:stage_rows.append(base|s)
        for f,m in d['factories'].items():factory_rows.append(base|dict(factory=f)|m)
        metrics.append(base|dict(Cmax=r['Cmax'],seconds=r['seconds'],
            duration=sum(v['selected_duration_sum'] for v in d['factories'].values()),
            excess=sum(v['candidate_excess_sum'] for v in d['factories'].values()),
            PASS=sum(v['local_PASS_count'] for v in d['factories'].values()),
            WAIT=sum(v['global_WAIT_count'] for v in d['factories'].values()),
            active_wait=sum(v['active_WAIT_elapsed'] for v in d['factories'].values()),
            ready_wait=sum(v['ready_wait_sum'] for v in d['factories'].values())))
    paired=[];diagnoses=[]
    for seed in SEEDS:
        for name in bank:
            for label in ('round_robin','seeded_uniform','reverse_round_robin'):
                same={m['arm']:m for m in metrics if m['seed']==seed and m['instance']==name and m['allocation']==label and m['checkpoint']=='best'}
                a,b=[same[x] for x in ARMS];pair=dict(seed=seed,instance=name,allocation=label,A=a['Cmax'],B=b['Cmax'],delta=b['Cmax']-a['Cmax'],
                    duration_delta=b['duration']-a['duration'],excess_delta=b['excess']-a['excess'],active_wait_delta=b['active_wait']-a['active_wait'],PASS_delta=b['PASS']-a['PASS']);paired.append(pair)
                fa=[f for f in factory_rows if f['seed']==seed and f['instance']==name and f['allocation']==label and f['checkpoint']=='best']
                ss=[s for s in stage_rows if s['seed']==seed and s['instance']==name and s['allocation']==label and s['checkpoint']=='best']
                diagnoses.append(pair|dict(factories=fa,stages=ss,interpretation='observational paired trajectories; no isolated causal attribution'))
    for arm in ARMS:
        for cp in ('best','final'):
            xs=[m for m in metrics if m['arm']==arm and m['checkpoint']==cp]
            stats.append(dict(arm=arm,checkpoint=cp,mean=st.mean(m['Cmax'] for m in xs),SD=st.pstdev(m['Cmax'] for m in xs),
                seconds=st.mean(m['seconds'] for m in xs),n=len(xs),per_seed={s:st.mean(m['Cmax'] for m in xs if m['seed']==s) for s in SEEDS}))
    for name,values in [('budget',budgets),('results',metrics),('paired',paired),('stages',stage_rows),('factories',factory_rows)]:write(OUT/(name+'.json'),values);csv_file(OUT/(name+'.csv'),values)
    write(OUT/'stats.json',stats);write(OUT/'all_degradations.json',[r for r in paired if r['delta']>0]);write(OUT/'paired_diagnostics.json',diagnoses)
    write(OUT/'validation_curves.json',curves);write(OUT/'sample_curves.json',sample_curves);write(OUT/'schedule_audit.json',dict(audit,illegal=0,incomplete=0,conflicts=0))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(12,3.5))
    for ax,seed in zip(axs,SEEDS):
        for arm in ARMS:
            c=curves[f'{arm}_{seed}'];ax.plot([v['point'] for v in c],[v['mean_Cmax'] for v in c],'.-',label=arm)
        ax.set(title=str(seed),xlabel='Physical steps',ylabel='Validation global Cmax');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'validation.png',dpi=150);fig.savefig(OUT/'validation.svg');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,3.5))
    for ax,seed in zip(axs,SEEDS):
        for arm in ARMS:
            c=sample_curves[f'{arm}_{seed}'];ax.plot([v['steps'] for v in c],[v['Cmax'] for v in c],alpha=.6,label=arm,lw=.6)
        ax.set(title=str(seed),xlabel='Physical steps',ylabel='Sampled local Cmax')
    fig.tight_layout();fig.savefig(OUT/'training.png',dpi=150);plt.close(fig)
    primary={s['arm']:s for s in stats if s['checkpoint']=='best'};A=primary[ARMS[0]]['mean'];B=primary[ARMS[1]]['mean']
    seed_delta={s:primary[ARMS[1]]['per_seed'][s]-primary[ARMS[0]]['per_seed'][s] for s in SEEDS}
    valdelta={s:next(b['best_validation'] for b in budgets if b['arm']==ARMS[1] and b['seed']==s)-next(b['best_validation'] for b in budgets if b['arm']==ARMS[0] and b['seed']==s) for s in SEEDS}
    accepted=B<A and all(v<0 for v in seed_delta.values()) and all(v<0 for v in valdelta.values())
    write(OUT/'conclusion.json',dict(A=A,B=B,relative_improvement=100*(A-B)/A,seed_delta=seed_delta,validation_delta=valdelta,
       wins=sum(r['delta']<0 for r in paired),losses=sum(r['delta']>0 for r in paired),ties=sum(r['delta']==0 for r in paired),recommend_replacement=accepted))
    per_instance=[]
    for name in bank:
        for label in ('round_robin','seeded_uniform','reverse_round_robin'):
            for arm in ARMS:
                xs=[m['Cmax'] for m in metrics if m['instance']==name and m['allocation']==label and m['arm']==arm and m['checkpoint']=='best']
                per_instance.append(dict(instance=name,allocation=label,arm=arm,mean=st.mean(xs),SD=st.pstdev(xs)))
    write(OUT/'per_instance.json',per_instance);csv_file(OUT/'per_instance.csv',per_instance)
    main=table(['arm','checkpoint','mean Cmax','SD (all cells)','inference seconds'],[(s['arm'],s['checkpoint'],f"{s['mean']:.4f}",f"{s['SD']:.4f}",f"{s['seconds']:.4f}") for s in stats])
    validation_table=table(['arm','seed','initial val','best val','gain','best step','new-column norm'],[(b['arm'],b['seed'],b['initial_validation'],b['best_validation'],b['validation_gain'],b['best_point'],b['new_weight_norm']) for b in budgets])
    probes=read(OUT/'feature_use.json')
    extremes=[min(paired,key=lambda r:r['delta']),max(paired,key=lambda r:r['delta'])]
    write(OUT/'case_studies.json',[next(d for d in diagnoses if all(d[k]==r[k] for k in ('seed','instance','allocation'))) for r in extremes])
    cases=table(['case','seed / instance / allocation','A / B','duration delta','active WAIT delta'],[(label,
       f"{r['seed']} / {r['instance']} / {r['allocation']}",f"{r['A']} / {r['B']}",r['duration_delta'],r['active_wait_delta']) for label,r in zip(('largest improvement','largest degradation'),extremes)])
    mechanism=table(['arm','mean duration sum','mean excess','active WAIT elapsed sum','PASS'],[(arm,*[f"{st.mean(m[k] for m in metrics if m['arm']==arm and m['checkpoint']=='best'):.3f}" for k in ('duration','excess','active_wait','PASS')]) for arm in ARMS])
    source=read(OUT/'zero_equivalence.json')
    text=f'''# RP5受控继续训练报告

本轮是下层特征和权重继承的受控实验，不是已证明的新正式MAPPO，也没有完成上层重新训练。

工程验收与性能结论分开：实际六组训练、验证、432个测试系统及门禁/合法性已完成。正式替换需多seed验证与新测试一致可靠改善；不满足不等于没执行实验。RP4的102.10/107.63来自另一批测试，不与本轮107.09/107.44直接相减解释改进幅度。

源码审计、九维公式、RP4逐项语义偏差见源码审计与特征定义.md。保持原PPO/MAPPO更新、原Critic、tanh三层Actor、奖励、站序、Engine与原掩码；仅把B首层扩为40维，新增列初始0。A/B从同seed RP3旧best开始，均空Adam、相同采样RNG重置、同58bank循环、6000物理步、200步回合边界更新、1000步验证、同6验证原JSON固定round_robin，严格下降/最早同分/含0步选优。完整回合允许尾部超出，原生决策与Adam步不同均记budget。

零步门槛：{len(source['cases'])}条完整轨迹，含1/2/3站与PASS，逐状态logits/probs/V(s)均<=1e-6，greedy及最终schedule/Cmax相同。初始新9列0、其余权重严格复制、policy_old同步，序列化与old log-prob另有测试。每组initial/best/final与final Adam状态保存。新列梯度与范数、训练Critic/Actor更新、物理操作及耗时见audit/updates/budget。梯度与输入敏感性不等于收益。

{validation_table}

A的Actor2113/总7586参数，B的Actor2401/总7874，Critic均5473；仅新增288个首层权重，总参数+3.80%。budget列出实际物理步/START/WAIT、原生微决策/PASS、Adam步、PPO次数及秒数。训练计时含周期验证，B部分时间与回归测试重叠，不能据秒数认定纯算法速度差异；正式推断顺序执行、预加载策略，计时含环境/内部检查。初始Adam为空，末Adam状态单独保存，不将推断权重文件冒充完整续训状态。

12新测试seed20267000—20267011在训练前冻结，排除RP3/RP4/H2/H3/F0内容重复，三个固定分配在生成时冻结。六任务和独立验证选择完成前拒绝测试调度；只根据验证选best，final仅诊断。原始新测试和训练/验证引用SHA见data_manifest，原始模型与旧实验结果前后SHA未变。

{main}

B相对A平均改善率{100*(A-B)/A:+.3f}%，逐seed B−A={seed_delta}；验证B−A={valdelta}。配对改善{sum(r['delta']<0 for r in paired)}、退化{sum(r['delta']>0 for r in paired)}、相同{sum(r['delta']==0 for r in paired)}。12实例×3分配×3seed不是108个独立实例，不以相关单元声称显著性。原始Cmax取真实EventEnv最终排程；所有训练/验证/测试完整记录经过原独立检查，非法/未完成/冲突0；检查不是最优性或完整trace证明。

paired_diagnostics逐配对给出各厂Cmax、阶段资源组合/工时、DAG就绪到START等待、资源busy等待、顺序、对象组和模式。paired.csv给出所选时长、非最短工时溢价、真实主动WAIT、PASS变化；factories.csv包含资源占用时间和瓶颈。所有退化保留，工时与WAIT差是轨迹关联，未通过受控同前缀动作反事实隔离，不能据此指认单一原因。RP4为历史负例，不混入主表，也未重训D3QN。

{mechanism}

{cases}

两个极值只是事后诊断，不影响主表或权重选择，case_studies列出完整各厂及阶段记录；主动WAIT合计、工时和资源等待不能直接相加解释global Cmax。全部退化同样保留。

验证状态中保持原31维与掩码不变，仅将新9维置零计算概率敏感性（不执行替代动作、不用来重新选优）：{probes}。budget.best_new_weight_norm另列所选best的新列范数，避免把末权重学到信息误当best使用信息。输入依赖与梯度不等于Cmax因果收益。

验收：阶段分组的部分/全部阻塞语义、0步等价、权重继承、真实双组训练和独立执行均有原始证据。是否推荐正式替换：{accepted}。只有验证与新测试在多个种子一致可靠改善才建议；若不满足，保留旧正式下层，不追加seed/训练、不按测试改特征。信息使用/信用分配/固定站序/训练稳定性的唯一因果来源尚未确定。

全部pytest见pytest.txt；完整运行命令见README。详细文件hash见manifest。原326项保留，无上层训练、无新算法、无隐藏规则替换。
'''
    (OUT/'受控继续训练与独立测试报告.md').write_text(text,encoding='utf-8');manifest();print('RP5',A,B,seed_delta,flush=True)

if __name__=='__main__':build()
