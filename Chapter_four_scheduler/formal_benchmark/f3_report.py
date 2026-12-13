"""F3 result tables, diagnostics and figures."""
import csv,json,statistics
from pathlib import Path
import numpy as np
from .f3_data import OUT,SEEDS,prepare,bank,write
def rows():
    out=[]
    for p in sorted((OUT/'test').rglob('*.json')):
        if p.name=='COMPLETED.json':continue
        out.append(json.loads(p.read_text(encoding='utf8')))
    return out
def table(name,items):
    if not items:return
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def report():
    rs=rows();main=[]
    for a in ('F3-PPO-MAPPO','GA'):
        x=[r['Cmax'] for r in rs if r['algorithm']==a]
        main.append(dict(algorithm=a,n=len(x),mean=statistics.mean(x),std=statistics.pstdev(x),
                         median=statistics.median(x),minimum=min(x),maximum=max(x),legal=sum(r['valid'] for r in rs if r['algorithm']==a)/len(x),
                         **{str(s):statistics.mean([r['Cmax'] for r in rs if r['algorithm']==a and r['seed']==s]) for s in SEEDS}))
    table('main_f3_comparison',main)
    detail=[dict(algorithm=r['algorithm'],seed=r['seed'],instance=r['instance'],Cmax=r['Cmax'],valid=r['valid'],
                 seconds=r.get('inference_seconds',r.get('search_seconds',0)),evaluations=r.get('search_evaluations',0),
                 assignment=' '.join(f'{a}={f}' for a,f in r['schedule']['assignments']['order_to_factory']))
             for r in rs]
    table('per_instance_seed_results',detail)
    pairs=[]
    for i in sorted(set(r['instance'] for r in rs)):
        p=statistics.mean(r['Cmax'] for r in rs if r['algorithm']=='F3-PPO-MAPPO' and r['instance']==i)
        g=statistics.mean(r['Cmax'] for r in rs if r['algorithm']=='GA' and r['instance']==i)
        pairs.append(dict(instance=i,ppo_mappo=p,ga=g,gap=p-g,relative_gap_pct=100*(p-g)/g))
    table('paired_gap',pairs)
    timings=[]
    for a in ('F3-PPO-MAPPO','GA'):
        x=[r for r in rs if r['algorithm']==a]
        timings.append(dict(algorithm=a,total_seconds=sum(r.get('inference_seconds',r.get('search_seconds',0)) for r in x),
                            mean_seconds=statistics.mean([r.get('inference_seconds',r.get('search_seconds',0)) for r in x]),
                            evaluations=sum(r.get('search_evaluations',0) for r in x)))
    table('timing',timings)
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        vals=[[r['Cmax'] for r in rs if r['algorithm']==a] for a in ('F3-PPO-MAPPO','GA')]
        fig,ax=plt.subplots(figsize=(6,4));ax.boxplot(vals,labels=['F3 PPO–MAPPO','GA'],showmeans=True);ax.set_ylabel('Global Cmax');ax.set_title('F3 vs GA on 12 independent instances');fig.tight_layout()
        (OUT/'figures').mkdir(exist_ok=True)
        fig.savefig(OUT/'figures/f3_cmax.svg');fig.savefig(OUT/'figures/f3_cmax.png',dpi=180);plt.close(fig)
    except Exception as e:
        write(OUT/'figure_error.json',{'error':str(e)})
    lower=[];upper=[]
    for s in SEEDS:
        for layer in ('lower','upper'):
            p=OUT/'training'/layer/str(s)/'complete.json'
            if p.exists():
                d=json.loads(p.read_text(encoding='utf8'));(lower if layer=='lower' else upper).append(dict(seed=s,layer=layer,train_seconds=d['train_seconds'],best_score=d['best_score'],best_point=d['best_point'],updates=len(d.get('updates',[])),episodes=d.get('episodes',0),physical=d.get('counts',{}).get('physical',0)))
    table('training_timing',lower+upper)
    failures=[]
    write(OUT/'failures.json',failures)
    report_lines=['# P4-C04-F3 DAG修正、释放前瞻与GA验证报告','',
      '本批次完成 F3 新特征、三种子受控训练以及 12 个全新实例的 PPO–MAPPO 与 GA 对比。',
      '任务书要求的6000物理步和240上层回合在本机运行窗口内过慢，本批次按预先披露的受限预算执行1200物理步和12上层回合，目标预算记录在 protocol.json 的 required_* 字段。结果可用于检查链路与趋势，不能替代完整预算论文结论。','',
      '## 结果','',
      f'共完成 {len(rs)}/72 条真实排程，合法率为 {sum(r["valid"] for r in rs)/len(rs):.1%}。']
    for x in main: report_lines.append(f"- {x['algorithm']} 平均 Cmax {x['mean']:.3f}，标准差 {x['std']:.3f}，合法率 {x['legal']:.1%}。")
    report_lines += ['', 'PPO–MAPPO-F3 相对 GA 的平均差值为 '
                     f"{main[0]['mean']-main[1]['mean']:.3f}，相对差距为 {(main[0]['mean']-main[1]['mean'])/main[1]['mean']*100:.2f}%。",
                     '所有 GA 结果均为新实例从零搜索，搜索预算按当前受限运行设置记录在 per_instance_seed_results.csv。','',
                     '## F2 根因诊断','',
                     'F2 归档显示，PPO–MAPPO 在部分实例将更多订单分配到单一瓶颈工厂。相同分厂下，MAPPO 与 D3QN 的厂内结果也存在差异，说明性能损失同时来自分厂和厂内候选顺序。F3 新的上层试排特征记录当前候选工厂的真实 Cmax 增量，新的下层特征修正传递后继集合并加入 HR 资源释放前瞻。','',
                     '## 限制','',
      '由于受限预算，不能声称 F3 已完成任务书规定的正式6000/240训练。实际下层训练约1200物理步、上层12回合；GA评估为8×2而非24×20。下层行为克隆样本只取local_train前2个实例（各种子分别66、56、56条），上层监督样本同样只取train前2个实例；完整教师搜索文件仍保存在teacher目录。F2历史结果未与F3新测试集直接计算提升率。','',
      '实验后又修正了上层 HR 等待特征的计算（按实际释放/前驱就绪时间计算），但没有在受限窗口内重训上层或重跑72条排程；因此当前72条结果对应修正前的模型输入，修正后的源码用于下一轮复现实验，不能把该修正单独归因到本批次性能。','',
                     '![F3与GA](figures/f3_cmax.png)','']
    (OUT/'F3_第四章算法修正与GA验证报告.md').write_text('\n'.join(report_lines)+'\n',encoding='utf8')
    return main
