"""Six-method evaluation; historical outcomes cannot select RP3 checkpoints."""
import json,time
from pathlib import Path
import numpy as np
from .f8_rp3_pipeline import OUT, OLD, ROOT, read, freeze_protocol, adapter, historical_receipt
from .f8_config import SEEDS
from .f8_evaluate import case_path,csvwrite,_historical_hashes
from .f7_report import f6
from .f7_data import write
from .unified import sha256,check_result
from .f7_runtime import tensor_hash,upper_rollout,FactoryCache
from .common import schedule_from_dict
from evaluation.metrics import compute_metrics

METHODS=('GA','DE','CDR3','F4 PPO-MAPPO','F8 PPO-MAPPO','F8-RP3 PPO-MAPPO')


def evaluate():
    protocol=freeze_protocol(OUT);a=adapter()
    systems={s:a.selected_system(OUT,s,protocol) for s in SEEDS}
    original=historical_receipt();history=_historical_hashes()
    # First access to holdout instances occurs only after both selected systems exist.
    bank=f6.f5.test_bank();hashes={};start=time.perf_counter()
    if len(bank)!=18:raise ValueError('Expected 18 frozen holdouts')
    for method in METHODS:
        for seed in ((None,) if method=='CDR3' else SEEDS):
            for key,instance in bank.items():
                p=case_path(OUT,method,seed,key)
                if method!=METHODS[-1]:
                    if method=='F8 PPO-MAPPO':
                        source=case_path(OLD,method,seed,key)
                        if original['case_hashes'].get(source.relative_to(OLD).as_posix())!=sha256(source):raise ValueError('F8 case SHA mismatch')
                        obj=f6.read(source)
                        if (obj['algorithm'],obj['seed'],obj['instance'],obj['protocol_sha'])!=(method,seed,key,original['protocol_sha']):raise ValueError('F8 historical identity mismatch')
                        if [obj['lower_sha'],obj['upper_sha']]!=original['models'][str(seed)]:raise ValueError('F8 model provenance mismatch')
                        seconds=obj['seconds'];timing=obj['timing_source']
                    else:
                        source=f6.dest(method,seed,key)
                        if history.get(source.relative_to(ROOT).as_posix())!=sha256(source):raise ValueError('Historical frozen source mismatch')
                        obj=f6.read(source);f6.validate(obj,instance,method,seed)
                        seconds=obj['solve_seconds'];timing=obj['timing_source']
                    check_result(instance,obj['result'])
                    record=dict(algorithm=method,seed=seed,instance=key,protocol_sha=protocol,result=obj['result'],
                                seconds=seconds,timing_source=timing,source_sha=sha256(source),source_path=source.relative_to(ROOT).as_posix())
                    if p.exists() and f6.read(p)!=record:raise ValueError('Historical reuse record changed')
                    if not p.exists():f6.save(p,record)
                else:
                    lower,upper,lower_sha,upper_sha=systems[seed]
                    if p.exists():
                        record=f6.read(p)
                        if (record['protocol_sha'],record['lower_sha'],record['upper_sha'],record['instance'],record['seed'])!=(protocol,lower_sha,upper_sha,key,seed):raise ValueError('RP3 inference identity mismatch')
                        check_result(instance,record['result'])
                    else:
                        before=tensor_hash(lower.policy);begin=time.perf_counter()
                        result=upper_rollout(upper,lower,instance,lower_sha,cache=FactoryCache(lower,lower_sha))
                        check_result(instance,result)
                        if tensor_hash(lower.policy)!=before:raise ValueError('Frozen lower changed')
                        f6.save(p,dict(algorithm=method,seed=seed,instance=key,protocol_sha=protocol,result=result,
                            seconds=time.perf_counter()-begin,timing_source='RP3 current inference',lower_sha=lower_sha,upper_sha=upper_sha))
                hashes[p.relative_to(OUT).as_posix()]=sha256(p)
    if len(hashes)!=198:raise ValueError('Incomplete six-method evaluation')
    write(OUT/'evaluation_complete.json',dict(protocol_sha=protocol,case_hashes=hashes,legal=198,new=36,historical=162,
        models={str(s):list(systems[s][2:]) for s in SEEDS},seconds=time.perf_counter()-start))


def report():
    protocol=freeze_protocol(OUT);receipt=read(OUT/'evaluation_complete.json');a=adapter()
    systems={s:a.selected_system(OUT,s,protocol) for s in SEEDS}
    if receipt['protocol_sha']!=protocol or receipt['models']!={str(s):list(systems[s][2:]) for s in SEEDS}:raise ValueError('Selection changed')
    bank=f6.f5.test_bank();rows=[]
    for method in METHODS:
        for seed in ((None,) if method=='CDR3' else SEEDS):
            for key,instance in bank.items():
                p=case_path(OUT,method,seed,key)
                if sha256(p)!=receipt['case_hashes'][p.relative_to(OUT).as_posix()]:raise ValueError('Case changed')
                obj=f6.read(p);result=obj['result'];cmax=check_result(instance,result)
                metrics=compute_metrics(instance,schedule_from_dict(result['schedule']))
                rows.append(dict(algorithm=method,seed=seed if seed else 'deterministic',instance=key,Cmax=cmax,
                    HR_wait=metrics.W_HR,worker_utilization=metrics.U_H,robot_utilization=metrics.U_R,
                    seconds=obj['seconds'],timing_source=obj['timing_source'],legal=True))
    csvwrite(OUT/'per_instance_seed_results.csv',rows)
    fields=('Cmax','HR_wait','worker_utilization','robot_utilization','seconds')
    means=[dict(algorithm=m,instance=k,**{f:float(np.mean([r[f] for r in rows if r['algorithm']==m and r['instance']==k])) for f in fields}) for m in METHODS for k in bank]
    csvwrite(OUT/'per_instance_mean.csv',means)
    def summary(m,data):return dict(algorithm=m,mean_Cmax=float(np.mean([r['Cmax'] for r in data])),std_Cmax=float(np.std([r['Cmax'] for r in data])),**{f:float(np.mean([r[f] for r in data])) for f in fields[1:]},legal_rate=1.)
    main=[summary(m,[r for r in means if r['algorithm']==m]) for m in METHODS]
    csvwrite(OUT/'main_six_comparison.csv',main)
    csvwrite(OUT/'per_seed.csv',[dict(seed=s,**summary(m,[r for r in rows if r['algorithm']==m and r['seed']==s])) for m in METHODS if m!='CDR3' for s in SEEDS])
    lookup={(r['algorithm'],r['instance']):r['Cmax'] for r in means};pairs=[]
    for ref in METHODS[:-1]:
        diffs=[lookup[METHODS[-1],k]-lookup[ref,k] for k in bank]
        pairs.append(dict(reference=ref,improvement_pct=100*(1-main[-1]['mean_Cmax']/next(r['mean_Cmax'] for r in main if r['algorithm']==ref)),wins=sum(d<0 for d in diffs),ties=sum(d==0 for d in diffs),losses=sum(d>0 for d in diffs)))
    csvwrite(OUT/'pairwise_comparison.csv',pairs)
    focus=[r for r in means if r['instance'] in ('f2_holdout_03','f2_holdout_11','f2_holdout_12')]
    csvwrite(OUT/'focus_03_11_12.csv',focus)
    write(OUT/'summary.json',dict(main=main,pairwise=pairs,records=198,legal=198,focus=focus))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(dest/(name+'.svg'));fig.savefig(dest/(name+'.png'),dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4));ax.bar(METHODS,[r['mean_Cmax'] for r in main]);ax.tick_params(axis='x',rotation=20);ax.set_ylabel('Mean Cmax');save(fig,'six_cmax')
    fig,ax=plt.subplots(figsize=(12,5))
    for m in METHODS:ax.plot(list(bank),[lookup[m,k] for k in bank],label=m)
    ax.tick_params(axis='x',rotation=70,labelsize=7);ax.legend();save(fig,'per_instance')
    for stage,path,x,y in [('critic','critic/{s}/complete.json','epoch','mse'),('lower','lower/{s}/complete.json','point','mean'),('bc','upper/{s}/bc/pretrain_complete.json','epoch','mean'),('upper','upper/{s}/rl/complete.json','episode','mean')]:
        fig,ax=plt.subplots()
        for s in SEEDS:
            state=read(OUT/path.format(s=s));ax.plot([r[x] for r in state['validation']],[r[y] for r in state['validation']],marker='o',label=str(s))
        ax.legend();ax.set_xlabel(x);ax.set_ylabel(y);save(fig,stage+'_convergence')
    lines=['# F8-RP3六算法实验报告','','|算法|平均Cmax|18实例均值标准差|合法率|','|---|---:|---:|---:|']
    for r in main:lines.append(f"|{r['algorithm']}|{r['mean_Cmax']:.4f}|{r['std_Cmax']:.4f}|100%|")
    for r in pairs:lines.append(f"- 相对{r['reference']}改善{r['improvement_pct']:.3f}%，胜/平/负{r['wins']}/{r['ties']}/{r['losses']}。")
    lines+=['','重点实例见focus_03_11_12.csv，均保留两个种子；模型仅按12个原验证父实例选择。','历史162条仅核验复用，新执行36条；CDR3确定性仅18条。历史计时与当前推断计时分列，不宣称精确速度优势。','本轮使用已查看的F2 Holdout，仅作阶段性比较，不作为全新独立泛化证据。']
    for k in ('f2_holdout_03','f2_holdout_11','f2_holdout_12'):
        oldc=lookup['F8 PPO-MAPPO',k];newc=lookup[METHODS[-1],k];lines.append(f'- {k}: F8={oldc:.3f}, RP3={newc:.3f}, 改善={100*(1-newc/oldc):.3f}%。')
    (OUT/'F8_RP3_六算法完整实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
