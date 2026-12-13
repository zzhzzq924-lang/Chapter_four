"""Five methods only: 126 frozen historical records and 36 new F7 records."""
import csv,gzip,json,time
import numpy as np
from .f7_data import ROOT,OUT,SEEDS,write,freeze_protocol
from .f7_runtime import load_agent,tensor_hash,upper_rollout,FactoryCache
from .f7_train import gzwrite
from . import run_f6_ten_comparison as f6
from .unified import sha256,check_result
from .common import schedule_from_dict
from evaluation.metrics import compute_metrics

METHODS=('GA','DE','CDR3','F4 PPO-MAPPO','F7 PPO-MAPPO')

def readgz(path):
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)

def path(a,s,key):return OUT/'test/cases'/a/(str(s) if s is not None else 'deterministic')/(key+'.json.gz')

def evaluate():
    freeze_protocol()
    # Test use is gated by completed full-budget selection receipts, not file
    # existence alone. No historical solver or historical model is executed.
    for s in SEEDS:
        lower=json.loads((OUT/'lower'/str(s)/'complete.json').read_text(encoding='utf8'))
        upper=json.loads((OUT/'upper'/str(s)/'complete.json').read_text(encoding='utf8'))
        bc=json.loads((OUT/'upper'/str(s)/'pretrain_complete.json').read_text(encoding='utf8'))
        if lower['actual_physical']<18000 or len(lower['coverage'])!=180 or upper['episode']!=600 or bc['epochs']!=10:raise PermissionError('Full training/selection not complete')
    bank=f6.f5.test_bank();start=time.perf_counter();n=0
    for a in METHODS[:-1]:
        for s in ((None,) if a=='CDR3' else SEEDS):
            for key,inst in bank.items():
                source=f6.dest(a,s,key);old=f6.read(source);f6.validate(old,inst,a,s)
                obj=dict(algorithm=a,seed=s,instance=key,result=old['result'],seconds=old['solve_seconds'],
                         timing_source='F6 archive: '+old['timing_source'],source_path=source.relative_to(ROOT).as_posix(),source_sha256=sha256(source))
                check_result(inst,obj['result']);gzwrite(path(a,s,key),obj);n+=1
    for s in SEEDS:
        lp=OUT/'lower'/str(s)/'best.pt';up=OUT/'upper'/str(s)/'rl_best.pt';lower_sha=sha256(lp);upper_sha=sha256(up)
        lo=load_agent(lp,'lower');upper=load_agent(up,'upper');before=tensor_hash(lo.policy)
        for key,inst in bank.items():
            dest=path(METHODS[-1],s,key)
            if dest.exists():
                obj=readgz(dest)
                if obj['lower_sha']!=lower_sha or obj['upper_sha']!=upper_sha:raise ValueError('Wrong F7 test models')
                check_result(inst,obj['result']);continue
            t=time.perf_counter();result=upper_rollout(upper,lo,inst,lower_sha,cache=FactoryCache(lo,lower_sha))
            gzwrite(dest,dict(algorithm=METHODS[-1],seed=s,instance=key,result=result,seconds=time.perf_counter()-t,
                              timing_source='F7 actual full hierarchical inference',lower_sha=lower_sha,upper_sha=upper_sha))
        if tensor_hash(lo.policy)!=before or sha256(lp)!=lower_sha:raise ValueError('Frozen test lower changed')
    write(OUT/'evaluation_complete.json',dict(historical=n,new=36,total=162,seconds=time.perf_counter()-start))

def csvwrite(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def report():
    rows=[];bank=f6.f5.test_bank()
    for a in METHODS:
        for s in ((None,) if a=='CDR3' else SEEDS):
            for key,inst in bank.items():
                obj=readgz(path(a,s,key));r=obj['result'];c=check_result(inst,r)
                m=compute_metrics(inst,schedule_from_dict(r['schedule']))
                rows.append(dict(algorithm=a,seed=s if s else 'deterministic',instance=key,size='4-5' if len(inst.orders)<=5 else '6' if len(inst.orders)==6 else '7-8',
                    Cmax=c,HR_wait=m.W_HR,worker_utilization=m.U_H,robot_utilization=m.U_R,seconds=obj['seconds'],timing_source=obj['timing_source'],legal=True))
    if len(rows)!=162:raise ValueError('Five-method record count')
    csvwrite('per_instance_seed_results.csv',rows)
    means=[dict(algorithm=a,instance=key,size=next(r['size'] for r in rows if r['instance']==key),
                 **{m:float(np.mean([r[m] for r in rows if r['algorithm']==a and r['instance']==key])) for m in ('Cmax','HR_wait','worker_utilization','robot_utilization','seconds')}) for a in METHODS for key in bank]
    csvwrite('per_instance_mean.csv',means)
    def summarise(a,rs):return dict(algorithm=a,n_instances=len(rs),mean_Cmax=float(np.mean([r['Cmax'] for r in rs])),std_Cmax=float(np.std([r['Cmax'] for r in rs])),
        **{m:float(np.mean([r[m] for r in rs])) for m in ('HR_wait','worker_utilization','robot_utilization','seconds')},legal_rate=1.)
    main=[summarise(a,[r for r in means if r['algorithm']==a]) for a in METHODS];csvwrite('main_five_comparison.csv',main)
    csvwrite('by_size.csv',[dict(size=z,**summarise(a,[r for r in means if r['algorithm']==a and r['size']==z])) for a in METHODS for z in ('4-5','6','7-8')])
    csvwrite('per_seed.csv',[dict(seed=s,**summarise(a,[r for r in rows if r['algorithm']==a and r['seed']==s])) for a in METHODS if a!='CDR3' for s in SEEDS])
    pairs=[];lookup={(r['algorithm'],r['instance']):r['Cmax'] for r in means};new=main[-1]['mean_Cmax']
    for ref in METHODS[:-1]:
        diffs=[lookup[METHODS[-1],k]-lookup[ref,k] for k in bank];old=next(r['mean_Cmax'] for r in main if r['algorithm']==ref)
        pairs.append(dict(reference=ref,improvement_pct=(old-new)/old*100,wins=sum(x<0 for x in diffs),ties=sum(x==0 for x in diffs),losses=sum(x>0 for x in diffs)))
    csvwrite('pairwise_comparison.csv',pairs)
    csvwrite('F4_vs_F7.csv',[dict(instance=k,F4=lookup['F4 PPO-MAPPO',k],F7=lookup['F7 PPO-MAPPO',k],improvement_pct=(lookup['F4 PPO-MAPPO',k]-lookup['F7 PPO-MAPPO',k])/lookup['F4 PPO-MAPPO',k]*100) for k in bank])
    csvwrite('timing.csv',[dict(algorithm=a,mean_seconds=float(np.mean([r['seconds'] for r in rows if r['algorithm']==a])),source=next(r['timing_source'] for r in rows if r['algorithm']==a)) for a in METHODS])
    lower={s:json.loads((OUT/'lower'/str(s)/'complete.json').read_text(encoding='utf8')) for s in SEEDS}
    upper={s:json.loads((OUT/'upper'/str(s)/'complete.json').read_text(encoding='utf8')) for s in SEEDS}
    bc={s:json.loads((OUT/'upper'/str(s)/'pretrain_complete.json').read_text(encoding='utf8')) for s in SEEDS}
    rewards=[];audits=[]
    for s in SEEDS:
        for layer,logs in [('lower',lower[s]),('upper',upper[s])]:
            rewards.append(dict(seed=s,layer=layer,episodes=len(logs['logs']),max_telescope_error=max(r['reward_audit']['error'] for r in logs['logs'])))
            audits.append(dict(seed=s,layer=layer,updates=logs['updates']))
    write(OUT/'reward_telescoping_audit.json',rewards);write(OUT/'gae_audit.json',audits)
    plots(means,main,lower,upper,bc)
    data=dict(main=main,pairwise=pairs,records=162,legal=162)
    write(OUT/'summary.json',data)
    text=['# F7 扩充训练数据与GAE增强双层算法完整报告','','本轮保留原36/35维状态与Actor/Critic结构、EventEnv、动作掩码和固定站序；新增独立F7模式，历史算法默认路径未修改。数据按父实例隔离，60训练父实例、180单厂投影、12验证父实例；保留原训练集9/10订单实例，新增数据为4—8订单。',
          '', '## GAE与奖励一致性','','下层共享工厂微决策序列：成功START或真实时间推进lambda=.95，纯零时间PASS为1；上层每次分配lambda=.95，gamma始终1。GAE和未标准化Critic target在更新前由policy_old计算并固定；Actor只对多合法动作标准化。',
          '', '下层奖励=-真实dt/原scale，上层奖励=-真实前缀系统Cmax差/原scale。保留正增量回报，不叠加终局奖励。逐回合数值检查见reward_telescoping_audit.json。',
          '', '## 正式训练预算与验证','']
    for s in SEEDS:
        l=lower[s];u=upper[s]
        text += [f"- seed {s}: 下层新物理步{l['actual_physical']}，覆盖{len(l['coverage'])}/180，更新{len(l['updates'])}次；验证初始/最佳/最终={l['validation'][0]['mean']:.3f}/{l['best_score']:.3f}/{l['validation'][-1]['mean']:.3f}，best点{l['best_point']}；耗时{l['seconds']:.1f}秒。",f"- 上层BC {bc[s]['epochs']}轮；RL {u['episode']}完整回合、{len(u['updates'])}次更新、覆盖60父实例各10遍；验证初始/最佳/最终={u['validation'][0]['mean']:.3f}/{u['best_score']:.3f}/{u['validation'][-1]['mean']:.3f}；BC/RL耗时{bc[s]['seconds']:.1f}/{u['seconds']:.1f}秒。冻结下层哈希{u['lower_sha']}。"]
    text+=['','## 五算法阶段性对比','','|算法|平均Cmax|18实例标准差|合法率|','|---|---:|---:|---:|']
    for r in main:text.append(f"|{r['algorithm']}|{r['mean_Cmax']:.3f}|{r['std_Cmax']:.3f}|100%|")
    for r in pairs:text.append(f"- F7相对{r['reference']}：改善{r['improvement_pct']:.2f}%，胜/平/负{r['wins']}/{r['ties']}/{r['losses']}。")
    text+=['','126条历史记录仅复核并复用，F7真实执行36条；合计162条。四种随机算法先取两个种子实例均值，CDR3每实例仅一条。已查看F2测试集属于阶段性比较，测试结果没有参与选优；没有运行其他对比算法或消融。历史计时和本轮计时来源不同，不声称精确加速比。',
           '', '## 源码与复现','','新增upper/f7_gae.py、upper/f7_trial_env.py、lower/f7_release_env.py，formal_benchmark/f7_data.py、f7_runtime.py、f7_train.py、f7_report.py与run_f7_gae_training.py。原始移植网络、PPO裁剪和Adam路径被F7子类复用，Critic重新初始化；不宣称恢复RP4优化器。',
           '', '`python -m formal_benchmark.run_f7_gae_training --all`。恢复状态保存policy/policy_old、Adam、全部RNG、训练实例排列及游标、计数、协议摘要，空buffer的更新边界才恢复。专项/旧快照回归详见pytest.txt与mechanism_tests.json。']
    (OUT/'F7_扩充训练数据与GAE增强双层算法完整报告.md').write_text('\n'.join(text)+'\n',encoding='utf8');print(json.dumps(data,ensure_ascii=False),flush=True)

def plots(means,main,lower,upper,bc):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=OUT/'figures';dest.mkdir(exist_ok=True);plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none'})
    def save(fig,name):fig.tight_layout();fig.savefig(dest/(name+'.svg'));fig.savefig(dest/(name+'.png'),dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));ax.bar(METHODS,[r['mean_Cmax'] for r in main],color=['#a4afb9']*4+['#c23b32']);ax.tick_params(axis='x',rotation=20);ax.set_ylabel('Mean Cmax');save(fig,'five_cmax')
    fig,ax=plt.subplots(figsize=(12,5));keys=list(f6.f5.test_bank())
    for a in METHODS:ax.plot(range(18),[next(r['Cmax'] for r in means if r['algorithm']==a and r['instance']==k) for k in keys],label=a)
    ax.set_xticks(range(18),keys,rotation=65,fontsize=7);ax.legend();ax.set_ylabel('Cmax');save(fig,'per_instance')
    fig,ax=plt.subplots(figsize=(8,5))
    for a in METHODS:ax.plot(['4-5','6','7-8'],[np.mean([r['Cmax'] for r in means if r['algorithm']==a and r['size']==z]) for z in ('4-5','6','7-8')],marker='o',label=a)
    ax.legend();ax.set_ylabel('Mean Cmax');save(fig,'by_size')
    for layer,data in [('lower',lower),('upper',upper)]:
        fig,axes=plt.subplots(2,1,figsize=(9,7))
        for s in SEEDS:
            val=data[s]['validation'];logs=data[s]['logs'];x='point' if layer=='lower' else 'episode'
            axes[0].plot([r['point'] for r in val],[r['mean'] for r in val],marker='o',label=str(s))
            axes[1].plot([r[x] for r in logs],[r['Cmax'] for r in logs],alpha=.5,label=str(s))
        axes[0].set_ylabel('Validation mean Cmax');axes[1].set_ylabel('Training episode Cmax');axes[0].legend();axes[1].legend();save(fig,layer+'_convergence')
        fig,axes=plt.subplots(3,1,figsize=(9,9))
        for s in SEEDS:
            updates=data[s]['updates']
            for ax,metric in zip(axes,['actor_loss','critic_loss','entropy']):ax.plot(range(len(updates)),[r[metric] for r in updates],label=str(s));ax.set_ylabel(metric);ax.legend()
        save(fig,layer+'_losses')
    fig,ax=plt.subplots(figsize=(8,4))
    for s in SEEDS:ax.plot([r['point'] for r in bc[s]['validation']],[r['mean'] for r in bc[s]['validation']],marker='o',label=str(s))
    ax.legend();ax.set_xlabel('BC epoch');ax.set_ylabel('Validation mean Cmax');save(fig,'upper_bc')
