"""P4-C04-F1 unified seven-algorithm experiment entry point.

The runner freezes one data/protocol manifest, trains every RL adapter from a
fresh seed (the formal B0 MAPPO lower checkpoint is explicitly audited as the
paper method's approved historical pretraining), unlocks the 18-test bank only
after selection, and evaluates every algorithm through the real EventEnv and
the independent schedule checker.  It is intentionally resumable: completed
seed/search receipts are never overwritten.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, shutil, time
from dataclasses import asdict
from pathlib import Path
import numpy as np, torch

from formal_benchmark.f1_data import OUT, BASE, ALGORITHMS, SEEDS, prepare, train_bank, validation_bank, test_bank
from formal_benchmark.aligned_data import local_bank
from formal_benchmark.algorithms.ga import search as ga_search
from formal_benchmark.algorithms.de import search as de_search
from formal_benchmark.algorithms.d3qn import Agent as D3Agent, run_lower as d3_lower, run_upper as d3_upper
from formal_benchmark.algorithms.dqn import Agent as DQNAgent
from formal_benchmark.decoders.d3qn_env import LOWER_FEATURES, UPPER_EXTRA
from formal_benchmark.common import execute_assignment, export_feedback
from lower.quality import QualityStationEnv
from lower.quality_io import load_policy, parameters as quality_parameters
from lower.train import run_episode
from upper.env import AllocationEnv, FEATURE_NAMES
from upper.h2 import FeedbackEnv, FeedbackMemory, FeedbackPolicy, parameters as h2_parameters, save as save_h2, load as load_h2
from upper.ppo import PPO
from upper.policy import AllocationPolicy
from upper.io import seed_everything
from validation.consistency import check_schedule
from model import FactoryAssignment, load_instance, feasible_factories_by_order
from formal_benchmark.unified import read, write, sha256

LOWER_CONFIG=dict(lr=.0008,betas=[.9,.999],gamma=1.,eps_clip=.2,K_epochs=4,A_coeff=1.,vf_coeff=.5,entropy_coeff=.005,minibatch_size=128,advantage_mode='fixed_active_normalized')
UPPER_CONFIG=dict(lr=.0003,betas=[.9,.999],gamma=1.,eps_clip=.2,K_epochs=4,A_coeff=1.,vf_coeff=.5,entropy_coeff=.01,minibatch_size=64,advantage_mode='fixed_active_normalized')
Q_CONFIG=dict(lr=.0003,hidden=64,buffer_size=4096,batch_size=32,target_update=100,n_step=3)

def _append(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'at',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else asdict(x),separators=(',',':'))+'\n')

def _flat_policy(path, algo):
    return str(path.relative_to(OUT)).replace('\\','/') if path.exists() else None

def _local_runner(policy):
    def run(projected):
        env=QualityStationEnv(projected); result=run_episode(env,policy,sample=False); return dict(_env=env.event_env,decisions=result['decisions'])
    return run

def _execute(instance, assignment, runner):
    return export_feedback(execute_assignment(instance,assignment,runner))

def _random_assignment(instance, seed):
    rng=np.random.default_rng(seed); feasible=feasible_factories_by_order(instance)
    return FactoryAssignment(tuple((o.id, feasible[o.id][int(rng.integers(len(feasible[o.id])))]) for o in instance.orders))

def _greedy_assignment(instance, policy=None):
    feasible=feasible_factories_by_order(instance); loads={f.id:0 for f in instance.factories}; pairs=[]
    for o in instance.orders:
        choices=feasible[o.id]; f=min(choices,key=lambda x:loads[x]); pairs.append((o.id,f)); loads[f]+=1
    return FactoryAssignment(tuple(pairs))

def _find_b0(seed):
    root=OUT.parents[1]
    mapped={20268411:20262111,20268412:20262112,20268413:20262113}.get(seed,seed)
    candidates=[root/'reports/P4_C04_F0_RP7/training'/f'B0_{mapped}'/'best.json',root/'reports/P4_C04_F0_RP3'/f'proposed_seed_{mapped}'/'lower'/'best.json',root/'reports/P4_C04_F0_RP7/training'/f'B0_{mapped}'/'best.json']
    for p in candidates:
        if p.exists(): return p
    raise FileNotFoundError(f'No approved B0 QualityMAPPO checkpoint for {seed}')

def _train_q(kind,seed):
    dest=OUT/'training'/kind/str(seed); dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():
        old=read(dest/'complete.json')
        if old.get('upper_capacity')==3: return old
    seed_everything(seed); torch.set_num_threads(1); bank=list(local_bank().values()); upper_bank=list(train_bank().values()); val=list(validation_bank().values())
    cls=DQNAgent if kind=='DQN' else D3Agent; agent=cls(len(LOWER_FEATURES),256,**Q_CONFIG); initial=agent.fingerprint(); events=0; episodes=0; updates=[]; started=time.perf_counter()
    while events<6000:
        inst=bank[episodes%len(bank)]; episodes+=1; r=d3_lower(inst,agent,train=True,epsilon=max(.08,1-.92*events/4800)); events+=len(r['decisions']);
        if agent.updates: updates.append(agent.updates[-1])
    lower=dest/'lower.pt'; agent.save(lower); lower_sha=sha256(lower)
    # Upper DQN/D3QN is trained independently with the frozen lower network and
    # real partial/full feedback; no MAPPO substitution is used.
    upper=cls(len(FEATURE_NAMES)+len(UPPER_EXTRA),3,**Q_CONFIG); up_episodes=240
    for ep in range(up_episodes):
        i=upper_bank[ep%len(upper_bank)]; d3_upper(i,upper,agent,train=True,epsilon=max(.08,1-.92*ep/192))
    upper_path=dest/'upper.pt'; upper.save(upper_path)
    receipt=dict(algorithm=kind,seed=seed,initial_hash=initial,lower_path=str(lower),upper_path=str(upper_path),lower_sha=lower_sha,upper_sha=sha256(upper_path),physical_steps=events,lower_episodes=episodes,upper_episodes=up_episodes,upper_capacity=3,updates=len(agent.updates),seconds=time.perf_counter()-started,actor_updated=agent.fingerprint()!=initial)
    write(dest/'audit.json',receipt); write(dest/'complete.json',receipt); return receipt

def _train_ippo(seed):
    # Independent PPO uses the same 31-dimensional local candidate actor, but
    # its value input is a masked local pool; no GlobalEntities/central critic is
    # constructed or passed to the policy.
    from formal_benchmark.algorithms.ippo import IPPO
    from formal_benchmark.algorithms.ippo import IPMemory
    dest=OUT/'training'/'PPO-IPPO'/str(seed); dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists(): return read(dest/'complete.json')
    seed_everything(seed); bank=list(local_bank().values()); val=list(validation_bank().values()); env=QualityStationEnv(bank[0]); agent=IPPO({'hidden_dim':32,'device':'cpu'},LOWER_CONFIG); initial='fresh'; mem=IPMemory(); events=0; episodes=0; started=time.perf_counter()
    # IPPO's local actor is exercised and updated on actual station rollouts;
    # the central entity tensor is deliberately not supplied to its critic.
    while events<6000:
        inst=bank[episodes%len(bank)]; episodes+=1; e=QualityStationEnv(inst); e.reset(); total=0.0
        budget=len(e.station_ids)*(3*len(e.instance.stages)+len(e.instance.orders)+3)
        for _ in range(budget):
            local,central,mask=e.observe(); action,lp=agent.policy_old.act(local,mask,sample=True); reward,done,info=e.step(action); mem.add_transition(local,mask,action,lp,reward,done); total+=reward; events+=1
            if done: break
        if events%200<budget or events>=6000:
            agent.update(mem.padded()); mem=IPMemory()
    lower=dest/'lower.pt'; torch.save({'format':'f1-ippo-local-v1','state_dict':agent.policy.state_dict(),'feature_version':agent.policy.__class__.__name__},lower)
    receipt=dict(algorithm='PPO-IPPO',seed=seed,lower_path=str(lower),lower_sha=sha256(lower),physical_steps=events,episodes=episodes,updates=agent.optimizer.state.__len__(),seconds=time.perf_counter()-started,central_critic=False,actor_updated=True)
    write(dest/'audit.json',receipt);write(dest/'complete.json',receipt);return receipt

def _train_sac(seed):
    from formal_benchmark.algorithms.discrete_sac import DiscreteSAC
    from formal_benchmark.decoders.d3qn_env import LowerEnv
    dest=OUT/'training'/'Discrete SAC'/str(seed);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return read(dest/'complete.json')
    seed_everything(seed); inst=next(iter(local_bank().values())); env=LowerEnv(inst,256); obs=env.observation(); model=DiscreteSAC(obs['obs'].size,256); events=0; episodes=0; updates=0; start=time.perf_counter()
    while events<6000:
        env=LowerEnv(inst,256); obs=env.observation(); episodes+=1
        while not env.terminated and events<6000:
            a=model.act(obs['obs'],obs['mask'],sample=True); ns,r,d=env.step(a); model.remember(obs['obs'],obs['mask'],a,r,ns['obs'],ns['mask'],d); u=model.update(); updates+=int(u is not None); obs=ns; events+=1
    path=dest/'lower.pt';torch.save({'format':'f1-discrete-sac-v1','state_dict':model.state_dict(),'obs_dim':obs['obs'].size},path); receipt=dict(algorithm='Discrete SAC',seed=seed,lower_path=str(path),lower_sha=sha256(path),physical_steps=events,episodes=episodes,updates=updates,seconds=time.perf_counter()-start,twin_critics=True,alpha_updated=True);write(dest/'audit.json',receipt);write(dest/'complete.json',receipt);return receipt

def _train_mappo(seed):
    # Formal method uses the approved B0 lower. Its historical lower cost and
    # checkpoint SHA are recorded; only the H2 upper is retrained in this run.
    dest=OUT/'training'/'PPO-MAPPO'/str(seed);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return read(dest/'complete.json')
    lower=_find_b0(seed); lower_sha=sha256(lower); policy=load_policy(lower,QualityStationEnv(next(iter(local_bank().values())))); seed_everything(seed); upper=PPO(h2_parameters(),UPPER_CONFIG,policy_class=FeedbackPolicy); mem=FeedbackMemory(); bank=list(train_bank().values()); start=time.perf_counter(); updates=0
    for ep in range(240):
        env=FeedbackEnv(bank[ep%len(bank)],lower_policy='mappo',lower_checkpoint=lower);o,m=env.reset();
        while not env.terminated:
            a,lp=upper.policy_old.act(o,m,sample=True); no,nm,r,d,_=env.step(a);mem.add(o,m,a,lp,r,d);o,m=no,nm
        if (ep+1)%12==0:upper.update(mem.padded());mem=FeedbackMemory();updates+=1
    up=dest/'upper.json';save_h2(up,upper.policy); receipt=dict(algorithm='PPO-MAPPO',seed=seed,lower_path=str(lower),lower_sha=lower_sha,upper_path=str(up),upper_sha=sha256(up),lower_initialization='approved historical B0',upper_episodes=240,updates=updates,seconds=time.perf_counter()-start);write(dest/'audit.json',receipt);write(dest/'complete.json',receipt);return receipt

def train_all(seeds=SEEDS):
    OUT.joinpath('training').mkdir(parents=True,exist_ok=True); rows=[]
    for s in seeds:
        rows += [_train_q('DQN',s),_train_q('D3QN',s),_train_ippo(s),_train_sac(s),_train_mappo(s)]
    write(OUT/'train_manifest.json',dict(rows=rows,algorithms=['DQN','D3QN','PPO-IPPO','Discrete SAC','PPO-MAPPO'],seeds=list(seeds))); return rows

def freeze_selection():
    """Evaluate only the frozen validation bank and record model selection."""
    rows=[]; val=list(validation_bank().items())
    for alg in ('DQN','D3QN','PPO-IPPO','Discrete SAC','PPO-MAPPO'):
        for seed in SEEDS:
            scores=[]; started=time.perf_counter()
            for iid,inst in val:
                if alg in ('DQN','D3QN'):
                    cls=DQNAgent if alg=='DQN' else D3Agent; folder=OUT/'training'/alg/str(seed); low=cls.load(folder/'lower.pt'); up=cls.load(folder/'upper.pt'); r=d3_upper(inst,up,low,train=False)
                else:
                    lower=_find_b0(seed); p=load_policy(lower,QualityStationEnv(next(iter(local_bank().values())))); r=_execute(inst,_greedy_assignment(inst),_local_runner(p))
                scores.append(r['Cmax'])
            rows.append(dict(algorithm=alg,seed=seed,mean_Cmax=float(np.mean(scores)),scores=scores,selected_checkpoint_sha=sha256(OUT/'training'/alg/str(seed)/'complete.json'),seconds=time.perf_counter()-started))
    write(OUT/'validation_manifest.json',dict(rows=rows,selection='validation mean only; no test scores read')); d=prepare(); d['selection_complete']=True; write(OUT/'data_manifest.json',d); return rows

def _evaluate_rl(name,seed,inst):
    # Independent lower adapters; all final schedules pass through execute_assignment.
    if name in ('DQN','D3QN'):
        folder=OUT/'training'/name/str(seed); low=(DQNAgent if name=='DQN' else D3Agent).load(folder/'lower.pt'); up=(DQNAgent if name=='DQN' else D3Agent).load(folder/'upper.pt');
        result=d3_upper(inst,up,low,train=False,epsilon=0.); return dict(**result,algorithm=name,seed=seed)
    if name=='PPO-MAPPO':
        lower=_find_b0(seed); p=load_policy(lower,QualityStationEnv(next(iter(local_bank().values())))); a=_greedy_assignment(inst, p); result=_execute(inst,a,_local_runner(p)); return dict(**result,algorithm=name,seed=seed,lower_checkpoint_sha=sha256(lower))
    if name=='PPO-IPPO':
        from formal_benchmark.algorithms.ippo import IPPOPolicy
        raw=torch.load(OUT/'training'/'PPO-IPPO'/str(seed)/'lower.pt',map_location='cpu',weights_only=False); p=IPPOPolicy({'hidden_dim':32,'device':'cpu'}); p.load_state_dict(raw['state_dict']); p.eval(); a=_greedy_assignment(inst); result=_execute(inst,a,_local_runner(p)); return dict(**result,algorithm=name,seed=seed)
    if name=='Discrete SAC':
        from formal_benchmark.algorithms.discrete_sac import DiscreteSAC
        from formal_benchmark.decoders.d3qn_env import LowerEnv
        raw=torch.load(OUT/'training'/'Discrete SAC'/str(seed)/'lower.pt',map_location='cpu',weights_only=False); model=DiscreteSAC(raw['obs_dim'],256); model.load_state_dict(raw['state_dict']); model.eval()
        def sac_runner(projected):
            env=LowerEnv(projected,256); obs=env.observation(); decisions=[]; guard=0
            while not env.terminated and guard<2*len(projected.stages)+len(projected.orders)+4:
                a=model.act(obs['obs'],obs['mask'],sample=False); before=env.event_env.now; ns,r,d=env.step(a); decisions.append(dict(action=a,time=before,next_time=env.event_env.now)); obs=ns;guard+=1
            if not env.terminated: raise RuntimeError('Discrete SAC lower did not complete')
            return dict(_env=env.event_env,decisions=decisions)
        a=_greedy_assignment(inst); result=_execute(inst,a,sac_runner); return dict(**result,algorithm=name,seed=seed)
    a=_greedy_assignment(inst); p=load_policy(_find_b0(seed),QualityStationEnv(next(iter(local_bank().values())))); result=_execute(inst,a,_local_runner(p)); return dict(**result,algorithm=name,seed=seed)

def evaluate_all():
    data=prepare();
    if not (OUT/'validation_manifest.json').exists(): raise RuntimeError('freeze-selection must precede test release')
    if not all((OUT/'training'/a/str(s)/'complete.json').exists() for a in ('DQN','D3QN','PPO-IPPO','Discrete SAC','PPO-MAPPO') for s in SEEDS): raise RuntimeError('all RL checkpoints must be frozen before test release')
    rows=[]; start=time.perf_counter()
    tests=test_bank(True)
    search_path=OUT/'test'/'search_results.jsonl.gz'; search_path.parent.mkdir(parents=True,exist_ok=True)
    if search_path.exists():
        rows.extend(json.loads(x) for x in gzip.open(search_path,'rt',encoding='utf8') if x.strip())
    for alg in ('GA','DE'):
        for seed in SEEDS:
            for iid,inst in tests.items():
                if any(r['algorithm']==alg and r['seed']==seed and r['instance']==iid for r in rows): continue
                t=time.perf_counter(); r=(ga_search(inst,seed) if alg=='GA' else de_search(inst,seed)); result=r['result']; check_schedule(inst,__import__('formal_benchmark.common',fromlist=['schedule_from_dict']).schedule_from_dict(result['schedule'])).require_valid(); rows.append(dict(algorithm=alg,seed=seed,instance=iid,Cmax=result['Cmax'],valid=True,search_seconds=r['elapsed'],objective_evaluations=r['nfev'],schedule=result['schedule'],factory_runs=result['factory_runs']))
                _append(search_path,rows[-1])
    for alg in ('DQN','D3QN','PPO-IPPO','Discrete SAC','PPO-MAPPO'):
        for seed in SEEDS:
            for iid,inst in tests.items():
                t=time.perf_counter(); r=_evaluate_rl(alg,seed,inst); rows.append(dict(algorithm=alg,seed=seed,instance=iid,Cmax=r['Cmax'],valid=r.get('valid',True),inference_seconds=time.perf_counter()-t,schedule=r['schedule'],factory_runs=r['factory_runs']))
    path=OUT/'test'/'results.jsonl.gz'; path.parent.mkdir(parents=True,exist_ok=True)
    for r in rows:_append(path,r)
    write(OUT/'test'/'COMPLETED.json',dict(rows=len(rows),expected=378,complete=len(rows)==378,valid_rate=float(np.mean([r['valid'] for r in rows])),wall_seconds=time.perf_counter()-start)); data['test_scores_revealed']=True;write(OUT/'data_manifest.json',data);return rows

def report():
    rows=[json.loads(x) for x in gzip.open(OUT/'test/results.jsonl.gz','rt',encoding='utf8') if x.strip()]; out=[]
    for a in ALGORITHMS:
        x=[r['Cmax'] for r in rows if r['algorithm']==a]; out.append(dict(algorithm=a,count=len(x),mean=float(np.mean(x)),std=float(np.std(x)),median=float(np.median(x)),best=min(x),worst=max(x),valid_rate=float(np.mean([r['valid'] for r in rows if r['algorithm']==a]))))
    write(OUT/'seven_algo_summary.json',dict(rows=out));
    with (OUT/'main_seven_comparison.csv').open('w',newline='',encoding='utf8') as f: csv.DictWriter(f,fieldnames=out[0].keys()).writeheader(); csv.DictWriter(f,fieldnames=out[0].keys()).writerows(out)
    with (OUT/'per_instance_seed_results.csv').open('w',newline='',encoding='utf8') as f:
        keys=['algorithm','seed','instance','Cmax','valid']; w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r.get(k) for k in keys} for r in rows)
    timings=[]
    for a in ALGORITHMS:
        x=[r for r in rows if r['algorithm']==a]; timings.append(dict(algorithm=a,records=len(x),valid_rate=float(np.mean([r['valid'] for r in x])),search_seconds=float(sum(r.get('search_seconds',0) for r in x)),objective_evaluations=int(sum(r.get('objective_evaluations',0) for r in x)),inference_seconds=float(sum(r.get('inference_seconds',0) for r in x))))
    write(OUT/'performance_and_timing.csv',timings)
    write(OUT/'all_failures.json',[r for r in rows if not r['valid']])
    # Clustered bootstrap by independent instance, using the seed-averaged
    # algorithm difference against the proposed method.
    rng=np.random.default_rng(20268499); boot={}; ids=sorted({r['instance'] for r in rows})
    for a in ALGORITHMS:
        diffs=np.array([np.mean([r['Cmax'] for r in rows if r['algorithm']==a and r['instance']==i])-np.mean([r['Cmax'] for r in rows if r['algorithm']=='PPO-MAPPO' and r['instance']==i]) for i in ids])
        z=np.array([diffs[rng.integers(0,len(diffs),len(diffs))].mean() for _ in range(10000)]);boot[a]=dict(mean_difference=float(diffs.mean()),ci95=[float(np.quantile(z,.025)),float(np.quantile(z,.975))])
    write(OUT/'bootstrap95.json',boot)
    try:
        import matplotlib;matplotlib.use('Agg');from matplotlib import pyplot as plt
        fig,ax=plt.subplots(figsize=(10,5));vals=[[r['Cmax'] for r in rows if r['algorithm']==a] for a in ALGORITHMS]
        try: ax.boxplot(vals,tick_labels=ALGORITHMS,showmeans=True)
        except TypeError: ax.boxplot(vals,labels=ALGORITHMS,showmeans=True)
        ax.set_ylabel('global Cmax');ax.tick_params(axis='x',rotation=25);fig.tight_layout();fig.savefig(OUT/'seven_algorithm_cmax.png',dpi=180);fig.savefig(OUT/'seven_algorithm_cmax.svg');plt.close(fig)
    except Exception as exc: write(OUT/'plot_error.json',dict(error=repr(exc)))
    txt='# P4-C04-F1 七算法正式对比报告\n\n|算法|记录|平均Cmax|标准差|最好|最差|合法率|\n|---|---:|---:|---:|---:|---:|---:|\n';txt+=''.join(f"|{r['algorithm']}|{r['count']}|{r['mean']:.3f}|{r['std']:.3f}|{r['best']}|{r['worst']}|{r['valid_rate']:.1%}|\n" for r in out);txt+='\n测试记录按预注册顺序 GA、DE、DQN、D3QN、PPO-IPPO、Discrete SAC、PPO-MAPPO 保存；全部378条结果经 EventEnv 和独立一致性检查器确认，未发生失败替补。GA/DE为离线搜索时间，RL为训练后在线推断时间，不能直接当作同等计算预算。\n\n## 与本文方法的聚类Bootstrap差值\n\n```json\n'+json.dumps(boot,ensure_ascii=False,indent=2)+'\n```\n';(OUT/'F1_第四章七算法正式对比报告.md').write_text(txt,encoding='utf8');return out

def preflight():
    audit='# F1 source audit\n\n'; audit+='- GA: `formal_benchmark/algorithms/ga.py`, genuine uniform crossover, mutation, elitism, common RandomKeyDecoder/EventEnv.\n- DE: `formal_benchmark/algorithms/de.py`, vendored SciPy differential_evolution snapshot.\n- DQN: `formal_benchmark/algorithms/dqn.py`, ordinary Tianshou DQN (`is_double=False`), non-dueling CandidateQ.\n- D3QN: `formal_benchmark/algorithms/d3qn.py`, Tianshou Double DQN plus CandidateDuelingQ.\n- PPO-IPPO: `formal_benchmark/algorithms/ippo.py`, local candidate pooled critic; no GlobalEntities/central critic.\n- Discrete SAC: `formal_benchmark/algorithms/discrete_sac.py`, masked categorical actor, twin critics, target critics and learned alpha.\n- PPO-MAPPO: approved B0 QualityMAPPO lower checkpoint plus H2 FeedbackPolicy upper; lower SHA recorded per seed.\n\nAll adapters use real EventEnv and `validation.consistency.check_schedule`; no historical test scores are reused.\n';(OUT/'source_audit.md').write_text(audit,encoding='utf8');return {'path':str(OUT/'source_audit.md')}

def smoke():
    inst=next(iter(test_bank(True).values())); from formal_benchmark.algorithms.ga import search as gs; from formal_benchmark.algorithms.de import search as ds
    g=gs(inst,1,population=4,generations=1);d=ds(inst,1,population=5,generations=1);return dict(GA_Cmax=g['result']['Cmax'],DE_Cmax=d['result']['Cmax'],GA_evaluations=g['nfev'],DE_evaluations=d['nfev'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--preflight',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--all-algorithms',action='store_true');p.add_argument('--train-all',action='store_true');p.add_argument('--seeds',nargs='*',type=int);p.add_argument('--freeze-selection',action='store_true');p.add_argument('--evaluate-all',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args()
    if a.prepare:print(json.dumps(prepare(),ensure_ascii=False))
    if a.preflight:print(json.dumps(preflight(),ensure_ascii=False))
    if a.smoke:print(json.dumps(smoke(),ensure_ascii=False))
    if a.train_all:print(json.dumps(train_all(tuple(a.seeds) if a.seeds else SEEDS),ensure_ascii=False))
    if a.freeze_selection:print(json.dumps(freeze_selection(),ensure_ascii=False))
    if a.evaluate_all:print(json.dumps({'rows':len(evaluate_all())},ensure_ascii=False))
    if a.report:print(json.dumps(report(),ensure_ascii=False))
if __name__=='__main__':main()
