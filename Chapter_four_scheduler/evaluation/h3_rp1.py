"""One preregistered bottleneck-aware round; existing PPO/MAPPO only."""
import argparse
import gzip
import json
import random
import time
from pathlib import Path
import numpy as np
from model import generate_instance,save_instance,load_instance,FactoryAssignment
from allocation.coordinator import FactoryCoordinator,project_factory
from engine import EventEnv
from upper.h2 import FeedbackPolicy,FeedbackMemory,parameters,load,save
from upper.ppo import PPO
from upper.io import seed_everything
from lower.quality import QualityMAPPO,QualityMemory,QualityStationEnv
from lower.quality_io import load_policy,save_policy,parameters as lp,sha256
from lower.train import run_episode
from evaluation.h2_train import ROOT as H2,LOWERS,episode,write
from evaluation.h3 import PPO_CONFIG,snapshot,delta

ROOT=Path('reports/P4_C03_H3_RP1')
COUNTS=dict(factory_executions=0,event_envs=0,event_steps=0)

def instrument():
    if getattr(EventEnv,'rp1_counted',False): return
    original_init=EventEnv.__init__; original_step=EventEnv.step; original_execute=FactoryCoordinator.execute
    def init(self,*a,**kw): COUNTS['event_envs']+=1; original_init(self,*a,**kw)
    def step(self,*a,**kw): COUNTS['event_steps']+=1; return original_step(self,*a,**kw)
    def execute(self,*a,**kw): COUNTS['factory_executions']+=1; return original_execute(self,*a,**kw)
    EventEnv.__init__=init; EventEnv.step=step; FactoryCoordinator.execute=execute; EventEnv.rp1_counted=True

def append(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'at',encoding='utf-8') as stream: stream.write(json.dumps(data,separators=(',',':'))+'\n')

def freeze():
    old=json.loads((H2/'splits.json').read_text()); result=dict(train=old['train'].copy(),validation=old['validation'].copy(),historical=old['test'].copy(),test=[])
    recipes=[(4,2,4,'chain'),(6,3,5,'fork_join'),(8,2,5,'random'),(5,3,6,'fork_join')]
    for group,offset in [('train',0),('validation',100),('test',200)]:
        for k,(orders,factories,stages,topology) in enumerate(recipes):
            seed=20261500+offset+k; name=f'rp1_{group}_{k}'
            cfg=dict(orders=orders,stages_per_order=stages,topology=topology,duration_range=[1,14],
                     qualification_probability=.7+.05*(k%3),conflict_probability=[.2,.5,.7,.4][k],
                     mode_weights={'H':1,'R':1,'H/R':1,'H&R':1+k%3},
                     factories=[dict(workers=1+(j+k)%2,robots=1+(j+1)%2,stations=1+j%2,duration_multiplier=1+(j+k)%2) for j in range(factories)])
            i=generate_instance(cfg,seed); path=ROOT/'instances'/(name+'.json')
            if path.exists():
                if load_instance(path).digest!=i.digest: raise ValueError('Frozen data conflict')
            else: save_instance(i,path)
            result[group].append(name)
    protocol=dict(splits=result,seeds=[20261611,20261612,20261613],A=120,B=120,C=120,
                  upper_control=240,lower_control=120,uniform_control=120,validation_every=24,
                  bottleneck_probability=.6,selection='strict raw validation mean global Cmax minimum, initial eligible, earliest ties',
                  optimizer=PPO_CONFIG,rounds=1,test='four newly generated tests evaluated only after all stages; H2 tests historical',
                  lower_initial=LOWERS[51],initial_upper='corresponding H2 best',stage_reward='unchanged local -Cmax/Tref for lower; global -Cmax/Tref for upper')
    path=ROOT/'protocol.json'
    if path.exists():
        if json.loads(path.read_text())!=protocol: raise ValueError('Preregistered protocol conflict')
    else: write(path,protocol)
    return protocol

def dataset(name):
    root=ROOT if name.startswith('rp1_') else H2
    return load_instance(root/'instances'/(name+'.json'))

def systems(policy,lower,names,events=True):
    previous=LOWERS[51]; LOWERS[51]=str(lower)
    try: return {n:episode(dataset(n),51,policy,include_events=events) for n in names}
    finally: LOWERS[51]=previous

def validation(policy,lower):
    runs=systems(policy,lower,json.loads((ROOT/'protocol.json').read_text())['splits']['validation'])
    return float(np.mean([r['Cmax'] for r in runs.values()])),runs

def choose_factory(finish,rng,ratio=.6):
    if not finish: raise ValueError('No active factories')
    maximum=max(finish.values()); bottlenecks=sorted(f for f,c in finish.items() if c==maximum)
    others=sorted(set(finish)-set(bottlenecks))
    pool=sorted(finish) if ratio is None else (bottlenecks if not others or rng.random()<ratio else others)
    return rng.choice(pool),bottlenecks

def stage(out,kind,upper_path,lower_path,seed,count,ratio=.6):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'audit.json').exists() or (out/'episodes.jsonl.gz').exists(): raise ValueError('Stage output exists')
    seed_everything(seed); rng=random.Random(seed); start=time.perf_counter(); counters=COUNTS.copy()
    protocol=json.loads((ROOT/'protocol.json').read_text()); train=protocol['splits']['train']
    upper=load(upper_path); upper_hash=sha256(upper_path); lower_hash=sha256(lower_path)
    if kind=='upper':
        agent=PPO(parameters(),PPO_CONFIG,policy_class=FeedbackPolicy); agent.policy.load_state_dict(upper.state_dict()); agent.policy_old.load_state_dict(upper.state_dict())
        memory=FeedbackMemory(); saver=lambda p:save(p,agent.policy)
        before=snapshot(agent.policy); current_lower=lower_path
    else:
        initial=systems(upper,lower_path,[train[0]])[train[0]]; i=dataset(train[0]); a=FactoryAssignment(tuple(initial['assignments'].items()))
        sub=next(project_factory(i,a,f.id) for f in i.factories if f.id in initial['assignments'].values())
        agent=QualityMAPPO(lp(),PPO_CONFIG); restored=load_policy(lower_path,QualityStationEnv(sub))
        agent.policy.load_state_dict(restored.state_dict()); agent.policy_old.load_state_dict(restored.state_dict())
        memory=QualityMemory(); saver=lambda p:save_policy(p,agent.policy,lp(),[dataset(n).digest for n in train])
        before=snapshot(agent.policy); saver(out/'current.json'); current_lower=out/'current.json'
    saver(out/'initial.json'); saver(out/'best.json'); value,runs=validation(agent.policy if kind=='upper' else upper,current_lower)
    best=value; best_ep=0; append(out/'validation.jsonl.gz',dict(episode=0,mean=value,runs=runs)); updates=[]; samples=[]
    for ep in range(1,count+1):
        name=train[(ep-1)%len(train)]; i=dataset(name)
        if kind=='upper':
            previous=LOWERS[51]; LOWERS[51]=str(lower_path)
            try: record=episode(i,51,agent.policy_old,True,memory,True)
            finally: LOWERS[51]=previous
        else:
            # Real complete hierarchy before every local sample; no cached Cmax oracle.
            full=systems(upper,current_lower,[name])[name]
            finish={f:r['Cmax'] for f,r in full['factory_runs'].items() if not r['idle']}
            fid,tied=choose_factory(finish,rng,ratio)
            a=FactoryAssignment(tuple(full['assignments'].items())); sub=project_factory(i,a,fid)
            local=run_episode(QualityStationEnv(sub),agent.policy_old,memory=memory,episode_id=ep)
            info=dict(episode=ep,instance=name,chosen_factory=fid,bottlenecks=tied,chosen_bottleneck=fid in tied,
                      factory_Cmax=finish,global_Cmax=full['Cmax'],sub_orders=len(sub.orders),stages=len(sub.stages))
            samples.append(info); record=dict(**info,subinstance=sub.to_dict(),full_before=full,local=local)
        append(out/'episodes.jsonl.gz',dict(episode=ep,instance=name,record=record))
        if ep%12==0 or ep==count:
            stats=agent.update(memory.padded()); memory=FeedbackMemory() if kind=='upper' else QualityMemory()
            if kind!='upper': saver(out/'current.json')
            stats.update(episode=ep); updates.append(stats)
        if ep%24==0 or ep==count:
            value,runs=validation(agent.policy if kind=='upper' else upper,current_lower)
            updates[-1]['validation_global_Cmax']=value
            append(out/'validation.jsonl.gz',dict(episode=ep,mean=value,runs=runs))
            if value<best: best=value; best_ep=ep; saver(out/'best.json')
            print(seed,out.name,ep,value,flush=True)
    saver(out/'final.json')
    if sha256(lower_path)!=lower_hash or sha256(upper_path)!=upper_hash: raise RuntimeError('Input/frozen weights changed')
    restored_best=load(out/'best.json') if kind=='upper' else load_policy(out/'best.json',QualityStationEnv(sub))
    write(out/'updates.json',updates); write(out/'sampling.json',samples)
    write(out/'audit.json',dict(seed=seed,kind=kind,episodes=count,ratio=ratio,best_episode=best_ep,best_validation=best,
          parameter_delta=delta(before,agent.policy),selected_delta=delta(before,restored_best),
          frozen_before=lower_hash if kind=='upper' else upper_hash,frozen_after=sha256(lower_path if kind=='upper' else upper_path),
          elapsed_s=time.perf_counter()-start,counts={k:COUNTS[k]-counters[k] for k in COUNTS}))
    return out/'best.json',out/'final.json'

def train(seed,smoke=False):
    instrument(); protocol=freeze(); out=ROOT/(f'smoke_{seed}' if smoke else f'seed_{seed}'); out.mkdir(parents=True,exist_ok=True)
    if (out/'start.json').exists(): raise ValueError('Output exists')
    index=0 if smoke else seed-20261611; upper=H2/f'seed_{20261311+index}/best.json'; lower=Path(LOWERS[51])
    write(out/'start.json',dict(seed=seed,upper=str(upper),lower=str(lower),upper_sha=sha256(upper),lower_sha=sha256(lower)))
    count=2 if smoke else 120
    a,af=stage(out/'A','upper',upper,lower,seed,count)
    b,bf=stage(out/'B','lower',a,lower,seed+100,count)
    uniform,uf=stage(out/'B_uniform','lower',a,lower,seed+100,count,None)
    c,cf=stage(out/'C','upper',a,b,seed+200,count)
    u,ufinal=stage(out/'upper_only','upper',upper,lower,seed,count*2)
    l,lf=stage(out/'lower_only','lower',upper,lower,seed+100,count)
    arms=dict(initial=(upper,lower),upper_best=(u,lower),upper_final=(ufinal,lower),lower_best=(upper,l),lower_final=(upper,lf),
              alternating_best=(c,b),alternating_final=(cf,b),all_last_diagnostic=(cf,bf),AB_best=(a,b),uniform_B_best=(a,uniform),uniform_B_final=(a,uf))
    begin=time.perf_counter(); before=COUNTS.copy(); summaries={}
    for arm,(up,lo) in arms.items():
        eval_splits=protocol['splits'] if not smoke else {k:v[:1] for k,v in protocol['splits'].items() if k in ['train','validation']}
        runs=systems(load(up),lo,sum(eval_splits.values(),[]))
        append(out/'evaluation.jsonl.gz',dict(arm=arm,upper=str(up),lower=str(lo),runs=runs))
        summaries[arm]={split:dict(mean=float(np.mean([runs[n]['Cmax'] for n in names])),std=float(np.std([runs[n]['Cmax'] for n in names]))) for split,names in eval_splits.items()}
    write(out/'summary.json',dict(seed=seed,arms=summaries,evaluation_s=time.perf_counter()-begin,counts={k:COUNTS[k]-before[k] for k in COUNTS}))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--freeze',action='store_true');p.add_argument('--seed',type=int);p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.freeze: freeze()
    else: train(a.seed,a.smoke)
