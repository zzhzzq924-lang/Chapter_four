"""Frozen multi-instance H2 experiment; inherited donor PPO updates."""
import argparse
import json
from pathlib import Path
import numpy as np
from model import generate_instance, save_instance, load_instance
from upper.h2 import FeedbackEnv, FeedbackPolicy, FeedbackMemory, parameters, save, load
from upper.ppo import PPO
from upper.io import seed_everything
from lower.quality_io import sha256

ROOT = Path('reports/P4_C03_H2')
LOWERS = {n: f'reports/P4_C03_L2_RP1/quality/seed_202612{n}/final_policy.json' for n in (51,52,53)}

def write(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')

def freeze():
    splits={}
    recipes=[('train',4,2,4,'chain'),('train',6,3,5,'fork_join'),('train',8,2,4,'random'),
             ('validation',5,3,4,'fork_join'),('validation',4,2,5,'random'),
             ('test',7,3,4,'random'),('test',8,2,5,'fork_join')]
    for index,(split,orders,factories,stages,topology) in enumerate(recipes):
        name=f'{split}_{index}'; path=ROOT/'instances'/(name+'.json')
        config=dict(orders=orders,stages_per_order=stages,topology=topology,qualification_probability=.8,
                    duration_range=[1,12],conflict_probability=.3,
                    factories=[dict(workers=1+k%2,robots=1+(k+1)%2,stations=1+k%2,duration_multiplier=1+k%2) for k in range(factories)])
        instance=generate_instance(config,20261300+index)
        if path.exists() and load_instance(path).digest!=instance.digest: raise ValueError('Frozen instance changed')
        save_instance(instance,path); splits.setdefault(split,[]).append(name)
    write(ROOT/'splits.json',splits); return splits

def episode(instance, lower, policy, sample=False, memory=None, include_events=False):
    env=FeedbackEnv(instance,lower_policy='mappo',lower_checkpoint=LOWERS[lower]); obs,mask=env.reset()
    transitions=[]; reward_sum=0
    while not env.terminated:
        action,lp=policy.act(obs,mask,sample=sample)
        nxt,nmask,reward,done,_=env.step(action)
        if memory is not None: memory.add(obs,mask,action,lp,reward,done)
        transitions.append(dict(observation=obs.tolist(),mask=mask.tolist(),action=action,reward=reward))
        obs,mask=nxt,nmask; reward_sum+=reward
    return dict(Cmax=env.feedback.Cmax,reward=reward_sum,valid=env.feedback.metrics['independent_validation'],
                assignments=env.assignments,schedule=env.feedback.schedule.to_dict(),
                prefixes=[dict(assigned_orders=p['assigned_orders'],schedule=p['schedule'],partial=p['partial']) for p in env.prefix_feedback],
                transitions=transitions, **({'factory_runs':env.feedback.factory_runs,
                    'prefix_factory_runs':[p['factories'] for p in env.prefix_feedback]} if include_events else {}))

def evaluate(policy,names,lowers):
    return {f'{name}/lower{lower}':episode(load_instance(ROOT/'instances'/(name+'.json')),lower,policy)
            for name in names for lower in lowers}

def train(seed,episodes=120):
    splits=freeze(); out=ROOT/f'seed_{seed}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'episodes.jsonl').exists(): raise ValueError('Use a fresh seed output directory')
    seed_everything(seed); hashes={str(k):sha256(p) for k,p in LOWERS.items()}
    config=dict(lr=.001,betas=[.9,.999],gamma=1.,eps_clip=.2,K_epochs=4,A_coeff=1.,vf_coeff=.5,
                entropy_coeff=.01,minibatch_size=64,advantage_mode='fixed_active_normalized')
    write(out/'config.json',dict(seed=seed,episodes=episodes,update_every=12,ppo=config))
    agent=PPO(parameters(),config,policy_class=FeedbackPolicy); save(out/'initial.json',agent.policy)
    initial_val=evaluate(agent.policy,splits['validation'],[51,52]); best=float(np.mean([r['Cmax'] for r in initial_val.values()]))
    write(out/'initial_validation.json',initial_val); save(out/'best.json',agent.policy)
    updates=[]; memory=FeedbackMemory()
    for ep in range(1,episodes+1):
        name=splits['train'][((ep-1)//2)%len(splits['train'])]; lower=[51,52][(ep-1)%2]
        result=episode(load_instance(ROOT/'instances'/(name+'.json')),lower,agent.policy_old,True,memory)
        with (out/'episodes.jsonl').open('a',encoding='utf-8') as stream: stream.write(json.dumps(dict(episode=ep,instance=name,lower=lower,**result),separators=(',',':'))+'\n')
        if ep%12==0 or ep==episodes:
            stats=agent.update(memory.padded()); memory=FeedbackMemory()
            validation=evaluate(agent.policy,splits['validation'],[51,52]); score=float(np.mean([r['Cmax'] for r in validation.values()]))
            stats.update(episode=ep,validation_mean=score,validation_Cmax={k:r['Cmax'] for k,r in validation.items()}); updates.append(stats)
            write(out/'updates.json',updates)
            if score<best: best=score; save(out/'best.json',agent.policy)
            print(seed,ep,score,flush=True)
    save(out/'final.json',agent.policy)
    all_names=sum(splits.values(),[])
    evaluation={phase:evaluate(load(out/(phase+'.json')),all_names,[51,52,53]) for phase in ['initial','best','final']}
    # Original U1 remains an independent regression fixture, not a training case.
    u1=load_instance('reports/P4_C03_U1/train/fixed_instance.json')
    write(out/'u1_regression.json',{str(lower):episode(u1,lower,agent.policy) for lower in [51,52,53]})
    write(out/'evaluation.json',evaluation)
    after={str(k):sha256(p) for k,p in LOWERS.items()}
    if hashes!=after: raise RuntimeError('Frozen lower changed')
    write(out/'summary.json',dict(seed=seed,episodes=episodes,lower_sha_before=hashes,lower_sha_after=after,
          best_validation_mean=best,evaluation_means={phase:{split:float(np.mean([r['Cmax'] for k,r in runs.items() if k.split('/')[0] in names]))
          for split,names in splits.items()} for phase,runs in evaluation.items()},
          all_valid=all(r['valid'] for runs in evaluation.values() for r in runs.values())))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--seed',type=int); parser.add_argument('--episodes',type=int,default=120); parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    if args.freeze: freeze()
    else: train(args.seed,args.episodes)
