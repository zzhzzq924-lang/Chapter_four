"""F3 supervised warm start followed by real lower and upper PPO training."""
from pathlib import Path
import json,time,torch,numpy as np
from collections import Counter
from upper.io import seed_everything
from formal_benchmark.f2_adapters import counts as old_counts
from formal_benchmark.common import execute_assignment,export_feedback
from formal_benchmark.aligned_data import assignment
from .f3_data import OUT,SEEDS,bank,write,BUDGET
from formal_benchmark.f2_data import BUDGET as F2B
from .f3_pretrain import lower_pretrain,upper_pretrain
from .f3_adapters import lower,system,make_env
from lower.f3_release_policy import ReleaseMAPPO,ReleaseMemory,parameters as lp,FEATURE_VERSION
from upper.f3_trial_policy import F3UpperPPO,F3UpperMemory,parameters as up

def save_agent(agent,path,kind):
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(kind=kind,feature_version=getattr(agent.policy,'feature_version',FEATURE_VERSION),weights=agent.policy.state_dict()),path)
    return path

def load_lower(path):
    x=torch.load(path,map_location='cpu',weights_only=True)
    if x.get('feature_version') != FEATURE_VERSION:
        raise ValueError(f'F3 checkpoint feature version mismatch: {x.get("feature_version")} != {FEATURE_VERSION}')
    a=ReleaseMAPPO(lp(),F2B['lower_ppo']);a.policy.load_state_dict(x['weights']);a.policy_old.load_state_dict(x['weights']);a.policy.eval();a.policy_old.eval();return a

def load_upper(path):
    x=torch.load(path,map_location='cpu',weights_only=True);a=F3UpperPPO(up(),F2B['upper_ppo']);a.policy.load_state_dict(x['weights']);a.policy_old.load_state_dict(x['weights']);a.policy.eval();a.policy_old.eval();return a

def validate_lower(agent):
    vals=[]
    for inst in bank('validation').values():
        ass=assignment(inst,'round_robin')
        fb=execute_assignment(inst,ass,lambda x:lower(agent,x))
        vals.append(fb.Cmax)
    return vals

def train_lower(seed):
    d=OUT/'training'/'lower'/str(seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists():return json.loads((d/'complete.json').read_text(encoding='utf8'))
    seed_everything(seed); pre=lower_pretrain(seed)
    a=ReleaseMAPPO(lp(),F2B['lower_ppo'])
    a.policy.load_state_dict(torch.load(OUT/'pretrain'/'lower'/str(seed)/'pretrain_best.pt',weights_only=True))
    a.policy_old.load_state_dict(a.policy.state_dict())
    save_agent(a,d/'initial.pt','lower')
    best_score=float('inf');best_point=0;validation=[];updates=[];memory=ReleaseMemory();totals=Counter();logs=[]
    pool=list(bank('local_train').items());point=0;start=time.perf_counter();episode=0
    while point<BUDGET['lower_physical']:
        key,inst=pool[episode%len(pool)];episode+=1
        r=lower(a,inst,True,memory);ops=old_counts(r['decisions']);totals.update(ops);point=totals['physical']
        logs.append(dict(instance=key,episode=episode,point=point,Cmax=r['_env'].now,counts=dict(ops)))
        if point//200 > (point-ops['physical'])//200 or point>=BUDGET['lower_physical']:
            if memory.rewards and memory.is_terminals and memory.is_terminals[-1]:
                u=a.update(memory.padded());updates.append(dict(point=point,**{k:v for k,v in u.items() if k not in ('return_values','fixed_advantages')}));memory=ReleaseMemory()
        if point//BUDGET['lower_validate'] > (point-ops['physical'])//BUDGET['lower_validate'] or point>=BUDGET['lower_physical']:
            scores=validate_lower(a);mean=float(np.mean(scores));row=dict(point=point,scores=scores,mean=mean)
            validation.append(row)
            if mean<best_score:
                best_score=mean;best_point=point;save_agent(a,d/'best.pt','lower')
    save_agent(a,d/'final.pt','lower')
    if not (d/'best.pt').exists():save_agent(a,d/'best.pt','lower')
    data=dict(seed=seed,pretrain=pre,point=point,episodes=episode,coverage=len({x['instance'] for x in logs}),
              counts=dict(totals),updates=updates,validation=validation,best_point=best_point,best_score=best_score,
              train_seconds=time.perf_counter()-start,logs=logs)
    write(d/'complete.json',data);return data

def train_upper(seed,lower_path):
    d=OUT/'training'/'upper'/str(seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists():return json.loads((d/'complete.json').read_text(encoding='utf8'))
    seed_everything(seed);lower_agent=load_lower(lower_path);pre=upper_pretrain(seed,lower_agent)
    a=F3UpperPPO(up(),F2B['upper_ppo'])
    a.policy.load_state_dict(torch.load(OUT/'pretrain'/'upper'/str(seed)/'pretrain_best.pt',weights_only=True));a.policy_old.load_state_dict(a.policy.state_dict())
    save_agent(a,d/'initial.pt','upper');best=float('inf');best_point=0;memory=F3UpperMemory();updates=[];validation=[];logs=[];start=time.perf_counter()
    pool=list(bank('train').items())
    for ep in range(1,BUDGET['upper_episodes']+1):
        key,inst=pool[(ep-1)%len(pool)]
        r=system(a,lower_agent,inst,True,memory);logs.append(dict(episode=ep,instance=key,Cmax=r['Cmax']))
        if ep%12==0:
            u=a.update(memory.padded());updates.append(dict(episode=ep,**{k:v for k,v in u.items() if k not in ('return_values','fixed_advantages')}));memory=F3UpperMemory()
        if ep%60==0 or ep==BUDGET['upper_episodes']:
            scores=[]
            for vi in bank('validation').values():scores.append(system(a,lower_agent,vi)['Cmax'])
            mean=float(np.mean(scores));row=dict(point=ep,scores=scores,mean=mean);validation.append(row)
            if mean<best:best=mean;best_point=ep;save_agent(a,d/'best.pt','upper')
    save_agent(a,d/'final.pt','upper')
    if not (d/'best.pt').exists():save_agent(a,d/'best.pt','upper')
    data=dict(seed=seed,lower_path=str(lower_path.relative_to(OUT)),pretrain=pre,episodes=len(logs),updates=updates,
              validation=validation,best_point=best_point,best_score=best,train_seconds=time.perf_counter()-start,logs=logs)
    write(d/'complete.json',data);return data

def run_all():
    out=[]
    for s in SEEDS:
        lo=train_lower(s); up=train_upper(s,OUT/'training'/'lower'/str(s)/'best.pt');out.append(dict(seed=s,lower=lo,upper=up))
    write(OUT/'training_summary.json',out);return out
