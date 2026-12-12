"""GA teacher generation and supervised warm starts for F3."""
from pathlib import Path
import json,time,copy
import numpy as np, torch
from torch.nn import functional as F
from formal_benchmark.algorithms.ga import search
from formal_benchmark.f2_data import BUDGET
from formal_benchmark.f2_adapters import check_result
from formal_benchmark.common import execute_assignment
from .f3_data import OUT,bank,write,resolve3,SEEDS
from .f3_adapters import lower,system
from .f2_data import M
from lower.f3_release_policy import ReleaseMAPPO,ReleaseMemory,parameters as lp
from upper.f3_trial_policy import F3UpperPPO,F3UpperMemory,parameters as up
from lower.f3_release_env import ReleaseStationEnv
from lower.quality import QualityPolicy
from lower.quality_io import load_policy,mapping
from formal_benchmark.f2_data import BUDGET as F2B

def teacher_dir(): return OUT/'teacher'

def build_teacher():
    d=teacher_dir(); d.mkdir(parents=True,exist_ok=True)
    manifest=[]; start=time.perf_counter()
    for i,(key,inst) in enumerate(bank('local_train').items()):
        p=d/(key+'.json')
        if p.exists(): manifest.append(json.loads(p.read_text(encoding='utf8'))); continue
        raw=search(inst,20268700+i,population=24,generations=5)
        r=raw['result']; check_result(inst,r)
        x=dict(instance=key,Cmax=r['Cmax'],schedule=r['schedule'],factory_runs=r['factory_runs'],
               keys=r['keys'],evaluations=len(raw['history']),seconds=raw['elapsed'])
        write(p,x);manifest.append(x)
    write(d/'manifest.json',dict(instances=len(manifest),evaluations=sum(x['evaluations'] for x in manifest),
                                seconds=time.perf_counter()-start,files=[x['instance'] for x in manifest]))
    return manifest

def expert_samples(inst,teacher):
    env=ReleaseStationEnv(inst); env.reset(); samples=[];selected={}
    for v in teacher['factory_runs'].values():
        selected.update(v.get('selected_alternatives',{}))
    started=set()
    guard=0
    while not env.terminated and guard<40:
        guard+=1;local,central,mask=env.observe();label=0
        for j,q in enumerate(env.candidates[env.agent_id],1):
            if mask[j] and q.id in selected.values() and q.id not in started:
                # choose the first selected alternative that is currently legal
                label=j;break
        if label==0:
            legal=np.flatnonzero(mask)
            if len(legal)>1:
                label=int(legal[1])
        if label:
            started.add(env.candidates[env.agent_id][label-1].id)
        samples.append((local,central,mask,label))
        _,done,_=env.step(label)
        if done:break
    if not env.terminated:
        return []
    return samples

def load_old_b0(seed):
    from .f2_data import prepare,resolve
    row=next(x for x in prepare()['b0'] if x['seed']==seed)
    env=ReleaseStationEnv(next(iter(bank('local_train').values())))
    old=load_policy(resolve(row),__import__('lower.quality',fromlist=['QualityStationEnv']).QualityStationEnv(next(iter(bank('local_train').values()))))
    return old

def lower_pretrain(seed,epochs=8):
    d=OUT/'pretrain'/'lower'/str(seed); d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists(): return json.loads((d/'complete.json').read_text(encoding='utf8'))
    torch.manual_seed(seed); agent=ReleaseMAPPO(lp(),F2B['lower_ppo'])
    # Warm start B0 actor/critic by semantic matching.
    from lower.f3_release_policy import warm_start
    warm_start(load_old_b0(seed),agent.policy)
    torch.manual_seed(seed)
    samples=[]
    teachers={x['instance']:x for x in build_teacher()}
    for key,inst in list(bank('local_train').items())[:2]:
        samples.extend(expert_samples(inst,teachers[key]))
    opt=torch.optim.Adam(agent.policy.parameters(),lr=3e-4)
    hist=[]
    for epoch in range(1,epochs+1):
        torch.manual_seed(seed+epoch)
        np.random.shuffle(samples); losses=[]
        for local,central,mask,label in samples:
            if not mask.any():continue
            obs=torch.as_tensor(local,dtype=torch.float32).unsqueeze(0)
            mm=torch.as_tensor(mask,dtype=torch.bool).unsqueeze(0)
            dist=agent.policy.distribution(obs,mm)
            loss=F.nll_loss(dist.logits,label) if False else -dist.log_prob(torch.tensor([label])).mean()
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
        hist.append(dict(epoch=epoch,loss=float(np.mean(losses)),samples=len(samples)))
        if epoch in (4,8): torch.save(agent.policy.state_dict(),d/f'epoch_{epoch}.pt')
    torch.save(agent.policy.state_dict(),d/'pretrain_best.pt')
    write(d/'complete.json',dict(seed=seed,samples=len(samples),epochs=epochs,history=hist,
                                warm_start=True,feature_version=agent.policy.feature_version if hasattr(agent.policy,'feature_version') else 'f3'))
    return json.loads((d/'complete.json').read_text(encoding='utf8'))

def upper_pretrain(seed,lower_agent):
    d=OUT/'pretrain'/'upper'/str(seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists():return json.loads((d/'complete.json').read_text(encoding='utf8'))
    torch.manual_seed(seed); agent=F3UpperPPO(up(),F2B['upper_ppo']); samples=[]
    from .f3_adapters import make_env
    for key,inst in list(bank('train').items())[:2]:
        env=make_env(inst,lower_agent);env.reset();ob=env.observe()
        while not env.terminated:
            mask=ob['mask']; vals=ob['obs'][:,31]
            target=int(np.where(mask,vals,np.inf).argmin())
            samples.append((ob['obs'],mask,target))
            nxt,_,done=env.step(target);ob=nxt
            if done:break
    opt=torch.optim.Adam(agent.policy.parameters(),lr=3e-4);hist=[]
    for epoch in range(1,9):
        losses=[]
        for obs,mask,target in samples:
            x=torch.as_tensor(obs,dtype=torch.float32).unsqueeze(0);m=torch.as_tensor(mask).unsqueeze(0)
            dist=agent.policy.distribution(x,m);loss=-dist.log_prob(torch.tensor([target])).mean()
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
        hist.append(dict(epoch=epoch,loss=float(np.mean(losses)),samples=len(samples)))
    torch.save(agent.policy.state_dict(),d/'pretrain_best.pt')
    write(d/'complete.json',dict(seed=seed,epochs=8,samples=len(samples),history=hist))
    return json.loads((d/'complete.json').read_text(encoding='utf8'))
