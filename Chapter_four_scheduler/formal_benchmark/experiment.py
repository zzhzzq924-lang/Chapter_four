"""Frozen F0 protocol; actual lower-then-upper D3QN and independent DE runs."""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import platform
import random
import time
import numpy as np
import torch
from model import FactoryAssignment,generate_instance,save_instance,load_instance,feasible_factories_by_order
from allocation.coordinator import project_factory
from upper.env import FEATURE_NAMES
from formal_benchmark.algorithms.d3qn import Agent,run_lower,run_upper
from formal_benchmark.decoders.d3qn_env import LOWER_FEATURES,UPPER_EXTRA
from formal_benchmark.common import execute_assignment,export_feedback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/P4_C04_F0_RP1'
SEEDS=(20261811,20261812)


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def append(path,value):
    with gzip.open(path,'at',encoding='utf-8') as f:
        f.write(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if (OUT/'protocol.json').exists():
        protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
        for row in protocol['instances']:
            if load_instance(OUT/row['path']).digest!=row['digest']: raise ValueError('Frozen instance changed')
        return protocol
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    profiles=[dict(workers=1,robots=2,stations=2,duration_multiplier=1),
              dict(workers=2,robots=1,stations=2,duration_multiplier=2)]
    for split,offset in [('train',20261800),('validation',20261900),('test',20262000)]:
        for group,(orders,stages,topology) in enumerate([(4,3,'chain'),(5,4,'fork_join'),(6,5,'fork_join')],1):
            config=dict(factories=profiles,orders=orders,stages_per_order=stages,topology=topology,
                        mode_weights={'H':1,'R':1,'H/R':1,'H&R':1+int(group==3)},
                        duration_range=[2,12],release_time=3,conflict_probability=.5,qualification_probability=.8)
            i=replace(generate_instance(config,offset+group),id=f'f0_{split}_{group}')
            # Include staggered order releases, without changing the generator rules.
            # Explicit deterministic post-generation recipe is preserved in protocol.
            i=replace(i,orders=tuple(replace(o,release_time=n%3) for n,o in enumerate(i.orders)))
            cap=max(sum(q.factory_id==f.id for q in i.alternatives) for f in i.factories)+1
            if cap>256: raise ValueError('Configured lower capacity too small; freeze a new protocol')
            rel=f'instances/{split}_{group}.json';save_instance(i,OUT/rel)
            rows.append(dict(split=split,group=group,path=rel,digest=i.digest,seed=offset+group,config=config,
                             order_release_recipe='order index modulo 3 after B generator; all original alternative times unchanged'))
    protocol=dict(version='p4-c04-f0-rp1-1',base_commit='e1f7b75fda1e72b6e77190476f07a5be64589542',
                  seeds=SEEDS,instances=rows,lower_episodes=300,upper_episodes=240,
                  lower_capacity=256,upper_capacity=3,validation_every=30,
                  selection='strict validation mean Cmax decrease; earliest tie including initial; no test selection',
                  lower_validation='round-robin legal allocations on validation instances; mean active factory Cmax',
                  upper_validation='complete real global Cmax under frozen selected lower',
                  epsilon='linear 1.0 to 0.08 over first 80% episodes, then 0.08',
                  q_config=dict(lr=.0003,hidden=64,buffer_size=2048,batch_size=32,target_update=100,n_step=3,gamma=1),
                  lower_reward='-(event next_time - event time)/Tref; exact undiscounted return=-real Cmax/Tref',
                  upper_reward='terminal -real global Cmax/Tref; zero otherwise',
                  de=dict(population=24,generations=20,strategy='best1bin',mutation=[.5,1.],recombination=.7,
                          initialization='seeded uniform',polish=False,evaluation_budget=504),
                  scope='adaptation and small-scale optimization check, not matched-compute formal superiority experiment')
    write(OUT/'protocol.json',protocol)
    return protocol


def instances(protocol,split): return [load_instance(OUT/r['path']) for r in protocol['instances'] if r['split']==split]


def round_robin(instance):
    feasible=feasible_factories_by_order(instance)
    return FactoryAssignment(tuple((o.id,feasible[o.id][n%len(feasible[o.id])]) for n,o in enumerate(instance.orders)))


def lower_validation(data,agent,path,episode):
    scores=[]
    for i in data:
        feedback=execute_assignment(i,round_robin(i),lambda p:run_lower(p,agent))
        scores.extend(r['Cmax'] for r in feedback.factory_runs.values() if not r['idle'])
        append(path,dict(episode=episode,instance=i.id,result=export_feedback(feedback)))
    return float(np.mean(scores))


def upper_validation(data,upper,lower,path,episode):
    scores=[]
    for i in data:
        result=run_upper(i,upper,lower);scores.append(result['Cmax'])
        append(path,dict(episode=episode,instance=i.id,result=result))
    return float(np.mean(scores))


def local_export(result,instance):
    from dataclasses import asdict
    env=result.pop('_env')
    return dict(**result,Cmax=env.now,valid=True,schedule=env.get_schedule().to_dict(),
                events=[asdict(e) for e in env.get_trace()],occupations=[asdict(o) for o in env.get_resource_occupations()],
                projected_digest=instance.digest)


def train(seed,smoke=False):
    protocol=freeze();torch.set_num_threads(1)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);torch.use_deterministic_algorithms(True)
    dest=OUT/(f'smoke_{seed}' if smoke else f'd3qn_seed_{seed}')
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir(parents=True)
    train_data=instances(protocol,'train');val_data=instances(protocol,'validation')
    q={k:v for k,v in protocol['q_config'].items() if k!='gamma'}
    lower=Agent(len(LOWER_FEATURES),protocol['lower_capacity'],**q)
    lower.save(dest/'lower_initial.pt');lower_initial=lower.fingerprint()
    best=lower_validation(val_data,lower,dest/'lower_validation.jsonl.gz',0)
    lower.save(dest/'lower_best.pt');updates=[dict(episode=0,validation_Cmax=best,accepted=True)]
    rounds=3 if smoke else protocol['lower_episodes'];rng=random.Random(seed)
    started=time.perf_counter();counts=0
    for ep in range(1,rounds+1):
        i=train_data[(ep-1)%len(train_data)];feasible=feasible_factories_by_order(i)
        assignment=FactoryAssignment(tuple((o.id,rng.choice(feasible[o.id])) for o in i.orders))
        active=sorted(set(dict(assignment.order_to_factory).values()));factory=rng.choice(active)
        projected=project_factory(i,assignment,factory)
        epsilon=max(.08,1-.92*(ep-1)/max(1,.8*rounds))
        result=local_export(run_lower(projected,lower,train=True,epsilon=epsilon),projected)
        counts+=1
        append(dest/'lower_training.jsonl.gz',dict(episode=ep,instance=i.id,factory=factory,
               assignment=assignment.order_to_factory,epsilon=epsilon,result=result,updates=len(lower.updates)))
        if ep%protocol['validation_every']==0 or ep==rounds:
            value=lower_validation(val_data,lower,dest/'lower_validation.jsonl.gz',ep);accepted=value<best
            if accepted: best=value;lower.save(dest/'lower_best.pt')
            updates.append(dict(episode=ep,validation_Cmax=value,accepted=accepted))
            print(f'seed {seed} lower {ep}/{rounds} val={value:.2f} best={best:.2f}',flush=True)
    lower.save(dest/'lower_final.pt');lower_time=time.perf_counter()-started
    lower_audit=dict(initial_fingerprint=lower_initial,final_fingerprint=lower.fingerprint(),updates=lower.updates,
                     validation=updates,seconds=lower_time,episodes=counts)
    write(dest/'lower_audit.json',lower_audit)
    lower=Agent.load(dest/'lower_best.pt');frozen=lower.fingerprint();frozen_sha=sha(dest/'lower_best.pt')
    upper=Agent(len(FEATURE_NAMES)+len(UPPER_EXTRA),protocol['upper_capacity'],**q)
    upper.save(dest/'upper_initial.pt');upper_initial=upper.fingerprint()
    best=upper_validation(val_data,upper,lower,dest/'upper_validation.jsonl.gz',0)
    upper.save(dest/'upper_best.pt');updates=[dict(episode=0,validation_Cmax=best,accepted=True)]
    rounds=3 if smoke else protocol['upper_episodes'];started=time.perf_counter()
    for ep in range(1,rounds+1):
        i=train_data[(ep-1)%len(train_data)];epsilon=max(.08,1-.92*(ep-1)/max(1,.8*rounds))
        result=run_upper(i,upper,lower,train=True,epsilon=epsilon)
        append(dest/'upper_training.jsonl.gz',dict(episode=ep,instance=i.id,epsilon=epsilon,result=result,updates=len(upper.updates)))
        if ep%protocol['validation_every']==0 or ep==rounds:
            value=upper_validation(val_data,upper,lower,dest/'upper_validation.jsonl.gz',ep);accepted=value<best
            if accepted: best=value;upper.save(dest/'upper_best.pt')
            updates.append(dict(episode=ep,validation_Cmax=value,accepted=accepted))
            print(f'seed {seed} upper {ep}/{rounds} val={value:.2f} best={best:.2f}',flush=True)
        if lower.fingerprint()!=frozen: raise RuntimeError('Frozen lower network changed')
    upper.save(dest/'upper_final.pt')
    if sha(dest/'lower_best.pt')!=frozen_sha: raise RuntimeError('Frozen lower checkpoint file changed')
    write(dest/'upper_audit.json',dict(initial_fingerprint=upper_initial,final_fingerprint=upper.fingerprint(),
              updates=upper.updates,validation=updates,seconds=time.perf_counter()-started,episodes=rounds,
              lower_sha_before=frozen_sha,lower_sha_after=sha(dest/'lower_best.pt'),lower_network_frozen=True))
    # Smoke never scores test data. Formal runs score only after both selections.
    if not smoke: evaluate(seed)


def evaluate(seed):
    protocol=freeze();dest=OUT/f'd3qn_seed_{seed}'
    if (dest/'evaluation.jsonl.gz').exists(): raise FileExistsError('Evaluation already archived')
    started=time.perf_counter();results=[]
    pairs=[('initial','upper_initial.pt','lower_initial.pt'),('lower_trained','upper_initial.pt','lower_best.pt'),
           ('best','upper_best.pt','lower_best.pt'),('final','upper_final.pt','lower_best.pt')]
    for name,u,l in pairs:
        upper,lower=Agent.load(dest/u),Agent.load(dest/l)
        for split in ('train','validation','test'):
            for i in instances(protocol,split):
                t=time.perf_counter();r=run_upper(i,upper,lower)
                repeat=run_upper(i,Agent.load(dest/u),Agent.load(dest/l))
                if r!=repeat: raise RuntimeError('Saved/loaded deterministic inference differs')
                row=dict(arm=name,split=split,instance=i.id,Cmax=r['Cmax'],valid=True,seconds=time.perf_counter()-t,result=r)
                append(dest/'evaluation.jsonl.gz',row);results.append({k:v for k,v in row.items() if k!='result'})
    write(dest/'evaluation_summary.json',dict(rows=results,seconds=time.perf_counter()-started,repeat_inference_identical=True))


def de_run(seed,smoke=False):
    from formal_benchmark.algorithms.de import search
    protocol=freeze();dest=OUT/(f'de_smoke_{seed}' if smoke else f'de_seed_{seed}')
    if dest.exists(): raise FileExistsError(dest)
    dest.mkdir(parents=True)
    rows=[]
    for i in instances(protocol,'train' if smoke else 'test')[:1 if smoke else 3]:
        log=dest/(i.id+'_evaluations.jsonl.gz')
        r=search(i,seed,population=5 if smoke else protocol['de']['population'],
                 generations=1 if smoke else protocol['de']['generations'],on_evaluation=lambda row:append(log,row))
        write(dest/(i.id+'_result.json'),r)
        rows.append(dict(instance=i.id,Cmax=r['result']['Cmax'],initial_best=r['initial_best'],seconds=r['elapsed'],nfev=r['nfev']))
        print('DE',seed,rows[-1],flush=True)
    write(dest/'summary.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--algorithm',choices=['d3qn','de'])
    p.add_argument('--seed',type=int,default=SEEDS[0]);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.freeze: freeze()
    elif a.algorithm=='de': de_run(a.seed,a.smoke)
    elif a.algorithm=='d3qn': train(a.seed,a.smoke)
    else: p.error('--freeze or --algorithm required')
