"""One independently seeded job per method/seed, resumable at layer boundaries."""
from collections import Counter
import gzip
import json
import shutil
import time
import traceback
import torch
from upper.io import seed_everything
from .f2_data import (OUT, BUDGET, SEEDS, RL, M, I, S, prepare, bank, read,
                      write, ref, resolve, sha256)
from .f2_adapters import (create, network, load, system, local, counts, IPMemory,
                          FeedbackMemory, check_result)
from .common import execute_assignment, export_feedback
from .aligned_data import assignment


def folder(a,s):
    return OUT/'training'/a/str(s)


def save(a,agent,layer,p):
    torch.save(dict(method=a,layer=layer,weights=network(a,agent).state_dict()),p)
    return ref(p)


def pack(rows,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    with gzip.open(path,'wt',encoding='utf8',compresslevel=3) as stream:
        for r in rows:
            stream.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    return ref(path)


def compact(r):
    return dict(Cmax=r['Cmax'],assignment=r['schedule']['assignments']['order_to_factory'],
                factory_Cmax={f:v['Cmax'] for f,v in r['factory_runs'].items()},
                actions=r.get('allocation_decisions',[]))


def validate(a,layer,seed,agent,lower,lower_sha,point,valid):
    rows = []
    for key,inst in valid.items():
        if layer=='lower':
            r = export_feedback(execute_assignment(inst,assignment(inst,'round_robin'),
                                lambda x:local(a,agent,x)))
        else:
            r = system(a,agent,lower,inst,lower_sha=lower_sha)
        check_result(inst,r)
        rows.append(dict(instance=key,**compact(r),schedule=r['schedule']))
    path = OUT/'validation'/a/str(seed)/f'{layer}_{point}.jsonl.gz'
    return dict(point=point,mean=sum(r['Cmax'] for r in rows)/len(rows),
                scores=[r['Cmax'] for r in rows],records=pack(rows,path))


def train_layer(a,seed,layer,lower_ref=None):
    dest = folder(a,seed)/layer
    dest.mkdir(parents=True,exist_ok=True)
    receipt = dest/'complete.json'
    if receipt.exists():
        old = read(receipt)
        for key in ('best','initial','final','episodes','gradients'):
            resolve(old[key])
        if old['lower']!=lower_ref or old['protocol']!=sha256(OUT/'protocol.json'):
            raise ValueError('Different training inputs')
        return old
    upper = layer=='upper'
    pool = list(bank('train' if upper else 'local_train').items())
    valid = bank('validation')
    lower = load(a,'lower',lower_ref) if upper else None
    lower_sha = lower_ref['sha256'] if upper else None
    seed_everything(seed)
    agent = create(a,layer)
    initial = save(a,agent,layer,dest/'initial.pt')
    logs,curve,updates = [],[],[]
    totals = Counter()
    best = None
    def measure(point):
        nonlocal best
        t = time.perf_counter()
        row = validate(a,layer,seed,agent,lower,lower_sha,point,valid)
        row['accepted'] = best is None or row['mean']<best['mean']
        if row['accepted']:
            save(a,agent,layer,dest/'best.pt')
            best = row
        row['seconds'] = time.perf_counter()-t
        curve.append(row)
        write(dest/'progress.json',curve)
        print(a,seed,layer,point,round(row['mean'],3),flush=True)
    measure(0)
    limit = BUDGET['episodes' if upper else 'physical']
    interval = BUDGET['validate_upper' if upper else 'validate_local']
    cadence = BUDGET['update_upper_ppo' if upper else 'update_local_ppo']
    ppo = a in (I,M)
    buffer_cls = FeedbackMemory if upper else IPMemory
    mem = buffer_cls() if ppo else None
    point = 0
    while point<limit:
        key,inst = pool[len(logs)%len(pool)]
        eps = max(.08,1-.92*point/(limit*.8))
        t = time.perf_counter()
        if upper:
            r = system(a,agent,lower,inst,True,mem,eps,lower_sha)
            row = compact(r)
            ops = r['counts']
        else:
            r = local(a,agent,inst,True,mem,eps)
            ops = dict(counts(r['decisions']))
            row = dict(Cmax=r['_env'].now,actions=[x['action'] for x in r['decisions']])
        totals.update(ops)
        old = point
        point = len(logs)+1 if upper else totals['physical']
        if ppo and (old//cadence<point//cadence or point>=limit):
            u = agent.update(mem.padded())
            updates.append(dict(point=point,**{k:v for k,v in u.items()
                                    if k not in ('return_values','fixed_advantages')}))
            mem = buffer_cls()
        logs.append(dict(instance=key,point=point,episode=len(logs)+1,counts=ops,**row,
                         updates=len(updates if ppo else agent.updates),seconds=time.perf_counter()-t))
        if old//interval<point//interval or point>=limit:
            measure(point)
    if not ppo:
        updates = agent.updates
    if upper:
        resolve(lower_ref)
    final = save(a,agent,layer,dest/'final.pt')
    best_file = ref(dest/'best.pt')
    best_agent = load(a,layer,best_file)
    if not updates or len({r['instance'] for r in logs})!=len(pool):
        raise ValueError('Insufficient coverage or missing gradients')
    if not any(u.get('actor_delta',u.get('parameter_delta_l1',u.get('grad',0)))>0 for u in updates):
        raise ValueError('No gradient update')
    if not any(not torch.equal(t,network(a,agent).state_dict()[k]) for k,t in
               torch.load(resolve(initial),weights_only=True)['weights'].items()):
        raise ValueError('No change to model')
    data = dict(method=a,seed=seed,layer=layer,initial=initial,final=final,best=best_file,
                best_point=best['point'],best_score=best['mean'],validation=curve,counts=dict(totals),
                n_episodes=len(logs),coverage=len(pool),updates=len(updates),lower=lower_ref,
                optimizer_steps=sum(u.get('optimizer_steps',1) for u in updates),
                protocol=sha256(OUT/'protocol.json'),train_seconds=sum(r['seconds'] for r in logs),
                validation_seconds=sum(r['seconds'] for r in curve),
                episodes=pack(logs,dest/'episodes.jsonl.gz'),gradients=pack(updates,dest/'updates.jsonl.gz'))
    write(receipt,data)
    return data


def job(pair):
    a,seed = pair
    dest = folder(a,seed)
    receipt = dest/'receipt.json'
    if receipt.exists():
        return ref(receipt)
    try:
        seed_everything(seed)
        started = time.perf_counter()
        if a==M:
            frozen = next(x for x in prepare()['b0'] if x['seed']==seed)
            lower = dict(best=frozen,train_seconds=0,validation_seconds=0,frozen=True)
        else:
            lower = train_layer(a,seed,'lower')
        upper = train_layer(a,seed,'upper',lower['best'])
        write(receipt,dict(algorithm=a,seed=seed,lower=lower,upper=upper,
                           wall_seconds=time.perf_counter()-started))
        return ref(receipt)
    except Exception:
        write(dest/'attempt_error.json',dict(trace=traceback.format_exc().replace(str(OUT.parents[1]),'.')))
        raise


def train_all(workers=8):
    from concurrent.futures import ProcessPoolExecutor
    prepare()
    jobs = [(a,s) for a in (S,'D3QN',I,'DQN',M) for s in SEEDS]
    pending = [j for j in jobs if not (folder(*j)/'receipt.json').exists()]
    if pending:
        if (OUT/'selection.json').exists():
            raise PermissionError('Sealed run')
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(job,pending))
    return len(jobs)
