"""Seal all validation choices before any holdout execution. Atomic per-case resume."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import time
import traceback
import torch
from upper.io import seed_everything
from .f2_data import (OUT, ROOT, SEEDS, ALGORITHMS, RL, M, I, S, BUDGET, prepare, read,
                      write, bank, selection, test_bank, sha256, ref, resolve)
from .f2_train import folder, pack
from .f2_adapters import system, load, check_result, counts
from .unified import jsonl
from .algorithms import ga, de

TEST = OUT/'test'


def checked_choice(data,upper):
    points = data['validation']
    expected = BUDGET['episodes' if upper else 'physical']
    if len(points)!=5 or points[0]['point']!=0 or points[-1]['point']<expected:
        raise ValueError('Missing periodic checkpoint')
    if upper and (data['n_episodes']!=240 or data['coverage']!=12):
        raise ValueError('Upper training incomplete')
    if not upper and (data['counts']['physical']<6000 or data['coverage']!=58):
        raise ValueError('Lower training incomplete')
    for row in points:
        actual = list(jsonl(resolve(row['records'])))
        if len(actual)!=6 or row['scores']!=[x['Cmax'] for x in actual] or sum(row['scores'])/6!=row['mean']:
            raise ValueError('Validation rows inconsistent')
    best = min(points,key=lambda x:x['mean'])
    if best['point']!=data['best_point'] or best['mean']!=data['best_score']:
        raise ValueError('Validation choice inconsistent')
    for key in ('initial','best','final','episodes','gradients'):
        resolve(data[key])
    return best


def confirm(pair):
    a,seed = pair
    seed_everything(seed)
    p = folder(a,seed)/'receipt.json'
    r = read(p)
    if (a,seed)!=(r['algorithm'],r['seed']) or r['upper']['lower']!=r['lower']['best']:
        raise ValueError('Training pair mismatch')
    if a!=M:
        checked_choice(r['lower'],False)
    elif r['lower']['best']!=next(x for x in prepare()['b0'] if x['seed']==seed):
        raise ValueError('Unexpected B0')
    best = checked_choice(r['upper'],True)
    lo,up = r['lower']['best'],r['upper']['best']
    lower,upper = load(a,'lower',lo),load(a,'upper',up)
    replay = []
    start = time.perf_counter()
    valid = bank('validation')
    for entry in jsonl(resolve(best['records'])):
        result = system(a,upper,lower,valid[entry['instance']],lower_sha=lo['sha256'])
        if result['schedule']!=entry['schedule'] and not _equal(result['schedule'],entry['schedule']):
            raise ValueError('Reloaded schedule differs from best validation')
        if result['allocation_decisions']!=entry['actions']:
            raise ValueError('Reloaded decisions differ from validation')
        replay.append(result['Cmax'])
    if replay!=best['scores']:
        raise ValueError('Replay mismatch')
    return dict(algorithm=a,seed=seed,lower=lo,upper=up,receipt=ref(p),
                selected_episode=best['point'],validation=replay,replay_seconds=time.perf_counter()-start)


def _equal(x,y):
    import json
    return json.loads(json.dumps(x))==y


def freeze_selection(workers=8):
    prepare()
    if not (OUT/'selection.json').exists():
        pairs = list(product(RL,SEEDS))
        if not all((folder(*key)/'receipt.json').exists() for key in pairs):
            raise PermissionError('All 15 training jobs required')
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(confirm,pairs))
        write(OUT/'selection.json',dict(protocol=sha256(OUT/'protocol.json'),rows=rows,budget=BUDGET))
    return len(selection())


def search(a,inst,seed,population=24,generations=20):
    fn = ga.search if a=='GA' else de.search
    raw = fn(inst,seed,population=population,generations=generations)
    # GA logs its final confirmation via evaluate, DE decodes result.x separately.
    history = raw['history'][:-1] if a=='GA' else raw['history']
    r = raw['result']
    if len(history)!=population*(1+generations) or min(x['Cmax'] for x in history)!=r['Cmax']:
        raise RuntimeError('Search budget or confirmation mismatch')
    check_result(inst,r)
    stats = Counter()
    for run in r['factory_runs'].values():
        stats.update(counts_search(run['decisions']))
    return dict(**r,counts=dict(stats),history=history,generations=raw['generations'],
                search_seconds=raw['elapsed'],search_evaluations=len(history),confirmations=1,
                logged_nfev=raw['nfev'],stop=raw.get('message','generation budget'))


def counts_search(moves):
    n = sum(d['kind']=='START' for d in moves)
    return Counter(START=n,WAIT=len(moves)-n,physical=len(moves),micro=len(moves),PASS=0)


def case_path(a,seed,key):
    return TEST/'cases'/a/str(seed)/(key+'.jsonl.gz')


def check_case(r,inst,a,seed,pairs,seal):
    if (r['algorithm'],r['seed'],r['instance'],r['seal'])!=(a,seed,inst.id,seal):
        raise ValueError('Case identity mismatch')
    if a in RL:
        pair = pairs[a,seed]
        if any(r[k+'_sha']!=pair[k]['sha256'] for k in ('upper','lower')):
            raise ValueError('Test used wrong model')
        actions = r['allocation_decisions']
        if [(d['order'],d['factory']) for d in actions]!=[tuple(x) for x in r['schedule']['assignments']['order_to_factory']]:
            raise ValueError('Assignment did not come from model')
        if len(actions)!=len(inst.orders) or not all(d['mask'][d['action']] and
                inst.factories[d['action']].id==d['factory'] and d['lower_sha']==r['lower_sha']
                and d['method']==a for d in actions):
            raise ValueError('Illegal or untraceable upper action')
        for run in r['factory_runs'].values():
            if not run['idle'] and (run['lower_policy']!=a or run['lower_sha']!=r['lower_sha']):
                raise ValueError('Wrong local policy')
    elif len(r['history'])!=504 or r['confirmations']!=1:
        raise ValueError('Search incomplete')
    if not r['valid'] or check_result(inst,r)!=max(x['end'] for x in r['schedule']['records']):
        raise ValueError('Real global Cmax mismatch')


def init_worker():
    global PAIRS, HOLDOUT, SEAL, MODELS
    torch.set_num_threads(1)
    PAIRS = selection()
    HOLDOUT = test_bank()
    SEAL = sha256(OUT/'selection.json')
    MODELS = {}


def evaluate_one(key):
    a,seed,iid = key
    p = case_path(*key)
    inst = HOLDOUT[iid]
    if p.exists():
        check_case(next(jsonl(p)),inst,a,seed,PAIRS,SEAL)
        return
    try:
        seed_everything(seed)
        if a in RL:
            pair = PAIRS[a,seed]
            if (a,seed) not in MODELS:
                MODELS[a,seed] = tuple(load(a,k,pair[k]) for k in ('upper','lower'))
            upper,lower = MODELS[a,seed]
            start = time.perf_counter()
            r = system(a,upper,lower,inst,lower_sha=pair['lower']['sha256'])
            r['inference_seconds'] = time.perf_counter()-start
            r.pop('prefixes')  # prefix schedules already checked. Keep actions and factory summaries.
            r.update(upper_sha=pair['upper']['sha256'],lower_sha=pair['lower']['sha256'])
        else:
            r = search(a,inst,seed,BUDGET['population'],BUDGET['generations'])
        r.update(algorithm=a,seed=seed,instance=iid,seal=SEAL)
        check_case(r,inst,a,seed,PAIRS,SEAL)
        tmp = p.with_suffix('.part')
        pack([r],tmp)
        tmp.replace(p)
    except Exception:
        write(TEST/'failures'/f'{a}_{seed}_{iid}_{time.time_ns()}.json',
              dict(key=key,error=traceback.format_exc().replace(str(ROOT),'.')))
        raise


def verified():
    pairs = selection()
    holdout = test_bank()
    seal = sha256(OUT/'selection.json')
    keys = list(product(ALGORITHMS,SEEDS,holdout))
    for key in keys:
        records = list(jsonl(case_path(*key)))
        if len(records)!=1:
            raise ValueError('Case duplicated')
        r = records[0]
        check_case(r,holdout[key[2]],key[0],key[1],pairs,seal)
        yield r


def evaluate_all(workers=8):
    start = time.perf_counter()
    holdout = test_bank()
    keys = list(product(ALGORITHMS,SEEDS,holdout))
    todo = [key for key in keys if not case_path(*key).exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as pool:
            for i,_ in enumerate(pool.map(evaluate_one,todo),1):
                if i%20==0:
                    print(i,len(todo),flush=True)
    rows = list(verified())
    if len(rows)!=378:
        raise RuntimeError('Incomplete formal sample')
    if not (TEST/'COMPLETED.json').exists():
        write(TEST/'COMPLETED.json',dict(rows=len(rows),valid=sum(r['valid'] for r in rows),
              seconds=time.perf_counter()-start,new_records=len(todo),seal=sha256(OUT/'selection.json')))
    return len(rows)
