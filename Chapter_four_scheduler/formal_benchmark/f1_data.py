"""Frozen train/validation/test protocol for the seven-algorithm experiment."""
from __future__ import annotations
from dataclasses import replace
import hashlib, json
from pathlib import Path
from model import generate_instance, save_instance, load_instance, feasible_factories_by_order, FactoryAssignment
from formal_benchmark.aligned_data import ROOT, local_bank, dataset, content_digest
from formal_benchmark.unified import read, write, sha256

OUT = ROOT / 'reports/P4_C04_F1_SEVEN'
BASE = '639f7589db684408e56792d158441140581136fe'
SEEDS = (20268411, 20268412, 20268413)
ALGORITHMS = ('GA','DE','DQN','D3QN','PPO-IPPO','Discrete SAC','PPO-MAPPO')
ALLOCATIONS = ('round_robin','seeded_uniform','reverse_round_robin')

def _recipe(k):
    return dict(orders=4+(k%5), stages_per_order=3+(k%4), topology=('chain','fork_join','random')[k%3],
                qualification_probability=.72+.04*(k%4), duration_range=[2,12], conflict_probability=.18+.04*(k%4),
                release_time=4, factories=[dict(workers=1+(j+k)%2,robots=1+((j+1+k)%2),stations=1+(j%2),duration_multiplier=1+((j+k)%2)) for j in range(2+(k%2))])

def reverse_round_robin(instance):
    f=feasible_factories_by_order(instance)
    return FactoryAssignment(tuple((o.id,f[o.id][(-1-i)%len(f[o.id])]) for i,o in enumerate(instance.orders)))

def allocations(instance,index=0):
    f=feasible_factories_by_order(instance)
    rr=FactoryAssignment(tuple((o.id,f[o.id][i%len(f[o.id])]) for i,o in enumerate(instance.orders)))
    su=FactoryAssignment(tuple((o.id,f[o.id][((index*7+i*3)%len(f[o.id]))]) for i,o in enumerate(instance.orders)))
    return {'round_robin':rr,'seeded_uniform':su,'reverse_round_robin':reverse_round_robin(instance)}

def prepare():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'instances').mkdir(exist_ok=True)
    if (OUT/'data_manifest.json').exists(): return read(OUT/'data_manifest.json')
    tests=[]; seen=set()
    for k in range(18):
        seed=20268300+k; cfg=_recipe(k); inst=generate_instance(cfg,seed)
        orders=tuple(replace(o,release_time=(k%3)*(i%3) if cfg.get('release_time') else 0) for i,o in enumerate(inst.orders))
        inst=replace(inst,id=f'f1_test_{k:02d}',orders=orders,generation_config_json=json.dumps(cfg,sort_keys=True))
        d=content_digest(inst)
        if d in seen: raise ValueError('duplicate F1 test instance')
        seen.add(d); p=OUT/'instances'/f'{inst.id}.json'; save_instance(inst,p)
        tests.append(dict(id=inst.id,path=p.relative_to(OUT).as_posix(),seed=seed,sha256=sha256(p),content_digest=d,orders=len(inst.orders),stages=len(inst.stages),factories=len(inst.factories)))
    train=list(dataset('train').keys()); val=list(dataset('validation').keys())
    data=dict(version='p4-c04-f1-seven-v1',base_commit=BASE,algorithms=list(ALGORITHMS),seeds=list(SEEDS),
              train=train,validation=val,tests=tests,allocations=list(ALLOCATIONS),
              budget=dict(lower_event_steps=6000,upper_episodes=240,ga_population=24,ga_generations=20,de_population=24,de_generations=20),
              selection='validation mean global Cmax, strict lower and earliest tie; test locked until all checkpoints frozen',test_scores_revealed=False)
    write(OUT/'data_manifest.json',data); write(OUT/'formal_protocol.json',data); return data

def train_bank(): return dataset('train')
def validation_bank(): return dataset('validation')
def test_bank(unlocked=False):
    data=prepare()
    if not unlocked and not data.get('test_scores_revealed',False): raise PermissionError('F1 test bank is locked')
    return {r['id']:load_instance(OUT/r['path']) for r in data['tests']}
