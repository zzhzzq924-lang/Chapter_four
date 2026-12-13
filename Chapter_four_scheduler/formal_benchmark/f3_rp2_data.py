"""Frozen RP2 lower-level fixed-allocation protocol and fresh holdout bank."""
from dataclasses import replace
from pathlib import Path
import json
from model import generate_instance, save_instance, load_instance, FactoryAssignment, feasible_factories_by_order
from formal_benchmark.unified import ROOT, sha256
from formal_benchmark.aligned_data import content_digest
from formal_benchmark.f1_data import _recipe
from formal_benchmark.f2_data import historical, SEEDS

OUT = ROOT / 'reports/P4_C04_F3_RP2_RELEASE_GA'
BASE = '840139b9d0a7473a1959e69522a6a6e08c436b89'
SEEDS = (20268411, 20268412, 20268413)

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')

def fixed_assignment(instance):
    feasible = feasible_factories_by_order(instance)
    return FactoryAssignment(tuple((o.id, feasible[o.id][i % len(feasible[o.id])])
                                   for i, o in enumerate(instance.orders)))

def prepare():
    path = OUT/'protocol.json'
    if path.exists():
        d=json.loads(path.read_text(encoding='utf8'))
        for r in d['tests']:
            p=OUT/r['path']
            if sha256(p)!=r['sha256']: raise ValueError('Frozen RP2 test changed: '+r['id'])
        return d
    OUT.mkdir(parents=True, exist_ok=True)
    seen=set(historical().values())
    old_f3 = ROOT/'reports/P4_C04_F3_RELEASE_GA/instances'
    for p in old_f3.glob('*.json'):
        try: seen.add(content_digest(load_instance(p)))
        except Exception: pass
    specs=[(4,'chain',2),(4,'fork_join',3),(5,'random',2),(5,'fork_join',3),
           (6,'chain',2),(6,'fork_join',3),(6,'random',2),(6,'fork_join',3),
           (7,'chain',2),(7,'fork_join',3),(8,'random',2),(8,'chain',3)]
    tests=[]
    for k,(n,topology,nf) in enumerate(specs):
        cfg=_recipe(100+k); cfg['orders']=n; cfg['topology']=topology; cfg['factories']=cfg['factories'][:nf]
        seed=20268800+k
        while True:
            inst=generate_instance(cfg,seed); inst=replace(inst,id=f'f3_rp2_test_{k:02d}')
            digest=content_digest(inst)
            if digest not in seen: break
            seed += 17
        seen.add(digest)
        p=OUT/'instances'/(inst.id+'.json'); save_instance(inst,p)
        tests.append(dict(id=inst.id, path=p.relative_to(OUT).as_posix(), seed=seed,
                          sha256=sha256(p), content_digest=digest, orders=n,
                          factories=nf, stages=len(inst.stages), allocation='round_robin'))
    d=dict(version='p4-c04-f3-rp2-fixed-lower-v1',base=BASE,seeds=list(SEEDS),
           tests=tests, allocation='feasible factory order round_robin',
           training_experts='reports/P4_C04_F3_RELEASE_GA/teacher (58 files, reused)',
           ga=dict(population=24,generations=20,mutation_rate=.15,expected_evaluations=505,
                   final_recheck=1), test_scores_revealed=False)
    write(path,d); return d

def test_bank():
    d=prepare()
    if not d.get('test_scores_revealed',False):
        # The caller unlocks this only after model selection is complete.
        raise PermissionError('RP2 test bank is locked until pretraining selection completes')
    return {r['id']:load_instance(OUT/r['path']) for r in d['tests']}

def validation_bank():
    from formal_benchmark.f3_data import bank
    return bank('validation')
