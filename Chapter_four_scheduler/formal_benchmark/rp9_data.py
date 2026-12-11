"""RP9 frozen data: distinct from RP7 and RP8 test banks."""
from __future__ import annotations
from dataclasses import replace
import json
from model import generate_instance, load_instance, save_instance, FactoryAssignment, feasible_factories_by_order
from formal_benchmark.aligned_data import ROOT, recipe, content_digest, local_bank, dataset
from formal_benchmark.cross_stage_data import allocations as base_allocations
from formal_benchmark.unified import read, sha256, write

OUT = ROOT / 'reports/P4_C04_F0_RP9'
RP3 = ROOT / 'reports/P4_C04_F0_RP3'
_RP7_CANONICAL = ROOT / 'reports/P4_C04_F0_RP7'
_RP7_LEGACY = ROOT.parent / 'reports/P4_C04_F0_RP7'
RP7 = _RP7_CANONICAL if _RP7_CANONICAL.exists() else _RP7_LEGACY
RP8 = ROOT / 'reports/P4_C04_F0_RP8'
BASE = '639f7589db684408e56792d158441140581136fe'
SEEDS = (20262111, 20262112, 20262113)
ARMS = ('R0', 'R1')
ALLOCATIONS = ('round_robin', 'seeded_uniform', 'reverse_round_robin')

def reverse_assignment(instance):
    feasible = feasible_factories_by_order(instance)
    return FactoryAssignment(tuple((o.id, feasible[o.id][(-1-n) % len(feasible[o.id])]) for n,o in enumerate(instance.orders)))

def assignments(instance, index):
    v = base_allocations(instance, index); v['reverse_round_robin'] = reverse_assignment(instance); return v

def source_bank(): return local_bank()
def validation_bank(): return dataset('validation')

def _historical():
    seen=set()
    for folder in ('P4_C04_F0_RP3','P4_C04_F0_RP4','P4_C04_F0_RP5','P4_C04_F0_RP6','P4_C04_F0_RP7','P4_C04_F0_RP8'):
        for p in (ROOT/'reports'/folder).rglob('*.json'):
            try:
                x=json.loads(p.read_text(encoding='utf8'))
                if isinstance(x,dict) and {'orders','stages','alternatives'} <= set(x): seen.add(content_digest(load_instance(p)))
            except Exception: pass
    return seen

def prepare():
    path=OUT/'data_manifest.json'
    if path.exists(): return read(path)
    OUT.mkdir(parents=True,exist_ok=True); source=read(RP3/'data_manifest.json'); seen=_historical(); tests=[]
    for k in range(18):
        cfg=recipe(k+54); seed=20268200+k; inst=generate_instance(cfg,seed)
        orders=tuple(replace(o,release_time=(n%4)*(1+(k+54)%2) if cfg['release_time'] else 0) for n,o in enumerate(inst.orders))
        bound=max(o.release_time for o in orders)+sum(max(q.duration for q in inst.alternatives if q.stage_id==s.id) for s in inst.stages)
        meta=inst.generation_config|dict(rp9_postprocessing='release=(order_index mod4)*(1+(recipe index mod2)), or all0',recipe_index=k+54,test_seed=seed)
        inst=replace(inst,id=f'rp9_test_{k:02d}',orders=orders,time_upper_bound=bound,generation_config_json=json.dumps(meta,sort_keys=True))
        digest=content_digest(inst)
        if digest in seen: raise ValueError('RP9 test duplicates previous content')
        seen.add(digest); file=OUT/'instances'/f'{inst.id}.json'; save_instance(inst,file)
        tests.append(dict(id=inst.id,path=file.relative_to(OUT).as_posix(),seed=seed,sha256=sha256(file),content_digest=digest,instance_digest=inst.digest,assignments={n:a.order_to_factory for n,a in assignments(inst,k).items()},config=cfg))
    data=dict(base_commit=BASE,seeds=list(SEEDS),arms=list(ARMS),tests=tests,allocations=list(ALLOCATIONS),source_instances=source['local_train'],budget=dict(physical_steps=6000,update_every=200,validate_every=1000),threshold=dict(test_mean_relative_reduction=.02,min_seed_wins=2,max_serious_regression_fraction=.20),test_scores_revealed=False,selection_complete=False)
    write(path,data); write(OUT/'frozen_protocol.json',data); return data

def test_bank(evaluation=False):
    d=prepare()
    if not evaluation or not d.get('test_scores_revealed'): raise PermissionError('RP9 tests locked')
    return {r['id']:load_instance(OUT/r['path']) for r in d['tests']}
