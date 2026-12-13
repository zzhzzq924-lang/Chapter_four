"""RP8 frozen source bank and a never-before-used test bank."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

from model import FactoryAssignment, generate_instance, load_instance, save_instance, feasible_factories_by_order
from formal_benchmark.aligned_data import ROOT, recipe, content_digest, local_bank, dataset
from formal_benchmark.cross_stage_data import allocations as base_allocations
from formal_benchmark.unified import read, sha256, write

OUT = ROOT / 'reports/P4_C04_F0_RP8'
RP3 = ROOT / 'reports/P4_C04_F0_RP3'
# PR18 stored the RP7 artifacts at repository-root ``reports/`` while the
# canonical package lives below ``Chapter_four_scheduler/``.  Prefer a future
# canonical copy but retain a read-only fallback so a clean PR18 checkout is
# runnable without relocating historical results.
_RP7_CANONICAL = ROOT / 'reports/P4_C04_F0_RP7'
_RP7_LEGACY = ROOT.parent / 'reports/P4_C04_F0_RP7'
RP7 = _RP7_CANONICAL if _RP7_CANONICAL.exists() else _RP7_LEGACY
BASE = '639f7589db684408e56792d158441140581136fe'
SEEDS = (20262111, 20262112, 20262113)
ARMS = ('B0', 'RP8')
ALLOCATIONS = ('round_robin', 'seeded_uniform', 'reverse_round_robin')


def reverse_assignment(instance):
    feasible = feasible_factories_by_order(instance)
    return FactoryAssignment(tuple((o.id, feasible[o.id][(-1 - n) % len(feasible[o.id])])
                                    for n, o in enumerate(instance.orders)))


def assignments(instance, index):
    result = base_allocations(instance, index)
    result['reverse_round_robin'] = reverse_assignment(instance)
    return result


def source_bank():
    return local_bank()


def validation_bank():
    return dataset('validation')


def _historical_content():
    seen = set()
    for folder in ('P4_C04_F0_RP3', 'P4_C04_F0_RP4', 'P4_C04_F0_RP5',
                   'P4_C04_F0_RP6', 'P4_C04_F0_RP7'):
        for p in (ROOT / 'reports' / folder).rglob('*.json'):
            try:
                obj = json.loads(p.read_text(encoding='utf-8'))
                if isinstance(obj, dict) and {'orders', 'stages', 'alternatives'} <= set(obj):
                    seen.add(content_digest(load_instance(p)))
            except Exception:
                pass
    for manifest in (RP3 / 'data_manifest.json', RP7 / 'data_manifest.json'):
        try:
            d = read(manifest)
            for row in d.get('local_train', []) + d.get('instances', []) + d.get('tests', []):
                p = manifest.parent / row['path']
                if p.exists():
                    seen.add(content_digest(load_instance(p)))
        except Exception:
            pass
    return seen


def prepare():
    path = OUT / 'data_manifest.json'
    if path.exists():
        data = read(path)
        for row in data['tests']:
            if sha256(OUT / row['path']) != row['sha256']:
                raise ValueError('Frozen RP8 test changed')
        return data
    OUT.mkdir(parents=True, exist_ok=True)
    source_manifest = read(RP3 / 'data_manifest.json')
    source_rows = list(source_manifest['local_train']) + [r for r in source_manifest['instances'] if r['split'] == 'validation']
    source_instances = []
    for row in source_rows:
        p = RP3 / row['path']
        inst = load_instance(p)
        source_instances.append(dict(id=row['id'], split=row.get('split', 'local_train'),
                                     path=p.relative_to(ROOT).as_posix(), sha256=sha256(p),
                                     content_digest=content_digest(inst), instance_digest=inst.digest))
    seen = _historical_content()
    tests = []
    for k in range(18):
        cfg = recipe(k + 36)
        seed = 20268100 + k
        inst = generate_instance(cfg, seed)
        orders = tuple(replace(o, release_time=(n % 4) * (1 + (k + 36) % 2)
                               if cfg['release_time'] else 0)
                       for n, o in enumerate(inst.orders))
        bound = max(o.release_time for o in orders) + sum(
            max(q.duration for q in inst.alternatives if q.stage_id == s.id) for s in inst.stages)
        meta = inst.generation_config | dict(rp8_postprocessing='release=(order_index mod4)*(1+(recipe index mod2)), or all0',
                                             recipe_index=k + 36, test_seed=seed)
        inst = replace(inst, id=f'rp8_test_{k:02d}', orders=orders, time_upper_bound=bound,
                       generation_config_json=json.dumps(meta, sort_keys=True))
        digest = content_digest(inst)
        if digest in seen:
            raise ValueError('RP8 test duplicates historical scheduling content')
        seen.add(digest)
        file = OUT / 'instances' / f'{inst.id}.json'
        save_instance(inst, file)
        tests.append(dict(id=inst.id, path=file.relative_to(OUT).as_posix(), seed=seed, config=cfg,
                          sha256=sha256(file), content_digest=digest, instance_digest=inst.digest,
                          assignments={n: a.order_to_factory for n, a in assignments(inst, k).items()},
                          factories=len(inst.factories), orders=len(inst.orders), stages=len(inst.stages)))
    protected = {}
    for folder in ('P4_C04_F0_RP3', 'P4_C04_F0_RP4', 'P4_C04_F0_RP5', 'P4_C04_F0_RP6', 'P4_C04_F0_RP7'):
        for p in (ROOT / 'reports' / folder).rglob('*'):
            if p.is_file():
                protected[p.relative_to(ROOT).as_posix()] = sha256(p)
    for rel in ('lower/env.py', 'lower/quality.py', 'lower/quality_io.py', 'lower/train.py',
                'upper/ppo.py', 'engine/event_env.py', 'validation/consistency.py'):
        protected[rel] = sha256(ROOT / rel)
    data = dict(base_commit=BASE, seeds=list(SEEDS), arms=list(ARMS), source_instances=source_instances,
                tests=tests, allocations=list(ALLOCATIONS), training_local_count=len(source_manifest['local_train']),
                validation_count=sum(r['split'] == 'validation' for r in source_manifest['instances']),
                budget=dict(physical_steps=6000, update_every=200, validate_every=1000),
                threshold=dict(test_mean_relative_reduction=0.02, min_seed_wins=2,
                               max_serious_regression_fraction=0.20),
                protected=protected, test_scores_revealed=False, selection_complete=False)
    write(path, data); write(OUT / 'frozen_protocol.json', data)
    return data


def verify_frozen(data=None):
    data = data or prepare()
    if data['base_commit'] != BASE:
        raise ValueError('wrong RP8 base')
    for row in data['tests']:
        if sha256(OUT / row['path']) != row['sha256']:
            raise ValueError('changed RP8 test')
    return True


def test_bank(evaluation=False):
    d = prepare()
    if not evaluation or not d.get('test_scores_revealed'):
        raise PermissionError('RP8 test bank is locked until selection')
    return {r['id']: load_instance(OUT / r['path']) for r in d['tests']}
