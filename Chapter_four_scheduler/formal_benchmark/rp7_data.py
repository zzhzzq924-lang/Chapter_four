"""Frozen RP7 source bank, legal allocations and a new gated test bank."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

from model import (FactoryAssignment, generate_instance, load_instance, save_instance,
                   feasible_factories_by_order)
from formal_benchmark.aligned_data import ROOT, recipe, content_digest, local_bank, dataset
from formal_benchmark.cross_stage_data import allocations as rp5_allocations
from formal_benchmark.unified import read, sha256, write

OUT = ROOT / 'reports/P4_C04_F0_RP7'
RP3 = ROOT / 'reports/P4_C04_F0_RP3'
RP4 = ROOT / 'reports/P4_C04_F0_RP4'
RP5 = ROOT / 'reports/P4_C04_F0_RP5'
RP6 = ROOT / 'reports/P4_C04_F0_RP6'
BASE = '96240b1819f53861cb2226e7851e6fd0dd3d3743'
SEEDS = (20262111, 20262112, 20262113)
ARMS = ('B0', 'B2')
ALLOCATIONS = ('round_robin', 'seeded_uniform', 'reverse_round_robin')


def reverse_assignment(instance, index):
    feasible = feasible_factories_by_order(instance)
    return FactoryAssignment(tuple(
        (order.id, feasible[order.id][(-1 - n) % len(feasible[order.id])])
        for n, order in enumerate(instance.orders)
    ))


def assignments(instance, index):
    values = rp5_allocations(instance, index)
    values['reverse_round_robin'] = reverse_assignment(instance, index)
    return values


def _historical_content():
    seen = set()
    manifests = [RP3 / 'data_manifest.json', RP5 / 'data_manifest.json']
    for manifest_path in manifests:
        data = read(manifest_path)
        for row in data.get('instances', data.get('training', [])):
            p = (RP3 if manifest_path.parent == RP3 else RP5) / row['path']
            if p.exists():
                seen.add(content_digest(load_instance(p)))
        for row in data.get('local_train', []):
            p = manifest_path.parent / row['path']
            if p.exists():
                seen.add(content_digest(load_instance(p)))
    for folder in ('P4_C03_H2', 'P4_C03_H3_RP1', 'P4_C04_F0_RP1',
                   'P4_C04_F0_RP4', 'P4_C04_F0_RP5', 'P4_C04_F0_RP6'):
        for p in (ROOT / 'reports' / folder).rglob('*.json'):
            try:
                obj = json.loads(p.read_text(encoding='utf-8'))
            except Exception:
                continue
            if isinstance(obj, dict) and {'orders', 'stages', 'alternatives'} <= set(obj):
                try:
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
                raise ValueError('Frozen RP7 test changed')
        for row in data['source_instances']:
            if sha256(ROOT / row['path']) != row['sha256']:
                raise ValueError('Frozen source instance changed')
        return data
    OUT.mkdir(parents=True, exist_ok=True)
    source_manifest = read(RP3 / 'data_manifest.json')
    source_rows = ([r for r in source_manifest['local_train']] +
                   [r for r in source_manifest['instances'] if r['split'] == 'validation'])
    source_instances = []
    for row in source_rows:
        root = RP3 / row['path']
        source_instances.append(dict(id=row['id'], split=row.get('split', 'local_train'),
                                     path=root.relative_to(ROOT).as_posix(),
                                     sha256=sha256(root),
                                     content_digest=content_digest(load_instance(root)),
                                     instance_digest=load_instance(root).digest))
    seen = _historical_content()
    tests = []
    for k in range(18):
        cfg = recipe(k + 18)
        seed = 20268000 + k
        instance = generate_instance(cfg, seed)
        orders = tuple(replace(order,
                               release_time=(n % 4) * (1 + (k + 18) % 2)
                               if cfg['release_time'] else 0)
                       for n, order in enumerate(instance.orders))
        bound = (max(order.release_time for order in orders) +
                 sum(max(q.duration for q in instance.alternatives if q.stage_id == stage.id)
                     for stage in instance.stages))
        meta = instance.generation_config | dict(
            rp7_postprocessing='release=(order_index mod4)*(1+(recipe index mod2)), or all0',
            recipe_index=k + 18, test_seed=seed)
        instance = replace(instance, id=f'rp7_test_{k:02d}', orders=orders,
                           time_upper_bound=bound,
                           generation_config_json=json.dumps(meta, sort_keys=True))
        digest = content_digest(instance)
        if digest in seen:
            raise ValueError(f'RP7 test duplicates historical scheduling content: {k}')
        seen.add(digest)
        file = OUT / 'instances' / f'{instance.id}.json'
        save_instance(instance, file)
        tests.append(dict(id=instance.id, path=file.relative_to(OUT).as_posix(),
                          seed=seed, config=cfg, sha256=sha256(file),
                          content_digest=digest, instance_digest=instance.digest,
                          assignments={name: value.order_to_factory
                                       for name, value in assignments(instance, k).items()},
                          factories=len(instance.factories), orders=len(instance.orders),
                          stages=len(instance.stages),
                          stations=sum(1 for station in instance.stations
                                       if station.factory_id in {f.id for f in instance.factories})))
    protected = {}
    for folder in ('P4_C04_F0_RP3', 'P4_C04_F0_RP4', 'P4_C04_F0_RP5', 'P4_C04_F0_RP6'):
        for file in sorted((ROOT / 'reports' / folder).rglob('*')):
            if file.is_file():
                protected[file.relative_to(ROOT).as_posix()] = sha256(file)
    for file in ('lower/env.py', 'lower/quality.py', 'lower/quality_io.py',
                 'lower/train.py', 'upper/ppo.py', 'engine/event_env.py',
                 'validation/consistency.py'):
        protected[file] = sha256(ROOT / file)
    data = dict(base_commit=BASE, seed=list(SEEDS), arms=list(ARMS),
                source_instances=source_instances, tests=tests,
                training_local_count=len(source_manifest['local_train']),
                validation_count=sum(r['split'] == 'validation' for r in source_manifest['instances']),
                allocations=list(ALLOCATIONS), test_access='locked until all six best selections and SHA freeze',
                selection='strict lower global Cmax mean, earliest tie including initial',
                budget=dict(physical_steps=6000, update_every=200, validate_every=1000),
                threshold=dict(test_mean_relative_reduction=0.02, min_seed_wins=2,
                               max_serious_regression_fraction=0.25),
                protected=protected, historical_content_count=len(seen),
                test_scores_revealed=False)
    write(path, data)
    write(OUT / 'protocol.json', data)
    return data


def verify_frozen(data=None):
    data = data or prepare()
    if data['base_commit'] != BASE:
        raise ValueError('Wrong RP7 base')
    for row in data['source_instances']:
        if sha256(ROOT / row['path']) != row['sha256']:
            raise ValueError('Changed source instance')
    for row in data['tests']:
        if sha256(OUT / row['path']) != row['sha256']:
            raise ValueError('Changed RP7 test')
    for path, digest in data['protected'].items():
        if sha256(ROOT / path) != digest:
            raise ValueError('Historical source changed: ' + path)
    return True


def source_bank():
    return local_bank()


def validation_bank():
    return dataset('validation')


def test_bank(*, evaluation=False):
    data = prepare()
    if not evaluation or not (OUT / 'selection_complete.json').exists():
        raise PermissionError('RP7 test bank locked until six best checkpoints are frozen')
    if data.get('test_scores_revealed'):
        return {row['id']: load_instance(OUT / row['path']) for row in data['tests']}
    return {row['id']: load_instance(OUT / row['path']) for row in data['tests']}
