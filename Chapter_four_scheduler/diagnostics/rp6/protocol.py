"""Frozen RP6 inputs; RP5 test is deliberately excluded from primary experiments."""
from __future__ import annotations
from pathlib import Path
import json
import platform
import numpy as np
import torch

from allocation.coordinator import project_factory
from formal_benchmark.aligned_data import ROOT, dataset
from formal_benchmark.cross_stage_data import allocations
from formal_benchmark.unified import read, write, sha256
from lower import quality_io, cross_warmstart_io
from diagnostics.rp6.replay import make_env

BASE = 'ddd47e9c51bcd851bd7f2daec144ecc11929ccb6'
OUT = ROOT / 'reports/P4_C04_F0_RP6'
RP5 = ROOT / 'reports/P4_C04_F0_RP5'
RP3 = ROOT / 'reports/P4_C04_F0_RP3'
ARMS = ('quality_continue', 'cross_warmstart')
SEEDS = (20262111, 20262112, 20262113)
SPLITS = ('train', 'validation')
ALLOCATIONS = ('round_robin', 'seeded_uniform', 'reverse_round_robin')
SOURCE = ('lower/env.py', 'lower/quality.py', 'lower/cross_warmstart.py',
          'lower/cross_stage_features.py', 'upper/ppo.py',
          'engine/event_env.py', 'engine/calendars.py',
          'validation/consistency.py', 'formal_benchmark/decoders/d3qn_env.py')


def path_sha(path):
    return sha256(path)


def freeze():
    path = OUT / 'frozen_manifest.json'
    if path.exists():
        manifest = read(path)
        verify(manifest)
        return manifest
    OUT.mkdir(parents=True, exist_ok=True)
    # Use original RP3 JSON bytes, not a generated approximation of the source.
    aligned = read(RP3 / 'data_manifest.json')
    rows = [r for r in aligned['instances'] if
            (r['split'] == 'train' and r['id'] in {f'aligned_train_{k:02d}' for k in range(6)})
            or r['split'] == 'validation']
    rows.sort(key=lambda r: (SPLITS.index(r['split']), r['id']))
    if len(rows) != 12:
        raise ValueError('Required frozen 6 train + 6 validation source absent')
    for r in rows:
        p = RP3 / r['path']
        if sha256(p) != r['sha256']:
            raise ValueError('RP3 source mismatch: ' + str(p))
    cases = []
    for split in SPLITS:
        bank = dataset(split)
        for k, r in enumerate(x for x in rows if x['split'] == split):
            instance = bank[r['id']]
            for label, assignment in allocations(instance, k).items():
                factories = []
                for factory in instance.factories:
                    projected = project_factory(instance, assignment, factory.id)
                    if projected is not None:
                        factories.append(dict(id=factory.id, projected_digest=projected.digest,
                                              stages=len(projected.stages), stations=len(projected.stations)))
                cases.append(dict(split=split, instance=r['id'], instance_sha=r['sha256'],
                                  assignment=label, order_to_factory=assignment.order_to_factory,
                                  factories=factories))
    ckpts = {}
    for arm in ARMS:
        for seed in SEEDS:
            p = RP5 / f'{arm}_{seed}/best.json'
            ckpts[f'{arm}_{seed}'] = dict(path=p.relative_to(ROOT).as_posix(), sha256=sha256(p))
    protected = {}
    for folder in ('P4_C04_F0_RP3', 'P4_C04_F0_RP4', 'P4_C04_F0_RP5'):
        for p in sorted((ROOT / 'reports' / folder).rglob('*')):
            if p.is_file():
                protected[p.relative_to(ROOT).as_posix()] = sha256(p)
    for rel in SOURCE:
        protected[rel] = sha256(ROOT / rel)
    manifest = dict(base_commit=BASE, source_task_commit='317dfb3d254888a463f5bfd6fc8ffd9388f981bf',
                    seed=list(SEEDS), splits=dict(train=6, validation=6), allocations=list(ALLOCATIONS),
                    cases=cases, checkpoints=ckpts, protected=protected,
                    selection='first two conflict and first one control state on each A trajectory; round-robin by instance ID over all eligible case/factory/seed states to 100 conflict and 50 control; no Cmax filtering',
                    action_cap=8, action_cap_rule='all legal if <=8; otherwise A/B greedy, PASS, shortest duration, then canonical index order to 8',
                    mc=dict(states=10, suffix_seeds=list(range(20269000, 20269020))),
                    total_rollout_cap=5000,
                    common_suffix='frozen A QualityMAPPO greedy at the same physical station state',
                    order_modes=['B0', 'B1', 'B2', 'B3'],
                    order_random_seed=20269061,
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    test_policy='RP5 tests are excluded from primary experiments and checkpoint selection')
    write(path, manifest)
    verify(manifest)
    return manifest


def verify(manifest):
    if manifest['base_commit'] != BASE:
        raise ValueError('Wrong RP6 base')
    for rel, expected in manifest['protected'].items():
        if sha256(ROOT / rel) != expected:
            raise ValueError('Frozen protected asset changed: ' + rel)
    for entry in manifest['checkpoints'].values():
        if sha256(ROOT / entry['path']) != entry['sha256']:
            raise ValueError('Frozen model changed: ' + entry['path'])
    return True


_CASE_CACHE = {}
_POLICY_CACHE = {}


def get_case(case):
    key=(case['split'],case['instance'],case['assignment'],
         tuple(tuple(x) for x in case['order_to_factory']))
    if key in _CASE_CACHE:
        return _CASE_CACHE[key]
    instance = dataset(case['split'])[case['instance']]
    from model import FactoryAssignment
    assignment = FactoryAssignment(tuple(tuple(x) for x in case['order_to_factory']))
    local = {f['id']:project_factory(instance, assignment, f['id']) for f in case['factories']}
    for f in case['factories']:
        if local[f['id']].digest != f['projected_digest']:
            raise ValueError('Projected factory drift')
    _CASE_CACHE[key] = (instance,assignment,local)
    return _CASE_CACHE[key]


def get_policy(arm, seed, instance, manifest=None):
    manifest = manifest or freeze()
    key=(arm,seed)
    if key in _POLICY_CACHE:
        return _POLICY_CACHE[key]
    env = make_env(instance, arm)
    entry = manifest['checkpoints'][f'{arm}_{seed}']
    loader = quality_io if arm == ARMS[0] else cross_warmstart_io
    _POLICY_CACHE[key]=loader.load_policy(ROOT / entry['path'], env)
    return _POLICY_CACHE[key]
