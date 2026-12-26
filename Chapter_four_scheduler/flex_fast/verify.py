"""Read-only parity tests. Never writes to the original results."""
import json
from time import perf_counter as clock
from collections import Counter

import numpy as np
import torch
from case_benchmark.protocol import ROOT, read, sha, write
from case_benchmark.runtime import bootstrap, load_pair, solve
from case_benchmark.runner import load_record, check
bootstrap()
from allocation.coordinator import project_factory
from model import FactoryAssignment, load_instance
from validation.consistency import check_schedule
from upper.io import seed_everything
from lower.f3_release_env import ReleaseStationEnv
from .actor_env import ActorEnv, inference_only

OUT = ROOT/'reports/P4_C04_FLEXHRCA_SEVEN_BP10_BP12_FAST_V1'
OLD = ROOT/'reports/P4_C04_FLEXHRCA_NINE_V3_BP01_BP09'
IDENT = read(OUT/'original_snapshot/protocol.json')


def match(x, y, what):
    if x != y:
        raise ValueError(f"Mismatch in {what}")


def step_test(case, seed, factory, norders, limit=None):
    seed_everything(seed)
    pair = load_pair('F11-B', seed, IDENT)
    inst = load_instance(ROOT/next(c['path'] for c in IDENT['cases'] if c['id']==case))
    other = next(f.id for f in inst.factories if f.id != factory)
    assignment = FactoryAssignment(tuple((o.id, factory if i<norders else other)
                                         for i,o in enumerate(inst.orders)))
    local = project_factory(inst, assignment, factory)
    a, b = ReleaseStationEnv(local), ActorEnv(local)
    times = [0., 0.]
    count = Counter()
    while not a.terminated:
        t = clock()
        x, _, m = a.observe()
        times[0] += clock()-t
        t = clock()
        y, _, k = b.observe()
        times[1] += clock()-t
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(m, k)
        match(a.last_release_detail, b.last_release_detail, 'release details')
        p = pair['lower'].policy
        u = p.act(x,m,sample=False)
        v = p.act(y,k,sample=False)
        match(u,v,'action and logprob')
        ra,rb = a.step(u[0]), b.step(v[0])
        match(ra,rb,'step')
        count[ra[2]['action_kind']] += 1
        if ra[2]['global_advance']:
            count['advances'] += 1
        if limit and len(a.decisions)>=limit:
            break
    match(a.event_env.get_schedule(), b.event_env.get_schedule(), 'local schedule')
    match(a.event_env.get_trace(), b.event_env.get_trace(), 'events')
    match(a.event_env.get_resource_occupations(), b.event_env.get_resource_occupations(), 'occupations')
    if not limit:
        check_schedule(local,b.event_env.get_schedule()).require_valid()
    return dict(case=case,seed=seed,factory=factory,orders=norders,actions=dict(count),
                complete=a.terminated,seconds_original_observe=times[0],seconds_fast_observe=times[1])


def replay(case, seed):
    path = OLD/f'cases/F11-B/{case}/{seed}.json.gz'
    receipt=read(OLD/'COMPLETED.json')
    match(sha(path), next(x['sha256'] for x in receipt['files'] if x['path']==path.relative_to(OLD).as_posix()), 'archived file')
    ref=load_record(path)
    old_id=read(OLD/'protocol.json')
    meta=next(c for c in old_id['cases'] if c['id']==case)
    match(sha(ROOT/meta['path']),ref['instance_sha256'],'case')
    for r in IDENT['models']:
        if r not in old_id['models']:
            raise ValueError('Different model')
    inst=load_instance(ROOT/meta['path'])
    seed_everything(seed)
    pair=load_pair('F11-B',seed,IDENT)
    with inference_only():
        t=clock()
        res,detail=solve(inst,'F11-B',seed,IDENT,pair)
        elapsed=clock()-t
    check(meta,res)
    def norm(v):
        if isinstance(v, dict):
            return {k:norm(b) for k,b in v.items() if k not in ('seconds','online_seconds')}
        if isinstance(v,(list,tuple)):
            return [norm(b) for b in v]
        return v
    match(norm(res), norm(ref['result']), 'full result')
    match(norm(detail), norm(ref['details']), 'all proposals, calls, corrections and schedules')
    return dict(case=case,seed=seed,initial=detail['initial_Cmax'],Cmax=res['Cmax'],
                candidates=detail['feedback']['plans'],reference_sha256=sha(path),
                original_seconds=ref['seconds'],fast_seconds=elapsed,all_non_timing_fields_equal=True)


@torch.no_grad()
def main():
    steps, archive=[],[]
    for args in [('BP10',20268411,'F1',1),('BP12',20268413,'F3',1),
                 ('BP11',20268413,'F2',2),('BP10',20268411,'F1',6,5)]:
        steps.append(step_test(*args))
        print(steps[-1],flush=True)
    for args in [('BP04',20268411),('BP01',20268413)]:
        archive.append(replay(*args))
        print(archive[-1],flush=True)
    write(OUT/'parity.json',dict(passed=True,actor_sha256=sha(ROOT/'flex_fast/actor_env.py'),
          verifier_sha256=sha(__file__),step_checks=steps,archived_replays=archive),immutable=True)


if __name__=='__main__':
    main()
