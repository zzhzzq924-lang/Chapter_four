"""Frozen F4 first, then isolated A, B and A→B. Never sample or update."""
from dataclasses import replace
from time import perf_counter
from formal_benchmark.f4_adapters import run_system, load_frozen_lower
from formal_benchmark.run_f4_three_comparison import load_upper
from formal_benchmark.common import export_feedback
from formal_benchmark.unified import check_result, sha256
from formal_benchmark.f11_schedule_cache import Search, pairs
from upper.f11_lookahead import improve
from upper.f11_reallocation import correct


def load_frozen_pair(root, seed):
    up = root / f'reports/P4_C04_F4_THREE_COMPARISON/training/{seed}/best.pt'
    lo = root / f'reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training/{seed}/best.pt'
    upper, lower = load_upper(up), load_frozen_lower(lo)
    upper.policy.requires_grad_(False)
    return upper, lower, sha256(lo)


def native(instance, upper, lower, sha):
    trials = {}
    start = perf_counter()
    raw = run_system(upper, lower, instance, lower_sha=sha, trial_cache=trials)
    check_result(instance, raw)
    duration = perf_counter() - start
    if len(trials) != raw['trial_executions']:
        raise ValueError('Native F4 trial ledger mismatch')
    calls = sum(not r['idle'] for fb in trials.values() for r in fb.factory_runs.values())
    full = []
    for fb in trials.values():
        if len(fb.schedule.assignments.order_to_factory) == len(instance.orders):
            result = export_feedback(replace(fb, schedule=replace(fb.schedule, instance_digest=instance.digest)))
            check_result(instance, result)
            full.append(result)
    return raw, trials, dict(seconds=duration, calls=calls, plans=full)


def enhance(instance, upper, lower, sha, base, trials, cfg, mode):
    t = perf_counter()
    check_result(instance, base)
    if mode == 'F4':
        return base, {}
    if mode not in ('A', 'B', 'AB'):
        raise ValueError(mode)
    if mode == 'A':
        a = cfg['lookahead']
        ctx = Search(instance, lower, sha, (a['max_complete_plans'], a['max_nonempty_factory_calls']),
                     reuse=cfg['factory_cache'])
        # Native memo is confined to this immutable parent and checkpoint.
        # Its full proposed assignment fixes the subset and its bound.
        result = improve(ctx, upper, base, trials.copy())
    else:
        b = cfg['reallocation']
        ctx = Search(instance, lower, sha, (b['max_complete_candidates'], b['max_nonempty_factory_calls']),
                     reuse=cfg['factory_cache'])
        result = correct(ctx, base, b['max_rounds'])
    check_result(instance, result)
    if result['Cmax'] > base['Cmax'] or (result['Cmax'] == base['Cmax'] and pairs(result) != pairs(base)):
        raise ValueError('Incumbent lost')
    return result, dict(**ctx.stats(), seconds=perf_counter()-t, ledger=ctx.calls,
                        candidates=ctx.plans, trace=ctx.steps)
