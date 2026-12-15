"""Best improvement over legal whole-order bottleneck moves and exchanges."""
from collections import Counter
from itertools import combinations
from model import FactoryAssignment, feasible_factories_by_order, validate_assignment, compile_alternatives
from upper.h2 import subset
from formal_benchmark.f11_schedule_cache import Exhausted, pairs
from diagnostics.run_actor_coordination_diagnosis import schedule_analysis


def bottlenecks(result):
    return sorted(f for f, r in result['factory_runs'].items() if r['Cmax'] == result['Cmax'])


def neighbors(current, hot, eligible):
    for o, f in current:
        if f in hot:
            for g in sorted(set(eligible[o]) - {f}):
                yield 'move', {o: g}
    for (a, f), (b, g) in combinations(current, 2):
        if f != g and (f in hot or g in hot) and g in eligible[a] and f in eligible[b]:
            yield 'swap', {a: g, b: f}


def ranked(instance, result, eligible):
    current = pairs(result)
    old = dict(current)
    hot = bottlenecks(result)
    owners = {s.id: s.order_id for s in instance.stages}
    load, critical = Counter(), Counter()
    for r in result['schedule']['records']:
        load[owners[r['stage_id']]] += r['end'] - r['start']
    for r in schedule_analysis(instance, result)['critical_chain']:
        if 'stage' in r:
            critical[owners[r['stage']]] += r['duration']
    costs = {}
    for q in instance.alternatives:
        key = q.stage_id, q.factory_id
        costs[key] = min(costs.get(key, q.duration), q.duration)

    def priority(item):
        kind, changes = item
        estimate = {f: r['Cmax'] for f, r in result['factory_runs'].items()}
        for o, g in changes.items():
            estimate[old[o]] -= load[o]
            estimate[g] += sum(costs[s, g] for s in owners if owners[s] == o)
        return (max(estimate.values()), -sum(critical[o] for o in changes if old[o] in hot),
                -sum(load[o] for o in changes if old[o] in hot), kind, tuple(changes.items()))

    return sorted(neighbors(current, hot, eligible), key=priority)


def correct(ctx, baseline, rounds):
    instance = ctx.instance
    compiled = compile_alternatives(instance)
    eligible = feasible_factories_by_order(compiled)
    full = subset(instance, {o.id for o in instance.orders})
    best = baseline
    visited = {pairs(best)}
    for n in range(1, rounds+1):
        start = best
        selected = None
        hot = bottlenecks(start)
        for kind, changes in ranked(instance, start, eligible):
            proposal = tuple((o, changes.get(o, f)) for o, f in pairs(start))
            if proposal in visited:
                continue
            assignment = FactoryAssignment(proposal)
            validate_assignment(compiled, assignment).raise_if_invalid()
            row = dict(round=n, kind=kind, changes=changes, bottlenecks=hot,
                       before=start['Cmax'], allocation=proposal, status='incomplete')
            ctx.steps.append(row)
            try:
                ctx.evaluate(full, assignment)
            except Exhausted:
                break
            visited.add(proposal)
            candidate = ctx.plans[-1]
            row.update(Cmax=candidate['Cmax'], status='rejected')
            if candidate['Cmax'] < best['Cmax']:
                best, selected = candidate, row
        if selected is not None:
            selected['status'] = 'accepted'
        if ctx.stop != 'complete':
            break
        if best is start:
            ctx.stop = 'no_improvement'
            break
    return best
