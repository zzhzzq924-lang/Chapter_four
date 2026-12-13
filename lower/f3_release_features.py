"""DAG and event-consistent human-robot release lookahead features."""
from __future__ import annotations
from collections import defaultdict, deque
import numpy as np
from engine.calendars import required_resources

_DAG_CACHE = {}
FEATURE_VERSION = "f3-dag-descendant-release-lookahead-v2"
RELEASE_FEATURES = ("hr_max_start_delay", "hr_mean_start_delay",
                    "hr_delayed_target_fraction", "earliest_hr_start_remaining",
                    "next_event_remaining")

def dag_index(instance):
    # Instance is frozen/immutable.  Using its object identity avoids
    # re-serializing a full multi-stage instance every observation just to
    # look up a cached DAG; the structural tuple remains part of the key as a
    # defensive guard for unusual proxy objects.
    key = (id(instance), tuple((s.id, tuple(s.predecessors)) for s in instance.stages))
    if key in _DAG_CACHE: return _DAG_CACHE[key]
    stages = {s.id: s for s in instance.stages}
    succ, indegree = defaultdict(set), {sid: 0 for sid in stages}
    for s in instance.stages:
        for p in s.predecessors:
            if p not in stages: raise ValueError(f"Missing predecessor {p}")
            succ[p].add(s.id); indegree[s.id] += 1
    q = deque(sorted(sid for sid, d in indegree.items() if d == 0)); topo = []
    while q:
        sid = q.popleft(); topo.append(sid)
        for t in sorted(succ[sid]):
            indegree[t] -= 1
            if indegree[t] == 0: q.append(t)
    if len(topo) != len(stages): raise ValueError("DAG cycle")
    descendants = {sid: set() for sid in stages}
    for sid in reversed(topo):
        for t in succ[sid]:
            descendants[sid].add(t); descendants[sid].update(descendants[t])
    value = (stages, tuple(topo), {k: frozenset(v) for k, v in descendants.items()})
    _DAG_CACHE[key] = value
    return value

def descendant_min_load(stage_id, instance, statuses=None, records=None, now=0):
    stages, _, desc = dag_index(instance); status = statuses or {}; records = records or {}
    by_stage = defaultdict(list)
    for q in instance.alternatives: by_stage[q.stage_id].append(q.duration)
    total = 0
    for sid in desc[stage_id]:
        if status.get(sid) == "COMPLETED": continue
        if sid not in by_stage: raise ValueError(f"No legal duration for descendant {sid}")
        if status.get(sid) == "RUNNING":
            rec = records.get(sid, {}); total += max(0, rec.get("end", now) - now)
        else: total += min(by_stage[sid])
    return total

def _resource_available(env, now):
    result = {(kind, rid): now for kind, rid in env.resources}
    for occ in env.event_env.get_resource_occupations():
        r = occ.resource
        if occ.start <= now < occ.end:
            result[(r.kind, r.id)] = max(result.get((r.kind, r.id), now), occ.end)
    return result

def _durations(env):
    d = defaultdict(list)
    for q in env.instance.alternatives: d[q.stage_id].append(q.duration)
    return {sid: min(v) for sid, v in d.items() if v}

def _technology_times(env, statuses, records, virtual_done=None):
    virtual_done = virtual_done or {}; _, topo, _ = dag_index(env.instance)
    durations = _durations(env); release, finish = {}, {}
    orders = env.orders; now = env.event_env.now
    for sid in topo:
        stage = env.stages[sid]; status = statuses.get(sid, 'NOT_READY')
        if sid in virtual_done: finish[sid] = int(virtual_done[sid]); continue
        rec = records.get(sid, {})
        if status in ('COMPLETED', 'RUNNING'):
            finish[sid] = int(rec.get('end', now)); continue
        ready = max([now, orders[stage.order_id].release_time] +
                    [finish[p] for p in stage.predecessors])
        finish[sid] = ready + durations.get(sid, 0)
    for sid in topo:
        stage = env.stages[sid]
        release[sid] = max([now, orders[stage.order_id].release_time] +
                           [finish[p] for p in stage.predecessors])
    return release, finish

def _hr_targets(env, statuses):
    by_stage = defaultdict(list)
    for row in env.candidates.values():
        for q in row:
            if q.mode == 'HR': by_stage[q.stage_id].append(q)
    return {sid: tuple(sorted(qs, key=lambda q: q.id)) for sid, qs in by_stage.items()
            if statuses.get(sid) in ('NOT_READY', 'READY')}

def _tau(env, targets, rtech, available, now):
    out = {}
    for sid, choices in targets.items():
        stage = env.stages[sid]
        out[sid] = min(max(rtech[sid],
                           max(available[(k.kind, k.id)]
                               for k in required_resources(stage, q)))
                        for q in choices)
    return out

def _next_event(env, now):
    snap = env.event_env.snapshot()
    times = [t for t, _ in snap['event_queue'] if t > now]
    times += [o.release_time for o in env.instance.orders
              if o.id not in snap['released_orders'] and o.release_time > now]
    return min(times, default=None)

def _base_prediction(env):
    version = env.event_env.state_version
    cache = getattr(env, '_f3_release_cache', None)
    if cache is not None and cache.get('version') == version: return cache
    snap = env.event_env.snapshot(); now = env.event_env.now
    statuses = snap['statuses']; records = {r['stage_id']: r for r in snap['records']}
    targets = _hr_targets(env, statuses); available = _resource_available(env, now)
    rtech, eft = _technology_times(env, statuses, records)
    cache = dict(version=version, starts=env._context()[0], future=env._context()[1],
                 statuses=statuses, records=records, targets=targets, available=available,
                 rtech=rtech, eft=eft, tau_before=_tau(env, targets, rtech, available, now),
                 next_event=_next_event(env, now))
    env._f3_release_cache = cache
    return cache

def release_lookahead(env, action, scale):
    """Return five finite features for START or PASS without mutating EventEnv."""
    cache = _base_prediction(env); now = env.event_env.now; original = cache['tau_before']
    if action is None or getattr(action, 'mode', None) not in ('H', 'R', 'HR'):
        target_ids = tuple(sorted(original)); deltas = {}; resource_only_delta = {}
        tau_after = {}; tau_before = {sid: original[sid] for sid in target_ids}
    else:
        available_after = dict(cache['available']); end = now + int(action.duration)
        for key in required_resources(env.stages[action.stage_id], action):
            available_after[(key.kind, key.id)] = max(available_after[(key.kind, key.id)], end)
        target_after = {sid: qs for sid, qs in cache['targets'].items() if sid != action.stage_id}
        rtech_after, _ = _technology_times(env, cache['statuses'], cache['records'],
                                           {action.stage_id: end})
        tau_after = _tau(env, target_after, rtech_after, available_after, now)
        resource_only_tau = _tau(env, target_after, cache['rtech'], available_after, now)
        target_ids = tuple(sorted(target_after))
        tau_before = {sid: original[sid] for sid in target_ids}
        deltas = {sid: max(0, tau_after[sid] - tau_before[sid]) for sid in target_ids}
        resource_only_delta = {sid: max(0, resource_only_tau[sid] - tau_before[sid])
                               for sid in target_ids}
    n = len(target_ids); values = list(deltas.values()); horizon = max(1, scale)
    earliest = min((original[sid] for sid in target_ids), default=now)
    nxt = cache['next_event']
    result = np.asarray((max(values, default=0) / horizon,
                         (sum(values) / n if n else 0) / horizon,
                         sum(v > 0 for v in values) / n if n else 0.0,
                         max(0, earliest - now) / horizon,
                         max(0, nxt - now) / horizon if nxt is not None else 0.0),
                        dtype=np.float32)
    if not np.isfinite(result).all() or np.any(result < 0):
        raise FloatingPointError('Nonfinite or negative F3 release features')
    detail = dict(hr_targets=n, target_stage_ids=list(target_ids),
                  tau_before=tau_before,
                  tau_after={sid: tau_after[sid] for sid in target_ids} if tau_after else {},
                  delta=deltas, resource_only_delta=resource_only_delta,
                  future_event=nxt is not None, next_event=nxt,
                  live_start_count=len(cache['starts']))
    return result, detail
