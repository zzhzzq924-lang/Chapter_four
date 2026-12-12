"""F3 DAG and resource-release lookahead features.

Pure feature calculations. They never mutate EventEnv, its calendars, or masks.
"""
from __future__ import annotations

from collections import defaultdict, deque
import math
import numpy as np
_DAG_CACHE={}

FEATURE_VERSION = "f3-dag-descendant-release-lookahead-v1"
RELEASE_FEATURES = (
    "hr_max_start_delay",
    "hr_mean_start_delay",
    "hr_delayed_target_fraction",
    "earliest_hr_start_remaining",
    "next_event_remaining",
)


def dag_index(instance):
    key=tuple((s.id,tuple(s.predecessors)) for s in instance.stages)
    if key in _DAG_CACHE:
        return _DAG_CACHE[key]
    stages = {s.id: s for s in instance.stages}
    succ = defaultdict(set)
    indegree = {sid: 0 for sid in stages}
    for s in instance.stages:
        for p in s.predecessors:
            if p not in stages:
                raise ValueError(f"Missing predecessor {p}")
            succ[p].add(s.id)
            indegree[s.id] += 1
    q = deque(sorted(sid for sid, d in indegree.items() if d == 0))
    topo = []
    while q:
        sid = q.popleft()
        topo.append(sid)
        for t in sorted(succ[sid]):
            indegree[t] -= 1
            if indegree[t] == 0:
                q.append(t)
    if len(topo) != len(stages):
        raise ValueError("DAG cycle")
    descendants = {sid: set() for sid in stages}
    for sid in reversed(topo):
        for t in succ[sid]:
            descendants[sid].add(t)
            descendants[sid].update(descendants[t])
    value=(stages,tuple(topo),{k:frozenset(v) for k,v in descendants.items()})
    _DAG_CACHE[key]=value
    return value


def descendant_min_load(stage_id, instance, statuses=None, records=None, now=0):
    stages, _, desc = dag_index(instance)
    status = statuses or {}
    records = records or {}
    by_stage = defaultdict(list)
    for q in instance.alternatives:
        by_stage[q.stage_id].append(q.duration)
    total = 0
    for sid in desc[stage_id]:
        if status.get(sid) == "COMPLETED":
            continue
        if sid not in by_stage:
            raise ValueError(f"No legal duration for descendant {sid}")
        if status.get(sid) == "RUNNING":
            rec = records.get(sid, {})
            total += max(0, rec.get("end", now) - now)
        else:
            total += min(by_stage[sid])
    return total


def _occupation_end(event_env, kind, resource_id, now):
    for occ in event_env.get_resource_occupations():
        r = occ.resource
        if r.kind == kind and r.id == resource_id and occ.start <= now < occ.end:
            return occ.end
    return now


def release_lookahead(env, action, scale):
    """Return five bounded, finite candidate features using live calendars.

    Resource-only delay is exposed in the detail payload for diagnostics. The
    scalar five-feature vector follows the fixed F3 schema.
    """
    now = env.event_env.now
    cache=getattr(env,'_f3_release_cache',None)
    version=env.event_env.state_version
    if cache is None or cache.get('version')!=version:
        snap=env.event_env.snapshot()
        starts,future=env._context()
        legal_hr=[q for row in env.candidates.values() for q in row
                  if q.mode=='HR' and snap['statuses'].get(q.stage_id) in ('READY','NOT_READY')]
        occupations=tuple(env.event_env.get_resource_occupations())
        cache={'version':version,'starts':starts,'future':future,'legal_hr':legal_hr,'occupations':occupations}
        env._f3_release_cache=cache
    starts,future,legal_hr,occupations=cache['starts'],cache['future'],cache['legal_hr'],cache['occupations']
    if action is None or action.mode != "HR":
        risk = []
        resource_only = []
    else:
        def occ(kind,rid):
            return next((o.end for o in occupations if o.resource.kind==kind and o.resource.id==rid and o.start<=now<o.end),now)
        worker = occ("WORKER", action.worker_id)
        robot = occ("ROBOT", action.robot_id)
        station = occ("STATION", action.station_id)
        resource_delay = max(now, worker, robot, station) - now
        risk = [resource_delay / scale for _ in legal_hr if _.stage_id != action.stage_id]
        resource_only = [resource_delay / scale]
    durations = []
    for q in legal_hr:
        durations.append(max(now,
          next((o.end for o in occupations if o.resource.kind=='WORKER' and o.resource.id==q.worker_id and o.start<=now<o.end),now),
          next((o.end for o in occupations if o.resource.kind=='ROBOT' and o.resource.id==q.robot_id and o.start<=now<o.end),now),
          next((o.end for o in occupations if o.resource.kind=='STATION' and o.resource.id==q.station_id and o.start<=now<o.end),now))-now)
    horizon = max(1, scale)
    max_delta = max(risk, default=0.0)
    mean_delta = sum(risk) / max(1, len(legal_hr))
    fraction = sum(x > 0 for x in risk) / max(1, len(legal_hr))
    earliest = min(durations, default=now) - now
    nxt = min((x.end for x in occupations
               if x.start <= now < x.end), default=now)
    result = np.asarray((max_delta, mean_delta, fraction, earliest / horizon,
                         max(0, nxt-now) / horizon), dtype=np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite F3 release features")
    return result, dict(resource_only=resource_only, hr_targets=len(legal_hr),
                        future_event=bool(future), live_start_count=len(starts))
