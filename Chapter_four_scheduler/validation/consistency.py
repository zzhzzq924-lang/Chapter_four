"""Checks original instance + final records, without engine/calendar calls.

This is a U1 reward-admission checker, not a CP proof or a runtime-trace audit.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    issues: tuple[str, ...]
    Cmax: int | None

    @property
    def valid(self):
        return not self.issues

    def require_valid(self):
        if self.issues:
            raise ValueError('Independent schedule consistency failed: ' + '; '.join(self.issues))
        return self


def check_schedule(instance, schedule):
    """Independently reconstruct coverage, DAG, qualifications and interval buckets."""
    errors = []
    if schedule.instance_digest != instance.digest or not schedule.complete:
        errors.append('INSTANCE_OR_COMPLETION_MISMATCH')
    orders = {o.id: o for o in instance.orders}
    stages = {s.id: s for s in instance.stages}
    alternatives = {q.id: q for q in instance.alternatives}
    workers = {h.id: h for h in instance.workers}
    robots = {r.id: r for r in instance.robots}
    stations = {k.id: k for k in instance.stations}
    assignment = {}
    for oid, fid in schedule.assignments.order_to_factory:
        if oid in assignment:
            errors.append('ORDER_DUPLICATE:' + oid)
        assignment[oid] = fid
        if oid not in orders or fid not in {f.id for f in instance.factories}:
            errors.append('ORDER_FACTORY_UNKNOWN:' + oid)
    if set(assignment) != set(orders):
        errors.append('ORDER_COVERAGE')
    records, buckets = {}, {}
    for record in schedule.records:
        if record.stage_id in records:
            errors.append('STAGE_DUPLICATE:' + record.stage_id)
        records[record.stage_id] = record
        s, q = stages.get(record.stage_id), alternatives.get(record.chosen_alternative_id)
        if s is None or q is None or q.stage_id != record.stage_id:
            errors.append('STAGE_OR_ALTERNATIVE_UNKNOWN')
            continue
        if assignment.get(s.order_id) != q.factory_id:
            errors.append('ORDER_FACTORY_MISMATCH:' + s.id)
        if q.mode not in s.allowed_modes or q.mode not in ('H', 'R', 'HR'):
            errors.append('MODE:' + s.id)
        if (q.mode == 'H' and (q.worker_id is None or q.robot_id is not None) or
            q.mode == 'R' and (q.robot_id is None or q.worker_id is not None) or
            q.mode == 'HR' and (q.worker_id is None or q.robot_id is None)):
            errors.append('MODE_PARTICIPANTS:' + s.id)
        if q.mode == 'HR' and (q.worker_id, q.robot_id) not in instance.collaboration_pairs:
            errors.append('COLLABORATION_PAIR:' + s.id)
        if (type(record.start) is not int or type(record.end) is not int or
                type(q.duration) is not int or q.duration <= 0):
            errors.append('TIME_TYPE:' + s.id)
            continue
        if (record.end - record.start != q.duration or record.start < orders[s.order_id].release_time or
                record.start < 0 or record.end > instance.time_upper_bound):
            errors.append('TIME_DOMAIN_OR_DURATION:' + s.id)
        participants = [('STATION', q.station_id, stations, s.required_station_tags)]
        if q.worker_id is not None:
            participants.append(('WORKER', q.worker_id, workers, s.required_worker_tags))
        if q.robot_id is not None:
            participants.append(('ROBOT', q.robot_id, robots, s.required_robot_tags))
        for kind, rid, registry, tags in participants:
            resource = registry.get(rid)
            if resource is None or resource.factory_id != q.factory_id:
                errors.append('CROSS_FACTORY_RESOURCE:' + s.id)
                continue
            if not set(tags) <= set(resource.capability_tags):
                errors.append('CAPABILITY:' + s.id)
            if kind != 'STATION' and q.station_id not in resource.eligible_station_ids:
                errors.append('REACHABILITY:' + s.id)
            buckets.setdefault((kind, rid), []).append(record)
        for group in s.object_ids:
            buckets.setdefault(('OBJECT', group), []).append(record)
    if set(records) != set(stages):
        errors.append('STAGE_COVERAGE')
    for sid, s in stages.items():
        if sid not in records:
            continue
        for pred in s.predecessors:
            if (pred not in records or type(records[pred].end) is not int or
                    type(records[sid].start) is not int or records[pred].end > records[sid].start):
                errors.append('DAG_PRECEDENCE:' + sid)
    for (kind, rid), entries in buckets.items():
        entries.sort(key=lambda r: (r.start, r.end))
        # Running maximum also detects intervals nested inside earlier ones.
        end = -1
        for entry in entries:
            if entry.start < end:
                errors.append(kind + '_OVERLAP:' + rid)
            end = max(end, entry.end)
    cmax = max((r.end for r in schedule.records), default=0) if not errors else None
    if cmax is not None and (type(schedule.observed_time) is not int or schedule.observed_time < cmax):
        errors.append('NOT_ACTUALLY_COMPLETED_AT_OBSERVATION')
        cmax = None
    return CheckResult(tuple(errors), cmax)
