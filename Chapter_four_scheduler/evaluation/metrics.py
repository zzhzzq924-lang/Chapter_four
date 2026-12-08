"""M16/M18/M19 from canonical records, not a schedule feasibility validator."""

from model.records import Metrics


def technical_ready_time(stage, instance, records):
    records = {r.stage_id: r for r in records}
    order = next(o for o in instance.orders if o.id == stage.order_id)
    return max([order.release_time] + [records[p].end for p in stage.predecessors])


def compute_metrics(instance, schedule):
    if schedule.instance_digest != instance.digest:
        raise ValueError('Instance digest mismatch')
    if not schedule.complete:
        return Metrics(False, None, (), None, None, None, ('PARTIAL_SCHEDULE',))
    by_id = {r.stage_id: r for r in schedule.records}
    if len(by_id) != len(schedule.records) or set(by_id) != {s.id for s in instance.stages}:
        raise ValueError('Complete metrics require exactly one record per required stage')
    alternatives = {q.id: q for q in instance.alternatives}
    worker_time = robot_time = waiting = 0
    for s in instance.stages:
        r = by_id[s.id]
        q = alternatives[r.chosen_alternative_id]
        if q.stage_id != s.id or type(r.start) is not int or type(r.end) is not int or r.start < 0 or r.end - r.start != q.duration:
            raise ValueError('Invalid metric input record')
        delay = r.start - technical_ready_time(s, instance, schedule.records)
        if delay < 0:
            raise ValueError('Negative technical-ready delay')
        waiting += delay if q.mode == 'HR' else 0
        worker_time += q.duration if q.worker_id is not None else 0
        robot_time += q.duration if q.robot_id is not None else 0
    completion = tuple((o.id, max(by_id[s.id].end for s in instance.stages if s.order_id == o.id)) for o in instance.orders)
    cmax = max((end for _, end in completion), default=0)
    notes = []
    def utilization(time, count, label):
        if not cmax or not count:
            notes.append(label + ('_NO_HORIZON' if not cmax else '_NO_RESOURCES'))
            return None
        return time / (count * cmax)
    uh = utilization(worker_time, len(instance.workers), 'U_H')
    ur = utilization(robot_time, len(instance.robots), 'U_R')
    return Metrics(True, cmax, completion, waiting, uh, ur, tuple(notes))
