"""Strict candidate compilation and order/factory feasibility, without execution."""

import itertools
from dataclasses import dataclass

from .instance import Alternative, Instance, Issue, ValidationResult, _integer


def eligible_combinations(instance, stage):
    """Enumerate qualified structural tuples; duration is supplied separately.

    H/R alternatives are alternatives, never simultaneous H and R occupancy.
    """
    pairs = set(instance.collaboration_pairs)
    for f in instance.factories:
        for k in instance.stations:
            if k.factory_id != f.id or not set(stage.required_station_tags) <= set(k.capability_tags):
                continue
            hs = [h.id for h in instance.workers if h.factory_id == f.id
                  and k.id in h.eligible_station_ids
                  and set(stage.required_worker_tags) <= set(h.capability_tags)]
            rs = [r.id for r in instance.robots if r.factory_id == f.id
                  and k.id in r.eligible_station_ids
                  and set(stage.required_robot_tags) <= set(r.capability_tags)]
            for mode in stage.allowed_modes:
                candidates = ((h, None) for h in hs) if mode == 'H' else (
                    ((None, r) for r in rs) if mode == 'R' else
                    ((h, r) for h, r in itertools.product(hs, rs) if (h, r) in pairs))
                for h, r in candidates:
                    yield f.id, k.id, mode, h, r


def alternative_issues(instance, q):
    errors = []
    def add(code, message, *models):
        errors.append(Issue(code, tuple(models), q.id, message))
    stages = {s.id: s for s in instance.stages}
    stations = {k.id: k for k in instance.stations}
    workers = {h.id: h for h in instance.workers}
    robots = {r.id: r for r in instance.robots}
    if not _integer(q.duration, 1):
        add('INVALID_DURATION', 'Duration must be a positive integer, excluding bool', 'M05')
    if q.stage_id not in stages or q.factory_id not in {f.id for f in instance.factories}:
        add('UNKNOWN_REFERENCE', 'Unknown stage or factory', 'M02', 'M15')
        return tuple(errors)
    s = stages[q.stage_id]
    if q.mode not in ('H', 'R', 'HR') or q.mode not in s.allowed_modes:
        add('ILLEGAL_MODE_COMBO', 'Mode is not an allowed actual mode', 'M04')
    if (q.mode == 'H' and (q.worker_id is None or q.robot_id is not None)
        or q.mode == 'R' and (q.worker_id is not None or q.robot_id is None)
        or q.mode == 'HR' and (q.worker_id is None or q.robot_id is None)):
        add('ILLEGAL_MODE_COMBO', 'Incorrect participants for H/R/HR', 'M04', 'M12')
    resources = [(stations, q.station_id, s.required_station_tags)]
    if q.worker_id is not None:
        resources.append((workers, q.worker_id, s.required_worker_tags))
    if q.robot_id is not None:
        resources.append((robots, q.robot_id, s.required_robot_tags))
    for registry, rid, required in resources:
        if rid not in registry:
            add('UNKNOWN_RESOURCE', str(rid), 'M04')
            continue
        resource = registry[rid]
        if resource.factory_id != q.factory_id:
            add('CROSS_FACTORY_RESOURCE', str(rid), 'M15')
        if not set(required) <= set(resource.capability_tags):
            add('CAPABILITY_MISMATCH', str(rid), 'M04')
        if registry is not stations and q.station_id not in resource.eligible_station_ids:
            add('UNREACHABLE_STATION', str(rid), 'M04')
    if q.mode == 'HR' and (q.worker_id, q.robot_id) not in instance.collaboration_pairs:
        add('ILLEGAL_COLLABORATION_PAIR', 'Pair is not declared compatible', 'M04')
    return tuple(errors)


def _factory_intersection(instance, alternatives):
    result = {}
    for order in instance.orders:
        common = {f.id for f in instance.factories}
        for stage in instance.stages:
            if stage.order_id == order.id:
                common &= {q.factory_id for q in alternatives if q.stage_id == stage.id}
        result[order.id] = tuple(sorted(common))
    return result


@dataclass(frozen=True, slots=True)
class CompiledInstance:
    instance: Instance
    alternatives: tuple[Alternative, ...]
    topological_order: tuple[str, ...]

    @property
    def alternatives_by_stage(self):
        # A fresh mapping protects the compiled data from caller mutation.
        return {s.id: tuple(q for q in self.alternatives if q.stage_id == s.id)
                for s in self.instance.stages}

    @property
    def digest(self):
        return self.instance.digest


def compile_alternatives(instance):
    """Compile Q_v from explicit, fully specified candidate proposals.

    Invalid candidates are rejected with diagnostics, not silently repaired or
    replaced. The generator uses eligible_combinations to construct proposals.
    No random durations are drawn here.
    """
    from .instance import validate_instance
    result = validate_instance(instance).raise_if_invalid()
    return CompiledInstance(instance, tuple(instance.alternatives), result.topological_order)


def feasible_factories_by_order(instance_or_compiled):
    compiled = instance_or_compiled if isinstance(instance_or_compiled, CompiledInstance) else compile_alternatives(instance_or_compiled)
    return _factory_intersection(compiled.instance, compiled.alternatives)


def validate_assignment(instance_or_compiled, assignment, complete=True):
    compiled = instance_or_compiled if isinstance(instance_or_compiled, CompiledInstance) else compile_alternatives(instance_or_compiled)
    feasible = feasible_factories_by_order(compiled)
    issues, seen = [], set()
    for pair in assignment.order_to_factory:
        if not isinstance(pair, tuple) or len(pair) != 2 or not all(isinstance(x, str) for x in pair):
            issues.append(Issue('INVALID_ASSIGNMENT', ('M01',), 'assignment', str(pair)))
            continue
        order, factory = pair
        if order in seen:
            issues.append(Issue('DUPLICATE_ORDER_ASSIGNMENT', ('M01',), order, 'Order declared more than once'))
        seen.add(order)
        if order not in feasible:
            issues.append(Issue('UNKNOWN_ORDER', ('M01',), order, 'Unknown order'))
        elif factory not in feasible[order]:
            issues.append(Issue('ORDER_FACTORY_MISMATCH', ('M03', 'M15'), order, str(factory)))
    if complete:
        for order in sorted(set(feasible) - seen):
            issues.append(Issue('MISSING_ORDER_ASSIGNMENT', ('M01',), order, 'Every order must have one factory'))
    return ValidationResult(tuple(issues))
