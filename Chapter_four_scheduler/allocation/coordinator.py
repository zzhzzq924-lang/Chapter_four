"""Project assigned orders to C-stage EventEnv, execute and independently check."""

from dataclasses import asdict, dataclass, replace

from engine import EventEnv, StartAction
from evaluation.metrics import compute_metrics
from model import FactoryAssignment, compile_alternatives, validate_assignment
from model.records import Schedule
from validation.consistency import check_schedule


def project_factory(instance, assignment, factory_id):
    """Immutable subset, preserving original IDs, DAG, times, skills and groups."""
    order_ids = {o for o, f in assignment.order_to_factory if f == factory_id}
    if not order_ids:
        return None  # Empty factory is idle, never an invalid empty EventEnv.
    f = next(f for f in instance.factories if f.id == factory_id)
    stages = tuple(s for s in instance.stages if s.order_id in order_ids)
    stage_ids = {s.id for s in stages}
    groups = {g for s in stages for g in s.object_ids}
    return replace(instance, id=instance.id + '@' + factory_id, factories=(f,),
                   workers=tuple(h for h in instance.workers if h.factory_id == factory_id),
                   robots=tuple(r for r in instance.robots if r.factory_id == factory_id),
                   stations=tuple(k for k in instance.stations if k.factory_id == factory_id),
                   orders=tuple(o for o in instance.orders if o.id in order_ids),
                   tasks=tuple(t for t in instance.tasks if t.order_id in order_ids), stages=stages,
                   alternatives=tuple(q for q in instance.alternatives if q.stage_id in stage_ids and q.factory_id == factory_id),
                   object_ids=tuple(g for g in instance.object_ids if g in groups),
                   collaboration_pairs=tuple((h, r) for h, r in instance.collaboration_pairs if h in f.worker_ids and r in f.robot_ids))


@dataclass(frozen=True)
class ExecutionFeedback:
    schedule: Schedule
    Cmax: int
    metrics: dict
    factory_runs: dict
    consistency_issues: tuple[str, ...] = ()


class FactoryCoordinator:
    """Offline U1 orders, independent factories on the same absolute clock origin.

    Local choice is fixed first legal (stage_id, alternative_id), no training or
    optimization. No formal traditional-rule baseline is claimed.
    """
    policy_version = 'u1-fixed-first-legal-v1'

    def __init__(self, instance):
        self.compiled = compile_alternatives(instance)
        self.instance = instance
        owners = {}
        for s in instance.stages:
            for g in s.object_ids:
                owners.setdefault(g, set()).add(s.order_id)
        if any(len(v) > 1 for v in owners.values()):
            raise ValueError('U1 independent-factory scope requires conflict groups to be order-local; cross-order shared objects need later coordination')

    def execute(self, assignment):
        validate_assignment(self.compiled, assignment).raise_if_invalid()
        records, factory_runs, finish = [], {}, []
        for factory in self.instance.factories:
            projected = project_factory(self.instance, assignment, factory.id)
            if projected is None:
                factory_runs[factory.id] = dict(idle=True, Cmax=0, records=[], events=[], occupations=[])
                finish.append(0)
                continue
            env = EventEnv(projected)
            # Finite START/completion/release events; guard detects future regressions.
            budget = 4 * len(projected.stages) + 2 * len(projected.orders) + 4
            for _ in range(budget):
                if env.terminated:
                    break
                starts = [a for a in env.get_legal_actions() if isinstance(a, StartAction)]
                if starts:
                    env.step(min(starts, key=lambda a: (a.stage_id, a.alternative_id)))
                else:
                    env.advance_to_next_event()
            if not env.terminated:
                raise RuntimeError('Local execution did not actually complete')
            local = env.get_schedule()
            checked = check_schedule(projected, local).require_valid()
            records.extend(local.records)
            finish.append(checked.Cmax)
            factory_runs[factory.id] = dict(idle=False, Cmax=checked.Cmax,
                                           projected_digest=projected.digest,
                                           records=[asdict(r) for r in local.records],
                                           events=[asdict(e) for e in env.get_trace()],
                                           occupations=[asdict(o) for o in env.get_resource_occupations()])
        global_schedule = Schedule(self.instance.digest, assignment, tuple(sorted(records, key=lambda r: r.stage_id)), True, max(finish, default=0))
        checked = check_schedule(self.instance, global_schedule).require_valid()
        metrics = compute_metrics(self.instance, global_schedule).to_dict()
        metrics['independent_validation'] = True
        metrics['validation_scope'] = 'U1 final-record consistency; no runtime trace audit or optimality proof'
        if metrics['Cmax'] != checked.Cmax or checked.Cmax != max(finish, default=0):
            raise RuntimeError('Global/local completion feedback mismatch')
        return ExecutionFeedback(global_schedule, checked.Cmax, metrics, factory_runs)
