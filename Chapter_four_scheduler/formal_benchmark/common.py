"""Complete schedule admission and immutable single-factory projection."""
from dataclasses import asdict
from allocation.coordinator import FactoryCoordinator, ExecutionFeedback, project_factory
from evaluation.metrics import compute_metrics
from model import validate_assignment
from model.records import Schedule
from validation.consistency import check_schedule


def execute_assignment(instance, assignment, local_runner):
    # Retain Coordinator's existing independent-factory scope checks, including
    # rejection of cross-order shared conflict groups. Never dispatch its fixed policy.
    coordinator = FactoryCoordinator(instance)
    validate_assignment(coordinator.compiled, assignment).raise_if_invalid()
    records, runs = [], {}
    for factory in instance.factories:
        projected = project_factory(instance, assignment, factory.id)
        if projected is None:
            runs[factory.id] = dict(idle=True, Cmax=0, records=[], events=[], occupations=[], decisions=[])
            continue
        result = local_runner(projected)
        env = result.pop('_env')
        checked = check_schedule(projected, env.get_schedule()).require_valid()
        records.extend(env.get_schedule().records)
        runs[factory.id] = dict(idle=False, Cmax=checked.Cmax,
                               records=[asdict(r) for r in env.get_schedule().records],
                               events=[asdict(e) for e in env.get_trace()],
                               occupations=[asdict(o) for o in env.get_resource_occupations()], **result)
    cmax = max(r['Cmax'] for r in runs.values())
    schedule = Schedule(instance.digest, assignment, tuple(sorted(records, key=lambda r:r.stage_id)), True, cmax)
    check_schedule(instance, schedule).require_valid()
    return ExecutionFeedback(schedule, cmax, compute_metrics(instance, schedule).to_dict(), runs)


def export_feedback(feedback):
    return dict(Cmax=feedback.Cmax, valid=True, schedule=feedback.schedule.to_dict(),
                factory_runs=feedback.factory_runs, metrics=feedback.metrics)


def schedule_from_dict(raw):
    from model import FactoryAssignment
    from model.records import ScheduleRecord
    return Schedule(raw['instance_digest'], FactoryAssignment(tuple(tuple(x) for x in raw['assignments']['order_to_factory'])),
                    tuple(ScheduleRecord(**r) for r in raw['records']), raw['complete'], raw['observed_time'])
