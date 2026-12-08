"""C02 single-factory execution regression tests; not independent validation."""

from dataclasses import asdict, replace
import json

import pytest

from engine import ActionError, EventEnv, StartAction, WaitAction
from engine.calendars import ResourceCalendars, required_resources
from engine.examples import dag_instance, fixture_instance, run_release_case, run_wait_case, shared_fixture, start, wait_instance
from evaluation.metrics import compute_metrics, technical_ready_time
from model import FactoryAssignment, generate_instance
from model.examples import example_hrc
from model.instance import ValidationError
from model.records import ResourceKey, ScheduleRecord, StageStatus


def rejected(env, action, code):
    before = env.snapshot()
    with pytest.raises(ActionError) as exc:
        env.step(action)
    assert exc.value.code == code
    assert env.snapshot() == before
    return exc.value


def single(mode='H', duration=3, release=0):
    q = dict(mode=mode, k='K', p=duration)
    if mode in ('H', 'HR'):
        q['h'] = 'H'
    if mode in ('R', 'HR'):
        q['r'] = 'R'
    return fixture_instance([dict(id='S', qs=[q])], release_times={'O': release})


def test_T01_stage_release_and_utilization():
    instance, env = run_release_case()
    r = {r.stage_id: (r.start, r.end) for r in env.get_schedule().records}
    assert r == dict(A1=(0, 4), A2=(4, 7), A3=(7, 12), B1=(7, 9))
    m = env.get_metrics()
    assert m.Cmax == 12 and m.W_HR == 0
    assert m.U_H == pytest.approx(9 / 12) and m.U_R == pytest.approx(8 / 12)
    assert not m.independent_validation
    h_releases = [e for e in env.get_trace() if e.kind == 'RELEASE' and ResourceKey('WORKER', 'H1') in e.resource_keys]
    assert [(e.stage_id, e.time) for e in h_releases] == [('A1', 4), ('A2', 7), ('B1', 9)]
    assert env.snapshot()['calendars']['active'] == []
    assert instance == example_hrc()


@pytest.mark.parametrize('mode,expected', [('H', {'WORKER', 'STATION'}), ('R', {'ROBOT', 'STATION'}), ('HR', {'WORKER', 'ROBOT', 'STATION'})])
def test_T02_actual_participants_and_synchronous_interval(mode, expected):
    env = EventEnv(single(mode))
    result = start(env, 'S')
    assert result.dt == 0 and not result.terminated and not env.terminated
    occupations = env.get_resource_occupations()
    assert {o.resource.kind for o in occupations} == expected
    assert {(o.start, o.end) for o in occupations} == {(0, 3)}
    assert env.get_metrics().Cmax is None  # RUNNING is not complete.
    env.advance_to_next_event()
    assert env.terminated and env.get_metrics().Cmax == 3


@pytest.mark.parametrize('selected,unused_kind', [('H', 'ROBOT'), ('R', 'WORKER')])
def test_T02_H_or_R_occupies_only_selected_alternative(selected, unused_kind):
    i = fixture_instance([dict(id='S', qs=[dict(id='QH', mode='H', h='H', k='K', p=3),
                                               dict(id='QR', mode='R', r='R', k='K', p=5)])])
    env = EventEnv(i)
    start(env, 'S', 'Q' + selected)
    assert all(o.resource.kind != unused_kind for o in env.get_resource_occupations())
    rejected(env, StartAction('S', 'QR' if selected == 'H' else 'QH', env.state_version), 'STAGE_ALREADY_STARTED')
    env.advance_to_next_event()
    assert env.get_metrics().Cmax == (3 if selected == 'H' else 5)
    assert len(env.get_schedule().records) == 1


@pytest.mark.parametrize('kind,model', [('WORKER', 'M09'), ('ROBOT', 'M10'), ('STATION', 'M11'), ('OBJECT', 'M14')])
def test_T03_T04_T05_T08_conflicts_and_atomic_rollback(kind, model):
    env = EventEnv(shared_fixture(kind))
    start(env, 'A')
    error = rejected(env, StartAction('B', 'B.Q0', env.state_version), 'RESOURCE_CONFLICT')
    assert error.model_ids == (model,)
    assert all(o.stage_id != 'B' for o in env.get_resource_occupations())
    env.advance_to_next_event()
    start(env, 'B')
    env.advance_to_next_event()
    assert env.get_metrics().Cmax == 5


def test_T06_all_predecessors_actual_completion():
    env = EventEnv(dag_instance())
    assert env.snapshot()['statuses'] == dict(A='READY', B='READY', C='NOT_READY')
    start(env, 'A')
    start(env, 'B')
    rejected(env, StartAction('C', 'C.Q0', env.state_version), 'PREDECESSORS_NOT_COMPLETED')
    env.advance_to_next_event()  # A done at 2; B is still actually running.
    assert env.now == 2 and env.snapshot()['statuses']['B'] == 'RUNNING'
    rejected(env, StartAction('C', 'C.Q0', env.state_version), 'PREDECESSORS_NOT_COMPLETED')
    env.advance_to_next_event()
    start(env, 'C')
    env.advance_to_next_event()
    assert env.get_metrics().Cmax == 6


def test_T07_same_order_independent_tasks_start_together():
    env = EventEnv(fixture_instance([
        dict(id='A', qs=[dict(mode='H', h='H', k='K1', p=2)], objects=('GA',)),
        dict(id='B', qs=[dict(mode='R', r='R', k='K2', p=3)], objects=('GB',)),
    ]))
    start(env, 'A')
    start(env, 'B')
    assert {r.start for r in env.get_schedule().records} == {0}
    env.advance_to_next_event()
    assert not env.terminated
    env.advance_to_next_event()
    assert env.get_metrics().Cmax == 3


def test_T08_independent_groups_allow_parallel_execution():
    i = shared_fixture('OBJECT')
    i = replace(i, object_ids=('G1', 'G2'), stages=tuple(replace(s, object_ids=(g,)) for s, g in zip(i.stages, ('G1', 'G2'))))
    env = EventEnv(i)
    start(env, 'A')
    start(env, 'B')
    while not env.terminated:
        env.advance_to_next_event()
    assert env.get_metrics().Cmax == 3


def test_T10_batch_completions_release_before_new_start():
    i = dag_instance()
    qs = (replace(i.alternatives[0], duration=2), replace(i.alternatives[1], duration=2),
          replace(i.alternatives[2], worker_id='H1', robot_id='R1', station_id='K1', duration=2))
    env = EventEnv(replace(i, alternatives=qs))
    start(env, 'A')
    start(env, 'B')
    result = env.advance_to_next_event()
    assert result.completed_ids == ('A', 'B') and result.dt == 2
    assert env.snapshot()['calendars']['active'] == []
    assert env.get_ready_stages() == ('C',)
    start(env, 'C')
    assert not env.terminated and env.get_schedule().complete is False
    trace = env.get_trace()
    idx = next(e.event_id for e in trace if e.kind == 'START' and e.stage_id == 'C')
    assert all(e.event_id < idx for e in trace if e.kind == 'RELEASE' and e.stage_id in ('A', 'B'))
    env.advance_to_next_event()
    assert env.get_metrics().Cmax == 4


def test_T11_fixed_prefix_active_wait_16_vs_14():
    greedy_i, greedy, prefix1 = run_wait_case(False)
    wait_i, waited, prefix2 = run_wait_case(True)
    assert greedy_i.to_json() == wait_i.to_json()
    assert prefix1 == prefix2
    assert greedy.get_schedule().records[0].stage_id  # Both have complete, nonempty output.
    assert greedy.get_metrics().Cmax == 16 and waited.get_metrics().Cmax == 14
    assert greedy.get_metrics().W_HR == 7 and waited.get_metrics().W_HR == 4
    for env in (greedy, waited):
        p = next(r for r in env.get_schedule().records if r.stage_id == 'P')
        assert (p.start, p.end) == (0, 4)
        assert env.terminated and env.snapshot()['calendars']['active'] == []
        # Same internal execution contract; this is NOT an independent validator.
        for key in {o.resource for o in env.get_resource_occupations()}:
            rows = sorted((o for o in env.get_resource_occupations() if o.resource == key), key=lambda o: o.start)
            assert all(a.end <= b.start for a, b in zip(rows, rows[1:]))


def test_T12_invalid_wait_vs_deadlock_and_state_unchanged():
    env = EventEnv(single())
    rejected(env, WaitAction(env.state_version), 'WAIT_INVALID')
    # Deliberate fault-injection, not a normal feasible-instance phenomenon.
    env._statuses['S'] = StageStatus.NOT_READY
    rejected(env, WaitAction(env.state_version), 'DEADLOCK')
    assert not env.terminated


@pytest.mark.parametrize('stage,qid', [('unknown', 'S.Q0'), ('S', 'unknown'), (None, 'S.Q0'), ([], 'S.Q0')])
def test_T12_bad_action_identifiers(stage, qid):
    env = EventEnv(single())
    rejected(env, StartAction(stage, qid, env.state_version), 'ILLEGAL_MODE_COMBO')


def test_T12_future_release_not_false_deadlock_and_no_zero_wait():
    env = EventEnv(single(release=5))
    assert env.get_ready_stages() == ()
    rejected(env, StartAction('S', 'S.Q0', env.state_version), 'ORDER_NOT_RELEASED')
    result = env.advance_to_next_event()
    assert result.dt == 5 and result.released_order_ids == ('O',)
    assert env.get_ready_stages() == ('S',)
    rejected(env, WaitAction(env.state_version), 'WAIT_INVALID')
    start(env, 'S')
    env.advance_to_next_event()
    assert env.get_metrics().Cmax == 8
    assert len([e for e in env.get_trace() if e.kind == 'ORDER_RELEASE']) == 1


@pytest.mark.parametrize('kind', ['WORKER', 'ROBOT', 'STATION', 'OBJECT'])
def test_X04_calendar_joint_failure_never_leaves_partial_reservation(kind):
    keys = tuple(ResourceKey(k, k) for k in ('WORKER', 'ROBOT', 'STATION', 'OBJECT'))
    cal = ResourceCalendars(keys)
    blocked = next(k for k in keys if k.kind == kind)
    cal.try_reserve_all((blocked,), 0, 5, 'A')
    before = cal.snapshot()
    with pytest.raises(ActionError) as exc:
        cal.try_reserve_all(keys, 0, 3, 'B')
    assert exc.value.code == 'RESOURCE_CONFLICT'
    assert cal.snapshot() == before


def test_X03_all_gaps_exact_fit_and_no_magic_horizon():
    h, r = ResourceKey('WORKER', 'H'), ResourceKey('ROBOT', 'R')
    cal = ResourceCalendars((h, r))
    cal.try_reserve_all((h,), 0, 2, 'A')
    cal.try_reserve_all((h,), 10, 12, 'B')
    assert cal.first_common_window((h,), 2, 3, 100) == 2
    cal.try_reserve_all((r,), 5, 10, 'C')
    assert cal.first_common_window((h, r), 2, 3, 12) == 2  # Exact shared [2,5).
    assert cal.first_common_window((h, r), 2, 4, 12) is None
    assert cal.first_common_window((h,), 2, 9999, 20000) == 12
    assert cal.first_common_window((h,), 0, 1, 1) is None


def test_X03_touching_intervals_are_legal():
    k = ResourceKey('STATION', 'K')
    cal = ResourceCalendars((k,))
    cal.try_reserve_all((k,), 0, 3, 'A')
    cal.try_reserve_all((k,), 3, 5, 'B')
    assert not cal.conflicts((k,), 5, 6)


def test_X10_version_tokens_reset_and_actual_termination():
    i = single()
    env = EventEnv(i)
    old = StartAction('S', 'S.Q0', env.state_version)
    start(env, 'S')
    rejected(env, old, 'STALE_ACTION')
    assert env.snapshot()['statuses']['S'] == 'RUNNING'
    assert not env.terminated
    assert env.get_metrics().complete is False
    result = env.advance_to_next_event()
    assert result.terminated and env.get_schedule().complete
    rejected(env, WaitAction(env.state_version), 'EPISODE_FINISHED')
    token = WaitAction(env.state_version)
    env.reset(i)
    rejected(env, token, 'STALE_ACTION')


def test_X10_zero_time_starts_count_no_physical_time_twice():
    env = EventEnv(dag_instance())
    assert start(env, 'A').dt == 0
    assert start(env, 'B').dt == 0
    advances = [env.advance_to_next_event().dt, env.advance_to_next_event().dt]
    start(env, 'C')
    advances.append(env.advance_to_next_event().dt)
    assert sum(advances) == env.get_metrics().Cmax == 6


@pytest.mark.parametrize('release', [0, 2, 4])
def test_X11_HR_early_or_late_release_rejected_atomically(release):
    env = EventEnv(single('HR', 3))
    start(env, 'S')
    before = env.snapshot()
    with pytest.raises(ActionError) as exc:
        env._calendars.release_stage('S', release)
    assert exc.value.code == 'RESOURCE_RELEASE_VIOLATION'
    assert env.snapshot() == before
    assert {(o.start, o.end) for o in env.get_resource_occupations()} == {(0, 3)}


def test_X11_release_trace_has_exact_all_participants():
    env = EventEnv(single('HR', 3))
    start(env, 'S')
    env.advance_to_next_event()
    start_event = next(e for e in env.get_trace() if e.kind == 'START')
    release_event = next(e for e in env.get_trace() if e.kind == 'RELEASE')
    assert start_event.time == 0 and release_event.time == 3
    assert start_event.resource_keys == release_event.resource_keys
    assert {k.kind for k in release_event.resource_keys} == {'WORKER', 'ROBOT', 'STATION'}
    before = env.snapshot()
    with pytest.raises(ActionError) as exc:
        env._calendars.release_stage('S', 3)
    assert exc.value.code == 'INVALID_RELEASE'
    assert env.snapshot() == before


def test_action_scope_assignment_and_invalid_reset_preserve_prior_state():
    env = EventEnv(single())
    before = env.snapshot()
    with pytest.raises(ValidationError):
        env.reset(single(), FactoryAssignment((('O', 'foreign'),)))
    assert env.snapshot() == before
    with pytest.raises(ActionError) as exc:
        env.reset(generate_instance(dict(factories=[{}, {}]), 2))
    assert exc.value.code == 'UNSUPPORTED_SCOPE'
    assert env.snapshot() == before


def test_horizon_rejects_instead_of_clamping_or_success():
    i = fixture_instance([
        dict(id='A', qs=[dict(mode='H', h='H', k='K', p=2)]),
        dict(id='B', pred=('A',), qs=[dict(mode='H', h='H', k='K', p=2)]),
    ], horizon=3)
    env = EventEnv(i)
    start(env, 'A')
    env.advance_to_next_event()
    rejected(env, StartAction('B', 'B.Q0', env.state_version), 'TIME_BOUND_EXCEEDED')
    rejected(env, WaitAction(env.state_version), 'TIME_BOUND_EXCEEDED')
    assert env.get_metrics().Cmax is None and not env.terminated


def test_snapshots_and_records_do_not_expose_mutable_state():
    env = EventEnv(single())
    snapshot = env.snapshot()
    snapshot['statuses'].clear()
    snapshot['events'].clear()
    assert env.get_ready_stages() == ('S',)
    start(env, 'S')
    schedule = env.get_schedule().to_dict()
    schedule['records'][0]['end'] = 1000
    assert env.get_schedule().records[0].end == 3
    assert json.dumps(env.snapshot())


@pytest.mark.parametrize('mode,undefined', [('H', 'U_R'), ('R', 'U_H')])
def test_metrics_zero_unused_resource_population(mode, undefined):
    env = EventEnv(single(mode))
    start(env, 'S')
    env.advance_to_next_event()
    m = env.get_metrics()
    assert getattr(m, undefined) is None
    assert undefined + '_NO_RESOURCES' in m.notes


def test_metrics_actual_mode_only_and_input_identity():
    i = example_hrc()
    env = EventEnv(i)
    assert not env.get_metrics().complete
    with pytest.raises(ValueError):
        compute_metrics(replace(i, id='other'), env.get_schedule())
    records = (ScheduleRecord('A1', 'Q1', 0, 4), ScheduleRecord('A2', 'Q2', 4, 7),
               ScheduleRecord('A3', 'Q3', 7, 12), ScheduleRecord('B1', 'Q5', 12, 18))
    schedule = replace(env.get_schedule(), records=records, complete=True, observed_time=18)
    assert compute_metrics(i, schedule).W_HR == 0  # R choice on B1 is not HR waiting.
    assert technical_ready_time(i.stages[1], i, records) == 4


def test_metrics_reject_incomplete_declared_complete():
    env = EventEnv(single())
    with pytest.raises(ValueError):
        compute_metrics(single(), replace(env.get_schedule(), complete=True))


@pytest.mark.parametrize('version', [True, None, '1', -1])
def test_invalid_action_version_is_not_coerced(version):
    env = EventEnv(single())
    rejected(env, StartAction('S', 'S.Q0', version), 'STALE_ACTION')


def test_invalid_action_type_and_not_reset():
    env = EventEnv()
    with pytest.raises(ActionError) as exc:
        env.advance_to_next_event()
    assert exc.value.code == 'NOT_RESET'
    env.reset(single())
    rejected(env, object(), 'INVALID_ACTION')


@pytest.mark.parametrize('earliest,duration,horizon', [('0', 2, 10), (True, 2, 10), (0, 0, 10), (0, 2, '10')])
def test_calendar_invalid_window_arguments_are_diagnostic(earliest, duration, horizon):
    h = ResourceKey('WORKER', 'H')
    cal = ResourceCalendars((h,))
    before = cal.snapshot()
    with pytest.raises(ActionError) as exc:
        cal.first_common_window((h,), earliest, duration, horizon)
    assert exc.value.code == 'INVALID_INTERVAL'
    assert cal.snapshot() == before


def test_calendar_unknown_keys_are_atomic():
    h = ResourceKey('WORKER', 'H')
    cal = ResourceCalendars((h,))
    before = cal.snapshot()
    for keys in ((h, ResourceKey('ROBOT', 'unknown')), (h, h), (h, ['not', 'a', 'key'])):
        with pytest.raises(ActionError):
            cal.try_reserve_all(keys, 0, 2, 'S')
        assert cal.snapshot() == before


def test_metrics_nonzero_release_and_multiple_predecessors():
    instance = single('HR', 3, release=5)
    env = EventEnv(instance)
    env.advance_to_next_event()
    start(env, 'S')
    env.advance_to_next_event()
    assert env.get_metrics().W_HR == 0
    assert env.get_metrics().Cmax == 8
    assert env.get_metrics().U_H == env.get_metrics().U_R == pytest.approx(3 / 8)
    i = dag_instance()
    schedule = replace(EventEnv(i).get_schedule(), complete=True, observed_time=10,
                       records=(ScheduleRecord('A', 'A.Q0', 0, 2), ScheduleRecord('B', 'B.Q0', 0, 5),
                                ScheduleRecord('C', 'C.Q0', 9, 10)))
    assert technical_ready_time(i.stages[2], i, schedule.records) == 5
    assert compute_metrics(i, schedule).W_HR == 4


def test_completion_and_order_release_same_time_before_ready_actions():
    i = fixture_instance([
        dict(id='A', order='OA', qs=[dict(mode='H', h='H', k='K', p=2)]),
        dict(id='B', order='OB', qs=[dict(mode='H', h='H', k='K', p=1)]),
    ], release_times={'OB': 2})
    env = EventEnv(i)
    start(env, 'A')
    r = env.advance_to_next_event()
    assert r.completed_ids == ('A',) and r.released_order_ids == ('OB',)
    assert env.get_ready_stages() == ('B',)
    start(env, 'B')
    env.advance_to_next_event()
    assert env.get_metrics().order_completion == (('OA', 2), ('OB', 3))


def test_failed_completion_batch_precheck_preserves_clock_and_queue():
    env = EventEnv(single('HR'))
    start(env, 'S')
    env._calendars._active.clear()  # Explicit fault injection only.
    rejected(env, WaitAction(env.state_version), 'INVALID_RELEASE')


def test_waits_are_finite_strictly_increasing_events():
    env = EventEnv(wait_instance())
    start(env, 'P')
    times = [env.now]
    env.advance_to_next_event()
    times.append(env.now)
    assert times == sorted(set(times)) and times == [0, 4]
    # At 4 there is legal work but no real future event: cannot spin by WAIT.
    rejected(env, WaitAction(env.state_version), 'WAIT_INVALID')


def test_start_rechecks_all_predecessors_even_if_ready_cache_corrupt():
    env = EventEnv(dag_instance())
    env._statuses['C'] = StageStatus.READY  # Fault-injection: cache is not proof.
    rejected(env, StartAction('C', 'C.Q0', env.state_version), 'PREDECESSORS_NOT_COMPLETED')
