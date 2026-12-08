"""Small deterministic acceptance replays, not scheduling baselines/optimizers.

Run python -m engine.examples to save inputs, execution records, metrics and
traces under reports/P4_C02_C/trace/. These are environment-internal evidence.
"""

from dataclasses import asdict
import itertools
import json
from pathlib import Path

from model import Alternative, Factory, Instance, Order, Robot, Stage, Station, Task, Worker, save_instance
from model.examples import example_hrc
from .actions import ActionError, StartAction
from .event_env import EventEnv


def fixture_instance(rows, *, worker_ids=None, robot_ids=None, horizon=100, release_times=None):
    """Construct tiny fixtures using B-stage types; rows explicitly define DAG/Q."""
    release_times = release_times or {}
    workers = tuple(worker_ids) if worker_ids is not None else tuple(sorted({q['h'] for s in rows for q in s['qs'] if q.get('h')}))
    robots = tuple(robot_ids) if robot_ids is not None else tuple(sorted({q['r'] for s in rows for q in s['qs'] if q.get('r')}))
    stations = tuple(sorted({q['k'] for s in rows for q in s['qs']}))
    objects = tuple(sorted({g for s in rows for g in s.get('objects', ())}))
    stages, alternatives, tasks = [], [], []
    orders = sorted({s.get('order', 'O') for s in rows})
    for s in rows:
        oid, tid = s.get('order', 'O'), 'T_' + s['id']
        tasks.append(Task(tid, oid, (s['id'],)))
        modes = tuple(m for m in ('H', 'R', 'HR') if any(q['mode'] == m for q in s['qs']))
        stages.append(Stage(s['id'], oid, tid, tuple(s.get('pred', ())), modes, tuple(s.get('objects', ()))))
        alternatives.extend(Alternative(q.get('id', s['id'] + '.Q' + str(i)), s['id'], 'F', q['k'],
                                        q['mode'], q.get('h'), q.get('r'), q['p']) for i, q in enumerate(s['qs']))
    return Instance('c_acceptance', (Factory('F', workers, robots, stations),),
                    tuple(Worker(h, 'F', (), stations) for h in workers),
                    tuple(Robot(r, 'F', (), stations) for r in robots),
                    tuple(Station(k, 'F', ()) for k in stations),
                    tuple(Order(o, tuple(t.id for t in tasks if t.order_id == o), release_times.get(o, 0)) for o in orders),
                    tuple(tasks), tuple(stages), tuple(alternatives), objects,
                    tuple(itertools.product(workers, robots)), horizon,
                    generation_config_json=json.dumps(dict(recipe='explicit C-stage test fixture', version='c-1.0', seed=None), sort_keys=True))


def start(env, stage_id, alternative_id=None):
    actions = [a for a in env.get_legal_actions() if isinstance(a, StartAction)
               and a.stage_id == stage_id and (alternative_id is None or a.alternative_id == alternative_id)]
    if not actions:
        raise ValueError(f'No legal action for {stage_id}/{alternative_id} at {env.now}')
    return env.step(actions[0])


def wait_instance():
    return fixture_instance([
        dict(id='P', order='OP', qs=[dict(mode='R', r='R1', k='K1', p=4)]),
        dict(id='A_HR', order='OA', objects=('G_A',), qs=[dict(mode='HR', h='H1', r='R1', k='K1', p=3)]),
        dict(id='A_R', order='OA', pred=('A_HR',), objects=('G_A',), qs=[dict(mode='R', r='R1', k='K1', p=6)]),
        dict(id='B', order='OB', objects=('G_B',), qs=[dict(mode='H', h='H1', k='K2', p=7)]),
    ], horizon=20)


def run_wait_case(reserve_worker):
    instance = wait_instance()
    env = EventEnv(instance)
    start(env, 'P')  # Identical committed prefix P=[0,4) in both replays.
    prefix = env.snapshot()
    if not reserve_worker:
        start(env, 'B')
    env.advance_to_next_event()  # t=4, P finished.
    if not reserve_worker:
        env.advance_to_next_event()  # t=7, B finished.
    start(env, 'A_HR')
    env.advance_to_next_event()
    start(env, 'A_R')
    if reserve_worker:
        start(env, 'B')
    while not env.terminated:
        env.advance_to_next_event()
    return instance, env, prefix


def run_release_case():
    instance = example_hrc()
    env = EventEnv(instance)
    start(env, 'A1')
    env.advance_to_next_event()
    start(env, 'A2')
    env.advance_to_next_event()
    start(env, 'A3')
    start(env, 'B1', 'Q4')
    while not env.terminated:
        env.advance_to_next_event()
    return instance, env


def dag_instance():
    return fixture_instance([
        dict(id='A', objects=('GA',), qs=[dict(mode='H', h='H1', k='K1', p=2)]),
        dict(id='B', objects=('GB',), qs=[dict(mode='R', r='R1', k='K2', p=5)]),
        dict(id='C', pred=('A', 'B'), objects=('GA', 'GB'), qs=[dict(mode='HR', h='H2', r='R2', k='K3', p=1)]),
    ])


def shared_fixture(kind):
    if kind == 'WORKER':
        qs = [dict(mode='HR', h='H', r='R1', k='K1', p=3), dict(mode='HR', h='H', r='R2', k='K2', p=2)]
    elif kind == 'ROBOT':
        qs = [dict(mode='HR', h='H1', r='R', k='K1', p=3), dict(mode='HR', h='H2', r='R', k='K2', p=2)]
    elif kind == 'STATION':
        qs = [dict(mode='H', h='H1', k='K', p=3), dict(mode='H', h='H2', k='K', p=2)]
    elif kind == 'OBJECT':
        qs = [dict(mode='H', h='H1', k='K1', p=3), dict(mode='R', r='R1', k='K2', p=2)]
    else:
        raise ValueError('Unknown shared resource kind')
    return fixture_instance([dict(id=s, qs=[q], objects=('G',) if kind == 'OBJECT' else ()) for s, q in zip(('A', 'B'), qs)])


def export_run(root, name, instance, env, prefix=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    save_instance(instance, root / (name + '.instance.json'))
    result = dict(schedule=env.get_schedule().to_dict(), metrics=env.get_metrics().to_dict(),
                  events=[asdict(e) for e in env.get_trace()],
                  occupations=[asdict(o) for o in env.get_resource_occupations()],
                  final_snapshot=env.snapshot(), committed_prefix=prefix,
                  verification_scope='Environment-internal execution and regression evidence; no independent schedule validator')
    (root / (name + '.run.json')).write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8', newline='\n')
    return dict(name=name, Cmax=env.get_metrics().Cmax, complete=env.terminated)


def main():
    root = Path(__file__).resolve().parents[1] / 'reports/P4_C02_C/trace'
    summaries = []
    instance, env = run_release_case()
    summaries.append(export_run(root, 'T01_release', instance, env))
    for reserve in (False, True):
        instance, env, prefix = run_wait_case(reserve)
        summaries.append(export_run(root, 'T11_wait_' + ('14' if reserve else '16'), instance, env, prefix))
    instance = dag_instance()
    env = EventEnv(instance)
    start(env, 'A')
    start(env, 'B')
    env.advance_to_next_event()
    env.advance_to_next_event()
    start(env, 'C')
    env.advance_to_next_event()
    summaries.append(export_run(root, 'T06_dag_join', instance, env))
    rejections = []
    for kind in ('WORKER', 'ROBOT', 'STATION', 'OBJECT'):
        instance = shared_fixture(kind)
        env = EventEnv(instance)
        start(env, 'A')
        before = env.snapshot()
        try:
            env.step(StartAction('B', 'B.Q0', env.state_version))
        except ActionError as error:
            after = env.snapshot()
            assert error.code == 'RESOURCE_CONFLICT' and before == after
            rejections.append(dict(kind=kind, code=error.code, model_ids=error.model_ids,
                                   details=error.details, before=before, after=after, state_unchanged=True))
        else:
            raise AssertionError('Expected shared-resource rejection')
        env.advance_to_next_event()
        start(env, 'B')
        env.advance_to_next_event()
        summaries.append(export_run(root, 'shared_' + kind.lower(), instance, env))
    (root / 'rejected_actions.json').write_text(json.dumps(rejections, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(summaries, ensure_ascii=False))


if __name__ == '__main__':
    main()
