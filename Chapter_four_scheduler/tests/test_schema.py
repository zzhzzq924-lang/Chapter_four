"""B-stage positive/negative contract tests; no scheduling or training."""

from dataclasses import replace
import copy
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from model import (
    Alternative, FactoryAssignment, Instance, compile_alternatives,
    feasible_factories_by_order, generate_instance, load_instance, save_instance,
    validate_assignment, validate_dag, validate_instance,
)
from model.examples import example_hrc, examples
from model.instance import ValidationError, expand_modes


def codes(result):
    return {i.code for i in result.issues}


def change_stage(instance, index, **kwargs):
    stages = list(instance.stages)
    stages[index] = replace(stages[index], **kwargs)
    return replace(instance, stages=tuple(stages))


def change_alt(instance, index=0, **kwargs):
    alts = list(instance.alternatives)
    alts[index] = replace(alts[index], **kwargs)
    return replace(instance, alternatives=tuple(alts))


@pytest.fixture
def hrc():
    return example_hrc()


@pytest.mark.parametrize('input_mode,expected', [
    ('H', ('H',)), ('R', ('R',)), ('H/R', ('H', 'R')),
    ('H&R', ('HR',)), ('HR', ('HR',)),
])
def test_mode_expansion(input_mode, expected):
    assert expand_modes((input_mode,)) == expected


def test_actual_candidates_four_modes(hrc):
    c = compile_alternatives(hrc)
    assert {q.mode for q in c.alternatives_by_stage['B1']} == {'H', 'R'}
    assert c.alternatives_by_stage['A2'] == (hrc.alternatives[1],)
    for q in c.alternatives:
        assert (q.worker_id is not None, q.robot_id is not None) == {'H': (True, False), 'R': (False, True), 'HR': (True, True)}[q.mode]


def test_json_expands_notation_without_mutation(hrc):
    raw = hrc.to_dict()
    raw['stages'][3]['allowed_modes'] = ['H/R']
    raw['stages'][1]['allowed_modes'] = ['H&R']
    before = copy.deepcopy(raw)
    value = Instance.from_dict(raw)
    assert value.stages[3].allowed_modes == ('H', 'R')
    assert validate_instance(value).valid
    assert raw == before


@pytest.mark.parametrize('field,value,expected', [
    ('robot_id', 'R1', 'ILLEGAL_MODE_COMBO'),
    ('worker_id', None, 'ILLEGAL_MODE_COMBO'),
    ('station_id', 'missing', 'UNKNOWN_RESOURCE'),
    ('worker_id', 'R1', 'UNKNOWN_RESOURCE'),
    ('mode', 'H/R', 'ILLEGAL_MODE_COMBO'),
])
def test_bad_candidate_rejected(hrc, field, value, expected):
    bad = change_alt(hrc, **{field: value})
    assert expected in codes(validate_instance(bad))
    with pytest.raises(ValidationError) as e:
        compile_alternatives(bad)
    assert expected in codes(e.value)


def test_illegal_hr_pair(hrc):
    bad = replace(hrc, collaboration_pairs=())
    assert 'ILLEGAL_COLLABORATION_PAIR' in codes(validate_instance(bad))
    with pytest.raises(ValidationError):
        compile_alternatives(bad)


@pytest.mark.parametrize('kind', ['worker', 'robot', 'station'])
def test_capability_mismatch(hrc, kind):
    attr = {'worker': 'workers', 'robot': 'robots', 'station': 'stations'}[kind]
    resources = list(getattr(hrc, attr))
    resources[0] = replace(resources[0], capability_tags=())
    bad = replace(hrc, **{attr: tuple(resources)})
    for index in (0, 1, 2, 3):
        # The fixture has no requirements; explicitly require a skill.
        bad = change_stage(bad, index, **{f'required_{kind}_tags': ('assembly',)})
    assert 'CAPABILITY_MISMATCH' in codes(validate_instance(bad))


@pytest.mark.parametrize('kind', ['workers', 'robots'])
def test_reachability(hrc, kind):
    bad = replace(hrc, **{kind: (replace(getattr(hrc, kind)[0], eligible_station_ids=('K2',)),)})
    assert 'UNREACHABLE_STATION' in codes(validate_instance(bad))


def test_dag_cycle_and_missing(hrc):
    assert 'DAG_CYCLE' in codes(validate_dag(change_stage(hrc, 0, predecessors=('A3',))))
    assert 'DAG_CYCLE' in codes(validate_dag(change_stage(hrc, 0, predecessors=('A1',))))
    assert 'MISSING_PREDECESSOR' in codes(validate_dag(change_stage(hrc, 1, predecessors=('unknown',))))
    assert 'DUPLICATE_PREDECESSOR' in codes(validate_dag(change_stage(hrc, 1, predecessors=('A1', 'A1'))))


def test_parallel_fork_join_preserved():
    i = examples()['example_dag.json']
    original = tuple(s.predecessors for s in i.stages)
    c = compile_alternatives(i)
    assert i.stages[0].predecessors == i.stages[1].predecessors == ()
    assert i.stages[2].predecessors == i.stages[3].predecessors == (i.stages[0].id,)
    assert set(i.stages[4].predecessors) == {i.stages[1].id, i.stages[2].id, i.stages[3].id}
    assert tuple(s.predecessors for s in c.instance.stages) == original
    assert len(c.topological_order) == len(i.stages)


def test_cross_order_predecessor():
    i = examples()['example_distributed.json']
    bad = change_stage(i, 0, predecessors=(i.stages[-1].id,))
    assert 'CROSS_ORDER_PREDECESSOR' in codes(validate_dag(bad))


def test_assignments_unique_and_complete():
    c = compile_alternatives(examples()['example_distributed.json'])
    orders = c.instance.orders
    good = FactoryAssignment(tuple((o.id, 'F1') for o in orders))
    assert validate_assignment(c, good).valid
    assert 'DUPLICATE_ORDER_ASSIGNMENT' in codes(validate_assignment(c, FactoryAssignment(good.order_to_factory + ((orders[0].id, 'F2'),))))
    assert 'MISSING_ORDER_ASSIGNMENT' in codes(validate_assignment(c, FactoryAssignment(())))
    assert 'UNKNOWN_ORDER' in codes(validate_assignment(c, FactoryAssignment((('unknown', 'F1'),))))
    assert 'ORDER_FACTORY_MISMATCH' in codes(validate_assignment(c, FactoryAssignment(((orders[0].id, 'missing'),))))
    assert validate_assignment(c, FactoryAssignment(()), complete=False).valid


def test_no_common_factory_despite_nonempty_stage_q():
    i = examples()['example_distributed.json']
    target = i.orders[0].id
    ids = [s.id for s in i.stages if s.order_id == target]
    alts = tuple(q for q in i.alternatives if q.stage_id not in ids or q.factory_id == ('F1' if q.stage_id == ids[0] else 'F2'))
    bad = replace(i, alternatives=alts)
    result = validate_instance(bad)
    assert 'NO_COMMON_FACTORY' in codes(result)
    assert 'EMPTY_ALTERNATIVES' not in codes(result)
    with pytest.raises(ValidationError):
        compile_alternatives(bad)


def test_cross_factory_resource_rejected():
    i = examples()['example_distributed.json']
    idx = next(n for n, q in enumerate(i.alternatives) if q.mode == 'H' and q.factory_id == 'F1')
    bad = change_alt(i, idx, worker_id='F2.H1')
    assert 'CROSS_FACTORY_RESOURCE' in codes(validate_instance(bad))


def test_factory_inventory_and_pair_ownership():
    i = examples()['example_distributed.json']
    bad = replace(i, factories=(replace(i.factories[0], worker_ids=('F2.H1',)), i.factories[1]))
    assert 'RESOURCE_MEMBERSHIP_MISMATCH' in codes(validate_instance(bad))
    bad = replace(i, collaboration_pairs=i.collaboration_pairs + (('F1.H1', 'F2.R1'),))
    assert 'CROSS_FACTORY_RESOURCE' in codes(validate_instance(bad))


def test_conflict_group_roundtrip_and_errors(hrc, tmp_path):
    p = tmp_path / 'sample.json'
    save_instance(hrc, p)
    loaded = load_instance(p)
    assert loaded == hrc
    assert loaded.stages[0].object_ids == loaded.stages[1].object_ids == ('G_A',)
    assert loaded.stages[-1].object_ids == ('G_B',)
    assert 'UNKNOWN_CONFLICT_GROUP' in codes(validate_instance(change_stage(hrc, 0, object_ids=('unknown',))))
    assert 'INVALID_ID_LIST' in codes(validate_instance(replace(hrc, object_ids=('G_A', 'G_A'))))


def test_saved_json_byte_digest_is_cross_platform(hrc, tmp_path):
    import hashlib
    p = tmp_path / 'lf.json'
    save_instance(hrc, p)
    assert b'\r\n' not in p.read_bytes()
    assert hashlib.sha256(p.read_bytes()).hexdigest() == hrc.digest


@pytest.mark.parametrize('duration', [0, -1, 1.5, True, '3', None])
def test_invalid_duration(hrc, duration):
    bad = change_alt(hrc, duration=duration)
    assert 'INVALID_DURATION' in codes(validate_instance(bad))
    with pytest.raises(ValidationError):
        compile_alternatives(bad)


def test_large_duration_is_not_illegal_sentinel(hrc):
    hrc = replace(hrc, time_upper_bound=20000)
    assert validate_instance(change_alt(hrc, duration=9999)).valid
    assert compile_alternatives(change_alt(hrc, duration=10000)).alternatives[0].duration == 10000


def test_unavoidable_time_bound_infeasibility(hrc):
    assert 'TIME_BOUND_INFEASIBLE' in codes(validate_instance(change_alt(hrc, duration=21)))
    # A long unused alternative does not invalidate a stage with a shorter choice.
    assert validate_instance(change_alt(hrc, 4, duration=10000)).valid


def test_duplicate_ids_and_combinations(hrc):
    assert 'DUPLICATE_ID' in codes(validate_instance(replace(hrc, stages=hrc.stages + (hrc.stages[0],))))
    assert 'DUPLICATE_ID' in codes(validate_instance(replace(hrc, alternatives=hrc.alternatives + (hrc.alternatives[0],))))
    clone = replace(hrc.alternatives[0], id='Q_new', duration=7)
    with pytest.raises(ValidationError) as e:
        compile_alternatives(replace(hrc, alternatives=hrc.alternatives + (clone,)))
    assert 'DUPLICATE_COMBINATION' in codes(e.value)


def test_empty_alternatives_and_no_silent_repair(hrc):
    bad = replace(hrc, alternatives=())
    before = bad.to_json()
    with pytest.raises(ValidationError) as e:
        compile_alternatives(bad)
    assert 'EMPTY_ALTERNATIVES' in codes(e.value)
    assert before == bad.to_json()


def test_seed_reproducibility_and_global_rng_unchanged():
    cfg = dict(factories=[dict(workers=2, robots=2, stations=2)], orders=2)
    before = copy.deepcopy(cfg)
    global_state = random.getstate()
    a = generate_instance(cfg, 42)
    b = generate_instance(cfg, 42)
    assert a.to_json() == b.to_json()
    assert a.digest == b.digest
    assert random.getstate() == global_state
    assert cfg == before
    assert a.generation_config['seed'] == 42
    assert a.generation_config['generator_version']


def test_cross_process_determinism():
    script = "from model import generate_instance; print(generate_instance({'factories':[{'workers':2,'robots':1,'stations':2}]},42).digest)"
    a = subprocess.check_output([sys.executable, '-c', script], text=True)
    b = subprocess.check_output([sys.executable, '-c', script], text=True)
    assert a == b


def test_compiler_does_not_mutate(hrc):
    before = hrc.to_json()
    c = compile_alternatives(hrc)
    c.alternatives_by_stage.clear()
    feasible_factories_by_order(c).clear()
    assert hrc.to_json() == before
    assert len(c.alternatives_by_stage) == 4


def test_heterogeneous_factory_counts_and_processing_times():
    i = examples()['example_distributed.json']
    c = compile_alternatives(i)
    assert len(i.factories[0].worker_ids) != len(i.factories[1].worker_ids)
    assert all(fs == ('F1', 'F2') for fs in feasible_factories_by_order(c).values())
    assert any(len({q.duration for q in qs}) > 1 for qs in c.alternatives_by_stage.values())
    assert any(len({q.duration for q in qs if q.factory_id == 'F2'}) > 1 for qs in c.alternatives_by_stage.values())


@pytest.mark.parametrize('mode,workers,robots', [('H', 1, 0), ('R', 0, 1), ('H/R', 1, 0), ('H&R', 1, 1)])
def test_configured_mode_and_zero_unused_resources(mode, workers, robots):
    i = generate_instance(dict(factories=[dict(workers=workers, robots=robots, stations=1)],
                               mode_weights={mode: 1}), 8)
    assert all(s.allowed_modes == expand_modes((mode,)) for s in i.stages)
    assert compile_alternatives(i)


@pytest.mark.parametrize('config', [
    {}, {'factories': []}, {'factories': [dict(workers=-1)]},
    {'factories': [{}], 'duration_range': [0, 2]},
    {'factories': [{}], 'mode_weights': {'HR': 1}},
    {'factories': [{}], 'edge_probability': 1.1},
    {'factories': [{}], 'orders': True},
    {'factories': [{}], 'stages_per_order': 0},
    {'factories': [None]},
    {'factories': [{}], 'mode_weights': {'H': 1e308, 'R': 1e308}},
])
def test_invalid_generator_config_rejected(config):
    with pytest.raises((ValueError, ValidationError)):
        generate_instance(config, 9)


def test_impossible_generator_config_not_repaired():
    with pytest.raises(ValidationError) as e:
        generate_instance(dict(factories=[dict(workers=1, robots=0)], mode_weights={'H&R': 1}), 2)
    assert 'EMPTY_ALTERNATIVES' in codes(e.value)


@pytest.mark.parametrize('field,value', [('release_time', -1), ('release_time', True), ('release_time', 21)])
def test_release_static_domain(hrc, field, value):
    bad = replace(hrc, orders=(replace(hrc.orders[0], **{field: value}),))
    assert 'INVALID_RELEASE_TIME' in codes(validate_instance(bad))


def test_capacity_and_parent_consistency(hrc):
    assert 'INVALID_CAPACITY' in codes(validate_instance(replace(hrc, stations=(replace(hrc.stations[0], capacity=2), hrc.stations[1]))))
    assert 'TASK_STAGE_MISMATCH' in codes(validate_instance(replace(hrc, tasks=(replace(hrc.tasks[0], stage_ids=('A1',)), hrc.tasks[1]))))


def test_invalid_json_shape_does_not_coerce(hrc):
    raw = hrc.to_dict()
    del raw['stages'][0]['object_ids']
    with pytest.raises(ValidationError):
        Instance.from_dict(raw)
    raw = hrc.to_dict()
    raw['alternatives'][0]['duration'] = '4'
    assert 'INVALID_DURATION' in codes(validate_instance(Instance.from_dict(raw)))
    raw['stages'][0]['id'] = []
    assert not validate_instance(Instance.from_dict(raw)).valid


@pytest.mark.parametrize('name', ['example_hrc.json', 'example_dag.json', 'example_distributed.json'])
def test_saved_examples_valid_and_regenerable(name):
    from dataclasses import replace
    root = Path(__file__).resolve().parents[1] / 'instances'
    loaded = load_instance(root / name)
    expected = replace(examples()[name], id=name.removesuffix('.json'))
    assert loaded.to_json() == expected.to_json()
    assert validate_instance(loaded).valid
    assert compile_alternatives(loaded)


@pytest.mark.parametrize('seed', range(10))
def test_generated_domains_multiple_seeds(seed):
    i = generate_instance(dict(factories=[dict(workers=1, robots=1, stations=1),
                                        dict(workers=2, robots=1, stations=2)],
                               orders=3, stages_per_order=5, topology='random'), seed)
    assert validate_dag(i).valid
    assert all(feasible_factories_by_order(i).values())


@pytest.mark.parametrize('count', [1, 2, 3, 4])
def test_small_topology_boundaries(count):
    i = generate_instance(dict(factories=[{}], stages_per_order=count), 44)
    assert len(i.stages) == 2 * count
    assert validate_dag(i).valid


def test_large_global_ids_and_resource_combo_numbers():
    i = generate_instance(dict(factories=[dict(workers=12, robots=11, stations=1)],
                               orders=1, stages_per_order=1, mode_weights={'H&R': 1},
                               qualification_probability=1), 12)
    assert any(q.worker_id == 'F1.H12' and q.robot_id == 'F1.R11' for q in i.alternatives)
    assert compile_alternatives(i)
