import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from formal_benchmark.rp7_data import ARMS, OUT, SEEDS, source_bank, prepare
from formal_benchmark.run_rp7_rotating_priority import zero_equivalence
from lower import quality_io
from lower.quality import QualityStationEnv
from lower.rp7_order_env import RotatingQualityStationEnv, make_order_env
from lower.train import run_episode
from diagnostics.rp6.replay import finish


@pytest.fixture(scope='module')
def instance():
    return next(x for x in source_bank().values() if len(x.stations) == 3)


def test_rp7_protocol_and_new_test_gate():
    data = prepare()
    assert data['base_commit'] == '96240b1819f53861cb2226e7851e6fd0dd3d3743'
    assert len(data['tests']) >= 12
    from formal_benchmark.rp7_data import test_bank
    if (OUT / 'selection_complete.json').exists():
        assert data['test_scores_revealed'] is True
        assert len(test_bank(evaluation=True)) >= 12
    else:
        with pytest.raises(PermissionError):
            test_bank(evaluation=True)


def test_b0_factory_is_production_class(instance):
    assert type(make_order_env(instance, 'B0')) is QualityStationEnv


def test_b0_production_and_rp7_wrapper_exact(instance):
    source = Path('reports/P4_C04_F0_RP3/proposed_seed_20262111/lower/best.json')
    production = QualityStationEnv(instance)
    wrapper = make_order_env(instance, 'B0')
    policy = quality_io.load_policy(source, production)
    original = run_episode(production, policy, sample=False)
    replay = finish(wrapper, policy)
    assert original['Cmax'] == replay['Cmax']
    assert original['schedule'] == replay['schedule']


def test_b2_round_rotation_preserves_identity_and_rotates(instance):
    env = make_order_env(instance, 'B2')
    assert env.station_ids == tuple(sorted(env.station_ids))
    assert env.turn_order == env.station_ids
    policy = quality_io.load_policy(
        Path('reports/P4_C04_F0_RP3/proposed_seed_20262111/lower/best.json'),
        QualityStationEnv(instance))
    # Drive a legal greedy trajectory, checking every round boundary.
    previous = tuple(env.turn_order)
    rounds = 0
    while not env.terminated and rounds < 100:
        local, _, mask = env.observe()
        action = policy.act(local, mask, sample=False)[0]
        env.step(action)
        if env.cursor == 0:
            rounds += 1
            shift = env.round_index % len(env.station_ids)
            expected = env.station_ids[shift:] + env.station_ids[:shift]
            assert env.turn_order == expected
            assert env.candidates.keys() == {k for k in env.station_ids}
            previous = tuple(env.turn_order)
    assert env.terminated


def test_one_station_b2_is_semantically_b0(instance):
    one = next(x for x in source_bank().values() if len(x.stations) == 1)
    source = Path('reports/P4_C04_F0_RP3/proposed_seed_20262111/lower/best.json')
    p0 = quality_io.load_policy(source, QualityStationEnv(one))
    a = run_episode(QualityStationEnv(one), p0, sample=False)
    b = finish(make_order_env(one, 'B2'), p0)
    assert a['Cmax'] == b['Cmax']
    assert a['schedule'] == b['schedule']


def test_b2_pass_safety_and_complete_valid_schedule(instance):
    env = make_order_env(instance, 'B2')
    policy = quality_io.load_policy(
        Path('reports/P4_C04_F0_RP3/proposed_seed_20262111/lower/best.json'),
        QualityStationEnv(instance))
    result = finish(env, policy)
    assert result['valid'] and result['Cmax'] > 0
    assert all(d['state_version_after'] >= d['state_version_before']
               for d in result['decisions'])


def test_zero_gate_saved_and_all_initial_hashes_equal():
    zero = json.loads((OUT / 'zero_equivalence.json').read_text(encoding='utf-8'))
    assert zero['passed']
    assert len(zero['cases']) == 9
    assert all(x['schedule_equal'] for x in zero['cases'])


def test_training_smoke_has_real_actor_critic_updates():
    smoke = json.loads((OUT / 'smoke.json').read_text(encoding='utf-8'))
    assert smoke['passed']
    assert {x['arm'] for x in smoke['results']} == set(ARMS)
    assert all(x['physical_steps'] > 0 and x['actor_delta'] > 0 and
               x['critic_delta'] > 0 for x in smoke['results'])


def test_test_score_artifacts_follow_selection_gate():
    data = json.loads((OUT / 'data_manifest.json').read_text(encoding='utf-8'))
    if (OUT / 'selection_complete.json').exists():
        assert data['test_scores_revealed'] is True
        assert (OUT / 'test' / 'completed.json').exists()
    else:
        assert data['test_scores_revealed'] is False
        assert not (OUT / 'test').exists()
