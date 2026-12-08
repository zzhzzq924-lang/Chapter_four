"""U1 real donor use, masked PPO and independent multi-factory feedback tests."""

from dataclasses import replace
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from allocation.coordinator import FactoryCoordinator, project_factory
from engine.examples import shared_fixture
from model import Alternative, Factory, FactoryAssignment, Instance, Order, Stage, Station, Task, Worker
from model.records import ScheduleRecord
from third_party.fjsp_gnn_drl.mlp import MLPActor, MLPCritic
from upper.env import AllocationEnv, FEATURE_NAMES
from upper.io import load_policy, seed_everything
from upper.policy import AllocationPolicy
from upper.ppo import Memory, PPO
from upper.train import prepare_instance, run_training
from validation.consistency import check_schedule

ROOT = Path(__file__).resolve().parents[1]


def parallel_instance():
    return Instance('parallel', (Factory('F1', ('H1',), (), ('K1',)), Factory('F2', ('H2',), (), ('K2',))),
                    (Worker('H1', 'F1', (), ('K1',)), Worker('H2', 'F2', (), ('K2',))), (),
                    (Station('K1', 'F1', ()), Station('K2', 'F2', ())),
                    (Order('O1', ('T1',)), Order('O2', ('T2',))),
                    (Task('T1', 'O1', ('S1',)), Task('T2', 'O2', ('S2',))),
                    (Stage('S1', 'O1', 'T1', (), ('H',), ('G1',)), Stage('S2', 'O2', 'T2', (), ('H',), ('G2',))),
                    (Alternative('Q11', 'S1', 'F1', 'K1', 'H', 'H1', None, 3),
                     Alternative('Q12', 'S1', 'F2', 'K2', 'H', 'H2', None, 5),
                     Alternative('Q21', 'S2', 'F1', 'K1', 'H', 'H1', None, 4),
                     Alternative('Q22', 'S2', 'F2', 'K2', 'H', 'H2', None, 4)), ('G1', 'G2'), (), 100)


def pilot_config():
    return json.loads((ROOT / 'configs/u1_small.json').read_text(encoding='utf-8'))


def test_actual_execution_parallel_global_cmax_not_sum():
    instance = parallel_instance()
    feedback = FactoryCoordinator(instance).execute(FactoryAssignment((('O1', 'F1'), ('O2', 'F2'))))
    assert feedback.Cmax == 4  # Durations sum to 7, factories actually run concurrently.
    assert {r.start for r in feedback.schedule.records} == {0}
    assert all(run['events'] and run['occupations'] for run in feedback.factory_runs.values())
    assert check_schedule(instance, feedback.schedule).valid


def test_idle_factory_not_empty_invalid_env_and_global_utilization():
    instance = parallel_instance()
    feedback = FactoryCoordinator(instance).execute(FactoryAssignment((('O1', 'F1'), ('O2', 'F1'))))
    assert feedback.Cmax == 7
    assert feedback.factory_runs['F2']['idle']
    assert feedback.metrics['U_H'] == pytest.approx(0.5)  # Idle H2 is in denominator.


def test_projection_preserves_b_c_data_and_source_input():
    instance = prepare_instance(pilot_config())
    before = instance.to_json()
    assignment = FactoryAssignment(tuple((o.id, 'F1' if n % 2 == 0 else 'F2') for n, o in enumerate(instance.orders)))
    coordinator = FactoryCoordinator(instance)
    for factory in instance.factories:
        projected = project_factory(instance, assignment, factory.id)
        for stage in projected.stages:
            assert stage == next(s for s in instance.stages if s.id == stage.id)
        assert all(q in instance.alternatives and q.factory_id == factory.id for q in projected.alternatives)
    feedback = coordinator.execute(assignment)
    assert feedback.Cmax > 0 and instance.to_json() == before


def test_masks_direct_feasible_factories_and_invalid_action_no_mutation():
    env = AllocationEnv(prepare_instance(pilot_config()))
    assert env.action_mask().tolist() == [True, False]
    before = env.observation().copy()
    with pytest.raises(ValueError):
        env.step(1)
    assert env.index == 0 and env.assignments == {} and np.array_equal(before, env.observation())
    _, mask, reward, done, feedback = env.step(0)
    assert mask.tolist() == [False, True] and reward == 0 and not done and feedback is None
    env.step(1)
    assert env.action_mask().all()


def test_reward_only_after_all_orders_actual_execution():
    env = AllocationEnv(parallel_instance())
    _, _, reward, done, _ = env.step(0)
    assert reward == 0 and not done
    obs, mask, reward, done, result = env.step(1)
    assert done and result.Cmax == 4 and reward == pytest.approx(-4 / 100)
    assert not mask.any() and not obs.any()
    with pytest.raises(ValueError):
        env.step(0)


def test_observation_includes_heterogeneity_and_assigned_load():
    env = AllocationEnv(prepare_instance(pilot_config()))
    assert env.observation().shape == (2, len(FEATURE_NAMES))
    assert env.observation()[0, FEATURE_NAMES.index('factory_workers')] != env.observation()[1, FEATURE_NAMES.index('factory_workers')]
    env.step(0)
    assert env.observation()[0, FEATURE_NAMES.index('assigned_orders')] > 0
    assert env.observation()[0, FEATURE_NAMES.index('assigned_work')] > 0


def test_cross_order_shared_objects_rejected_explicitly():
    i = parallel_instance()
    i = replace(i, stages=(i.stages[0], replace(i.stages[1], object_ids=('G1',))))
    with pytest.raises(ValueError, match='order-local'):
        FactoryCoordinator(i)


@pytest.mark.parametrize('kind', ['WORKER', 'ROBOT', 'STATION', 'OBJECT'])
def test_independent_checker_detects_each_overlap(kind):
    i = shared_fixture(kind)
    good = FactoryCoordinator(i).execute(FactoryAssignment((('O', 'F'),))).schedule
    assert check_schedule(i, good).valid
    bad_records = tuple(replace(r, start=0, end=2) if r.stage_id == 'B' else r for r in good.records)
    result = check_schedule(i, replace(good, records=bad_records))
    assert not result.valid and any(kind + '_OVERLAP' in s for s in result.issues)


@pytest.mark.parametrize('mutation,expected', [
    ('missing', 'STAGE_COVERAGE'), ('duplicate', 'STAGE_DUPLICATE'),
    ('assignment', 'ORDER_DUPLICATE'), ('wrong_factory', 'ORDER_FACTORY_MISMATCH'),
    ('not_complete', 'INSTANCE_OR_COMPLETION_MISMATCH'),
    ('future', 'NOT_ACTUALLY_COMPLETED_AT_OBSERVATION'),
    ('duration', 'TIME_DOMAIN_OR_DURATION'), ('unknown', 'STAGE_OR_ALTERNATIVE_UNKNOWN'),
])
def test_independent_checker_rejects_corrupt_records(mutation, expected):
    i = parallel_instance()
    schedule = FactoryCoordinator(i).execute(FactoryAssignment((('O1', 'F1'), ('O2', 'F2')))).schedule
    if mutation == 'missing':
        bad = replace(schedule, records=schedule.records[:1])
    elif mutation == 'duplicate':
        bad = replace(schedule, records=schedule.records + schedule.records[:1])
    elif mutation == 'assignment':
        bad = replace(schedule, assignments=FactoryAssignment(schedule.assignments.order_to_factory + (('O1', 'F1'),)))
    elif mutation == 'wrong_factory':
        bad = replace(schedule, assignments=FactoryAssignment((('O1', 'F2'), ('O2', 'F2'))))
    elif mutation == 'not_complete':
        bad = replace(schedule, complete=False)
    elif mutation == 'future':
        bad = replace(schedule, observed_time=0)
    elif mutation == 'duration':
        bad = replace(schedule, records=(replace(schedule.records[0], end=1), schedule.records[1]))
    else:
        bad = replace(schedule, records=(replace(schedule.records[0], chosen_alternative_id='unknown'), schedule.records[1]))
    result = check_schedule(i, bad)
    assert not result.valid and any(expected in s for s in result.issues)
    with pytest.raises(ValueError):
        result.require_valid()


def test_independent_checker_dag_is_not_engine_ready_cache():
    from engine.examples import dag_instance
    i = dag_instance()
    good = FactoryCoordinator(i).execute(FactoryAssignment((('O', 'F'),))).schedule
    bad = replace(good, records=tuple(replace(r, start=0, end=1) if r.stage_id == 'C' else r for r in good.records))
    assert any('DAG_PRECEDENCE' in e for e in check_schedule(i, bad).issues)
    # Verify that no engine/calendar implementation is called by the checker.
    source = inspect.getsource(check_schedule)
    assert 'get_legal_actions' not in source and 'ResourceCalendars' not in source


def test_failed_terminal_check_cannot_pay_reward_or_commit_assignment(monkeypatch):
    from validation.consistency import CheckResult
    import allocation.coordinator as module
    env = AllocationEnv(parallel_instance())
    env.step(0)
    before = env.observation().copy()
    monkeypatch.setattr(module, 'check_schedule', lambda *args: CheckResult(('injected_bad_schedule',), None))
    with pytest.raises(ValueError, match='consistency failed'):
        env.step(1)
    assert env.index == 1 and env.assignments == {'O1': 'F1'}
    assert env.feedback is None and np.array_equal(before, env.observation())


def test_full_checker_called_per_used_factory_and_global(monkeypatch):
    import allocation.coordinator as module
    original = module.check_schedule
    calls = []
    def checked(instance, schedule):
        calls.append(instance.id)
        return original(instance, schedule)
    monkeypatch.setattr(module, 'check_schedule', checked)
    FactoryCoordinator(parallel_instance()).execute(FactoryAssignment((('O1', 'F1'), ('O2', 'F2'))))
    assert calls == ['parallel@F1', 'parallel@F2', 'parallel']


def test_policy_uses_donor_classes_and_exact_zero_invalid_probability():
    policy = AllocationPolicy(dict(feature_dim=len(FEATURE_NAMES), hidden_dim=8))
    assert isinstance(policy.actor, MLPActor) and isinstance(policy.critic, MLPCritic)
    assert policy.actor.__class__.__module__ == 'third_party.fjsp_gnn_drl.mlp'
    obs = torch.zeros(3, 2, len(FEATURE_NAMES))
    mask = torch.tensor([[True, False], [False, True], [True, True]])
    probabilities = policy.distribution(obs, mask).probs
    assert torch.equal(probabilities[~mask], torch.zeros_like(probabilities[~mask]))
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(3))
    with pytest.raises(ValueError):
        policy.distribution(obs, torch.zeros_like(mask))


@pytest.mark.parametrize('samples', [1, 2, 8, 9])
def test_transplanted_ppo_update_small_and_divisible_minibatches(samples):
    seed_everything(3)
    cfg = pilot_config()
    params = cfg['ppo'] | dict(K_epochs=2, minibatch_size=8)
    agent = PPO(dict(feature_dim=len(FEATURE_NAMES), hidden_dim=8), params)
    counts = dict(actor=0, critic=0)
    def hook(name):
        def called(*args):
            counts[name] += 1
        return called
    agent.policy.actor.register_forward_hook(hook('actor'))
    agent.policy.critic.register_forward_hook(hook('critic'))
    memory = Memory()
    obs = np.zeros((2, len(FEATURE_NAMES)), dtype=np.float32)
    mask = np.ones(2, dtype=bool)
    for n in range(samples):
        action, lp = agent.policy_old.act(obs, mask)
        memory.add(obs, mask, action, lp, -0.3 - n * 0.01, True)
    result = agent.update(memory)
    assert np.isfinite(result['loss']) and result['critic_delta'] > 0
    assert result['optimizer_steps'] == 2 * ((samples + 7) // 8)
    assert counts['actor'] > 0 and counts['critic'] > 0  # Actual donor forward calls.
    assert all(torch.equal(v, agent.policy_old.state_dict()[k]) for k, v in agent.policy.state_dict().items())


def test_transplanted_loss_source_present():
    donor = (ROOT / 'third_party/fjsp_gnn_drl/PPO_model.py.reference.txt').read_text(encoding='utf-8')
    critical = '\n'.join(donor.splitlines()[431:438]).replace('i*minibatch_size:(i+1)*minibatch_size', 'start_idx:end_idx')
    adapted = (ROOT / 'upper/ppo.py').read_text(encoding='utf-8')
    assert critical in adapted


def test_training_and_inference_text_checkpoint(tmp_path):
    cfg = pilot_config() | dict(episodes=2, episodes_per_update=2, hidden_dim=8)
    summary = run_training(cfg, tmp_path / 'a')
    assert summary['actor_updated'] and summary['critic_updated']
    from upper.evaluate import evaluate
    result = evaluate(tmp_path / 'a/fixed_instance.json', tmp_path / 'a/policy.json', tmp_path / 'eval.json', episodes=1)
    assert result[0]['Cmax'] > 0
    summary2 = run_training(cfg, tmp_path / 'b')
    assert summary == summary2
    assert (tmp_path / 'a/episodes.json').read_bytes() == (tmp_path / 'b/episodes.json').read_bytes()
    assert (tmp_path / 'a/policy.json').read_bytes() == (tmp_path / 'b/policy.json').read_bytes()
    with pytest.raises(ValueError):
        load_policy(tmp_path / 'a/policy.json', 'wrong_instance', FEATURE_NAMES)
