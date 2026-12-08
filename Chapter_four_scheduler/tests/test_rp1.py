"""RP1 advantage timing, return boundaries and actual checkpoint diagnostics."""

import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from model import load_instance
from upper.env import FEATURE_NAMES
from upper.io import load_policy, seed_everything
from upper.ppo import Memory, PPO, frozen_active_advantages
from upper.rp1 import decision_states, enumerate_allocations, greedy_feedback, probe, run_seed

ROOT = Path(__file__).resolve().parents[1]


def params(mode='fixed_active_normalized'):
    p = json.loads((ROOT / 'configs/u1_small.json').read_text(encoding='utf-8'))['ppo']
    return p | dict(advantage_mode=mode, K_epochs=2, minibatch_size=2)


def test_active_advantage_freeze_normalization_and_forced_exclusion():
    returns = torch.tensor([-0.2, -0.4, 100.0], requires_grad=True)
    values = torch.tensor([0.1, 0.1, -100.0], requires_grad=True)
    actual = frozen_active_advantages(returns, values, torch.tensor([True, True, False]))
    assert not actual.requires_grad
    assert torch.allclose(actual, torch.tensor([1., -1., 0.]), atol=1e-6)
    values.data.add_(100)
    assert torch.allclose(actual, torch.tensor([1., -1., 0.]), atol=1e-6)


@pytest.mark.parametrize('active', [[False, False], [True, False], [True, True]])
def test_degenerate_advantages_never_nan_or_singleton_erasure(active):
    a = frozen_active_advantages(torch.tensor([0.5, 0.5]), torch.tensor([0.2, 0.2]), torch.tensor(active))
    assert torch.isfinite(a).all()
    if any(active):
        assert torch.allclose(a[torch.tensor(active)], torch.tensor(0.3))
    assert (a[~torch.tensor(active)] == 0).all()


def make_buffer(agent, forced=False):
    memory = Memory()
    obs = np.zeros((2, len(FEATURE_NAMES)), dtype=np.float32)
    mask = np.array([True, not forced])
    for reward, done in [(0., False), (-0.2, True), (0., False), (-0.4, True)]:
        action, logp = agent.policy_old.act(obs, mask)
        memory.add(obs, mask, action, logp, reward, done)
    return memory


def test_mc_returns_respect_episode_boundaries_and_fixed_snapshot():
    seed_everything(5)
    agent = PPO(dict(feature_dim=len(FEATURE_NAMES), hidden_dim=8), params())
    memory = make_buffer(agent)
    with torch.no_grad():
        _, v, _ = agent.policy_old.evaluate(torch.stack(memory.observations), torch.stack(memory.masks), torch.tensor(memory.action_indexes))
    expected = frozen_active_advantages(torch.tensor([-0.2, -0.2, -0.4, -0.4]), v, torch.ones(4, dtype=torch.bool))
    result = agent.update(memory)
    assert result['return_values'] == pytest.approx([-0.2, -0.2, -0.4, -0.4])
    assert result['fixed_advantages'] == pytest.approx(expected.tolist())
    assert result['active_samples'] == 4 and result['actor_grad_norm_mean'] > 0
    assert result['maximum_value_drift_during_update'] > 0


def test_forced_only_batch_updates_critic_not_actor():
    seed_everything(5)
    agent = PPO(dict(feature_dim=len(FEATURE_NAMES), hidden_dim=8), params())
    result = agent.update(make_buffer(agent, forced=True))
    assert result['active_samples'] == 0 and result['actor_delta'] == 0
    assert result['critic_delta'] > 0 and result['actor_grad_norm_mean'] == 0


def test_legacy_default_is_reproducible_compatibility_path():
    p = params('legacy')
    p.pop('advantage_mode')
    seed_everything(7)
    first = PPO(dict(feature_dim=len(FEATURE_NAMES), hidden_dim=8), p)
    memory = make_buffer(first)
    seed_everything(7)
    second = PPO(dict(feature_dim=len(FEATURE_NAMES), hidden_dim=8), p | dict(advantage_mode='legacy'))
    first.update(memory)
    second.update(memory)
    assert all(torch.equal(v, second.policy.state_dict()[k]) for k,v in first.policy.state_dict().items())


def test_unknown_advantage_mode_rejected():
    with pytest.raises(ValueError, match='advantage mode'):
        PPO(dict(feature_dim=len(FEATURE_NAMES), hidden_dim=8), params('unknown'))


def fixed_instance():
    return load_instance(ROOT / 'reports/P4_C03_U1/train/fixed_instance.json')


def test_four_actual_coordinator_executions_match_fixture():
    oracle = enumerate_allocations(fixed_instance())
    table = {(r['assignments']['O3'], r['assignments']['O4']): r['Cmax'] for r in oracle}
    assert table == {('F1','F1'):84, ('F1','F2'):74, ('F2','F1'):61, ('F2','F2'):86}
    assert all(not r['consistency_issues'] and r['schedule']['complete'] for r in oracle)


def test_probes_are_conditional_and_do_not_change_policy_or_action_rng():
    instance = fixed_instance()
    states = decision_states(instance)
    oracle = enumerate_allocations(instance)
    seed_everything(1)
    agent = PPO(dict(feature_dim=len(FEATURE_NAMES), hidden_dim=8), params())
    state = torch.get_rng_state().clone()
    before = {k:v.clone() for k,v in agent.policy.state_dict().items()}
    p = probe(agent.policy, states, oracle)
    greedy_feedback(instance, agent.policy)
    assert torch.equal(state, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k,v in agent.policy.state_dict().items())
    assert set(p) == {'O3', 'O4_after_F1', 'O4_after_F2'}
    assert not np.array_equal(states['O4_after_F1'][0], states['O4_after_F2'][0])
    for row in p.values():
        assert sum(row['probabilities']) == pytest.approx(1)
        assert -86/327 <= row['expected_return_under_policy'] <= -61/327


def test_rp1_logs_every_update_and_saved_checkpoints_are_executable(tmp_path):
    config = dict(episodes=2, episodes_per_update=1, ppo=params())
    instance = fixed_instance()
    summary = run_seed(instance, config, 11, tmp_path, enumerate_allocations(instance))
    records = json.loads((tmp_path/'checkpoints.json').read_text(encoding='utf-8'))
    assert [r['episode'] for r in records] == [1,2]
    assert all(r['greedy_Cmax'] in [61,74,84,86] for r in records)
    for name, expected in [('best_policy',summary['best_checkpoint_Cmax']), ('final_policy',summary['final_greedy_Cmax'])]:
        policy=load_policy(tmp_path/(name+'.json'),instance.digest,FEATURE_NAMES)
        assert greedy_feedback(instance,policy).Cmax == expected
    # Training API accepts memory only, not oracle targets/optimal factory labels.
    assert list(inspect.signature(PPO.update).parameters) == ['self','memory']
