"""RP1 quality-feature and real-feedback regression tests."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from allocation.coordinator import FactoryCoordinator
from engine.examples import wait_instance
from lower.quality import (QualityMAPPO, QualityMemory, QualityStationEnv,
                           QUALITY_FEATURE_VERSION, QL, quality_pack)
from lower.quality_examples import suites
from lower.quality_io import load_policy, parameters, save_policy
from lower.train import run_episode
from model import FactoryAssignment, load_instance
from upper.io import seed_everything
from validation.consistency import check_schedule


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def checkpoint(tmp_path):
    seed_everything(27)
    policy = QualityMAPPO(parameters(8), dict(advantage_mode="fixed_active_normalized", K_epochs=1,
                                           eps_clip=0.2, gamma=1.0, lr=8e-4, betas=(0.9, 0.999),
                                           entropy_coeff=0.005, A_coeff=1.0, vf_coeff=0.5,
                                           minibatch_size=64))
    path = tmp_path / "quality.json"
    instance = next(iter(suites()[0].values()))
    save_policy(path, policy.policy, parameters(8), [instance.digest])
    return path


def test_quality_observation_contains_rp1_features_and_masked_padding():
    instance = next(iter(suites()[0].values()))
    env = QualityStationEnv(instance)
    local, central, mask = env.observe()
    assert local.shape[1] == QL
    packed, padded = quality_pack(local, central, mask)
    assert packed.shape[0] == padded.shape[0]
    assert not padded[len(mask):].any()
    assert env.feature_version == QUALITY_FEATURE_VERSION


def test_quality_rollout_uses_real_eventenv_and_is_valid():
    instance = next(iter(suites()[0].values()))
    env = QualityStationEnv(instance)
    agent = QualityMAPPO(parameters(8), dict(advantage_mode="fixed_active_normalized", K_epochs=1,
                                            eps_clip=0.2, gamma=1.0, lr=8e-4, betas=(0.9, 0.999),
                                            entropy_coeff=0.005, A_coeff=1.0, vf_coeff=0.5,
                                            minibatch_size=64))
    result = run_episode(env, agent.policy, sample=False)
    assert result["valid"] and result["complete"]
    assert result["Cmax"] == max(r["end"] for r in result["schedule"]["records"])
    assert check_schedule(instance, env.event_env.get_schedule()).valid


def test_quality_mixed_size_memory_padding_and_real_update():
    seed_everything(31)
    agent = QualityMAPPO(parameters(8), dict(advantage_mode="fixed_active_normalized", K_epochs=1,
                                            eps_clip=0.2, gamma=1.0, lr=8e-4, betas=(0.9, 0.999),
                                            entropy_coeff=0.005, A_coeff=1.0, vf_coeff=0.5,
                                            minibatch_size=128))
    memory = QualityMemory()
    for episode, instance in enumerate(suites()[0].values(), 1):
        run_episode(QualityStationEnv(instance), agent.policy_old, memory=memory, episode_id=episode)
    padded = memory.padded()
    assert len({obs.shape[0] for obs in padded.observations}) == 1
    assert all(not mask[len(obs):].any() for obs, mask in zip(memory.observations, padded.masks))
    before = [p.detach().clone() for p in agent.policy.parameters()]
    update = agent.update(padded)
    assert update["actor_delta"] > 0 and update["critic_delta"] > 0
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.policy.parameters()))


def test_quality_checkpoint_structure_and_mapping_validation(checkpoint):
    env = QualityStationEnv(next(iter(suites()[0].values())))
    policy = load_policy(checkpoint, env)
    assert policy.actor.linears[0].in_features == QL
    env.candidates[env.agent_id] = tuple(reversed(env.candidates[env.agent_id]))
    with pytest.raises(ValueError, match="mapping"):
        load_policy(checkpoint, env)


@pytest.mark.parametrize("o3,o4", [("F1", "F1"), ("F1", "F2"), ("F2", "F1"), ("F2", "F2")])
def test_quality_checkpoint_runs_all_u1_allocations(checkpoint, o3, o4):
    instance = load_instance(ROOT / "reports/P4_C03_U1/train/fixed_instance.json")
    assignment = FactoryAssignment((("O1", "F1"), ("O2", "F2"), ("O3", o3), ("O4", o4)))
    feedback = FactoryCoordinator(instance, lower_policy="mappo", lower_checkpoint=checkpoint).execute(assignment)
    assert feedback.metrics["independent_validation"]
    assert check_schedule(instance, feedback.schedule).valid
    assert feedback.Cmax == max(run["Cmax"] for run in feedback.factory_runs.values())


@pytest.mark.parametrize("reserve,expected", [(False, 16), (True, 14)])
def test_quality_wrapper_preserves_wait14_wait16_paths(reserve, expected):
    env = QualityStationEnv(wait_instance())
    plan = [(0, "K1", "P")]
    plan += ([(4, "K1", "A_HR"), (7, "K1", "A_R"), (7, "K2", "B")] if reserve else
             [(0, "K2", "B"), (7, "K1", "A_HR"), (10, "K1", "A_R")])
    for _ in range(100):
        if env.terminated:
            break
        item = next((p for p in plan if p[:2] == (env.event_env.now, env.agent_id)), None)
        env.step(env.action_for_stage(item[2]) if item else 0)
        if item:
            plan.remove(item)
    assert not plan and env.result()["Cmax"] == expected and env.result()["valid"]
