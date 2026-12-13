import torch

from formal_benchmark.f7_runtime import make_agent
from formal_benchmark.f7_data import config
from formal_benchmark.f8_critic_pretrain import (actor_hash, critic_optimizer,
    critic_pretrain_step, frozen_actor, remaining_return_target)
from lower.f3_release_policy import E, FEATURES, F3_PACKED_DIM


def test_remaining_target_matches_physical_cmax():
    assert remaining_return_target([-2, -3], [False, True], time=[0, 2], final_cmax=5, scale=1) == [-5.0, -3.0]


def test_critic_only_step_freezes_actor_and_updates_critic():
    agent = make_agent("lower")
    before = actor_hash(agent.policy)
    obs = torch.zeros((2, 3, F3_PACKED_DIM))
    # One present token and a deterministic legal action mask per row.
    obs[:, 0, len(FEATURES) + E] = 1
    masks = torch.tensor([[True, False, False], [True, False, False]])
    rows = [{"obs": obs[i].numpy(), "mask": masks[i].numpy(), "target": -1.0 - i} for i in range(2)]
    critic_before = [p.detach().clone() for p in agent.policy.critic.parameters()]
    with frozen_actor(agent.policy):
        optimizer = critic_optimizer(agent, lr=0.0003)
        result = critic_pretrain_step(agent, rows, optimizer)
    assert result["actor_hash"] == before
    assert actor_hash(agent.policy) == before
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, agent.policy.critic.parameters()))

