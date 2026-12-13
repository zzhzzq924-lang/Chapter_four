import torch

from formal_benchmark.f7_runtime import make_agent
from formal_benchmark.f7_data import config
from formal_benchmark.f8_critic_pretrain import (actor_hash, critic_optimizer,
    collect_critic_trajectory, critic_pretrain_step, frozen_actor, pad_trajectory_rows,
    rebuild_joint_optimizer, remaining_return_target)
from lower.f3_release_policy import E, FEATURES, F3_PACKED_DIM
from formal_benchmark.f8_data import generate_training_fixture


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


def test_real_event_env_trajectory_has_padded_critic_targets():
    agent = make_agent("lower")
    trajectory = collect_critic_trajectory(agent, generate_training_fixture(seed=88101, orders=2, stations=1),
                                           "fixture:det", sample=False)
    assert trajectory["rows"] and trajectory["Cmax"] >= 0
    assert all("target" in row and row["terminal"] in (True, False) for row in trajectory["rows"])


def test_padding_and_joint_optimizer_use_f8_learning_rate():
    a = make_agent("lower")
    rows = [[{"obs": torch.zeros((2, F3_PACKED_DIM)).numpy(), "mask": [True, False], "target": -1}],
            [{"obs": torch.zeros((3, F3_PACKED_DIM)).numpy(), "mask": [True, False, False], "target": -1}]]
    padded = pad_trajectory_rows(rows)
    assert all(len(row["obs"]) == 3 and not row["mask"][-1] for row in padded)
    for p in a.policy.actor.parameters():
        p.requires_grad_(False)
    rebuild_joint_optimizer(a)
    assert all(p.requires_grad for p in a.policy.actor.parameters())
    assert {group["lr"] for group in a.optimizer.param_groups} == {.0002}

