import torch

from formal_benchmark.f7_runtime import make_agent
from formal_benchmark.f8_critic_pretrain import (actor_hash, atomic_save,
    checkpoint_payload, preserve_best, resume_or_none)


def test_critic_resume_and_best_are_atomic(tmp_path):
    agent = make_agent("lower")
    for p in agent.policy.actor.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(agent.policy.critic.parameters(), lr=.0003)
    sha = actor_hash(agent.policy)
    payload = checkpoint_payload(agent, optimizer, epoch=5, best_mse=2.,
                                 protocol_sha="protocol", actor_sha=sha)
    path = tmp_path / "best.pt"
    assert preserve_best(path, payload, score=2.)
    original = path.read_bytes()
    assert not preserve_best(path, dict(payload, epoch=6), score=3., old_score=2.)
    assert path.read_bytes() == original
    resume = tmp_path / "resume.pt"
    atomic_save(payload, resume)
    assert resume_or_none(resume, protocol_sha="protocol", actor_sha=sha)["epoch"] == 5


def test_resume_mismatch_fails_closed(tmp_path):
    agent = make_agent("lower")
    for p in agent.policy.actor.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(agent.policy.critic.parameters(), lr=.0003)
    sha = actor_hash(agent.policy)
    payload = checkpoint_payload(agent, optimizer, epoch=5, best_mse=2., protocol_sha="p", actor_sha=sha)
    path = tmp_path / "resume.pt"; atomic_save(payload, path)
    import pytest
    with pytest.raises(ValueError, match="mismatch"):
        resume_or_none(path, protocol_sha="wrong", actor_sha=sha)

