"""F8 Critic-only calibration primitives.

The public functions operate on supplied fixture trajectories.  They do not
load the formal F7/F8 banks and do not create checkpoints unless called by a
future explicitly authorized training stage.
"""
from contextlib import contextmanager
from pathlib import Path
import copy
import hashlib
import json
import os
import torch


def actor_hash(policy):
    h = hashlib.sha256()
    for name, value in sorted(policy.state_dict().items()):
        if name.startswith("actor."):
            h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def frozen_actor(policy):
    params = list(policy.actor.parameters())
    old = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)
        policy.eval()
        yield
    finally:
        for p, flag in zip(params, old):
            p.requires_grad_(flag)


def remaining_return_target(rewards, terminal, *, time=None, final_cmax=None, scale=None):
    """Compute reward-to-go and optionally check the physical Cmax identity."""
    if len(rewards) != len(terminal) or not rewards or not terminal[-1]:
        raise ValueError("complete trajectory required")
    result = [0.0] * len(rewards); running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running += float(rewards[i]); result[i] = running
    if time is not None and final_cmax is not None and scale is not None:
        if len(time) != len(rewards) or scale <= 0:
            raise ValueError("time/scale mismatch")
        for got, now in zip(result, time):
            expected = -(float(final_cmax) - float(now)) / float(scale)
            if abs(got - expected) > 1e-6:
                raise ValueError("Critic target does not match remaining physical return")
    return result


def _values(agent, observations, masks):
    """Call the lower central Critic without requiring a legal action tensor."""
    policy = agent.policy if hasattr(agent, "policy") else agent
    packed = torch.as_tensor(observations, dtype=torch.float32)
    legal = torch.as_tensor(masks, dtype=torch.bool)
    # ReleasePolicy critic consumes central tokens/context packed after local features.
    from lower.f3_release_policy import FEATURES, E
    st = len(FEATURES)
    tokens = packed[:, :, st:st + E]
    present = packed[:, :, st + E] > .5
    context = packed[:, 0, st + E + 1:]
    return policy.critic(tokens, present, context).reshape(-1)


def critic_optimizer(agent, lr=0.0003):
    policy = agent.policy if hasattr(agent, "policy") else agent
    if any(p.requires_grad for p in policy.actor.parameters()):
        # Freezing is a phase property; refusing here prevents accidental
        # inclusion of Actor parameters in the calibration optimizer.
        raise ValueError("Actor must be frozen before creating Critic optimizer")
    return torch.optim.Adam(policy.critic.parameters(), lr=lr)


def critic_pretrain_step(agent, rows, optimizer):
    """One finite MSE update over supplied fixture rows."""
    if not rows:
        raise ValueError("critic calibration needs at least one trajectory row")
    policy = agent.policy if hasattr(agent, "policy") else agent
    if any(p.requires_grad for p in policy.actor.parameters()):
        raise ValueError("Actor is not frozen")
    obs = torch.stack([torch.as_tensor(row["obs"], dtype=torch.float32) for row in rows])
    masks = torch.stack([torch.as_tensor(row["mask"], dtype=torch.bool) for row in rows])
    target = torch.as_tensor([row["target"] for row in rows], dtype=torch.float32)
    value = _values(agent, obs, masks)
    loss = torch.nn.functional.mse_loss(value, target)
    optimizer.zero_grad(); loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.0)
    if not torch.isfinite(grad):
        raise FloatingPointError("nonfinite Critic gradient")
    optimizer.step()
    return {"loss": float(loss.detach()), "grad_norm": float(grad), "actor_hash": actor_hash(policy)}


def checkpoint_payload(agent, optimizer, *, epoch, best_mse, protocol_sha, actor_sha):
    policy = agent.policy if hasattr(agent, "policy") else agent
    return dict(format="f8-critic-calibration-v1", epoch=int(epoch), best_mse=float(best_mse),
                protocol_sha=protocol_sha, actor_sha=actor_sha,
                policy=copy.deepcopy(policy.state_dict()), optimizer=optimizer.state_dict())


def atomic_save(payload, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    torch.save(payload, temp); os.replace(temp, path)


def resume_or_none(path, *, protocol_sha, actor_sha):
    path = Path(path)
    if not path.exists():
        return None
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if raw.get("format") != "f8-critic-calibration-v1":
        raise ValueError("Invalid F8 Critic resume format")
    if raw.get("protocol_sha") != protocol_sha or raw.get("actor_sha") != actor_sha:
        raise ValueError("F8 Critic resume protocol/Actor mismatch")
    return raw


def preserve_best(path, payload, *, score, old_score=float("inf")):
    """Save only an improved (or equal-earlier) best checkpoint."""
    if score <= old_score:
        atomic_save(payload, path)
        return True
    return False
