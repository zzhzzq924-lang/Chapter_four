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


def pad_trajectory_rows(trajectories):
    """Pad variable candidate sets while keeping padding illegal."""
    if not trajectories:
        raise ValueError("at least one trajectory is required")
    width = max(len(row["obs"]) for trajectory in trajectories for row in trajectory)
    output = []
    for trajectory in trajectories:
        for row in trajectory:
            obs = torch.as_tensor(row["obs"], dtype=torch.float32)
            mask = torch.as_tensor(row["mask"], dtype=torch.bool)
            if obs.ndim != 2 or len(mask) != len(obs):
                raise ValueError("trajectory observation/mask mismatch")
            padded_obs = torch.zeros((width, obs.shape[-1]), dtype=torch.float32)
            padded_mask = torch.zeros(width, dtype=torch.bool)
            padded_obs[:len(obs)] = obs; padded_mask[:len(mask)] = mask
            output.append(dict(row, obs=padded_obs, mask=padded_mask))
    return output


def collect_critic_trajectory(agent, instance, rollout_id, *, sample=False, seed=None):
    """Collect one complete real F7 event-environment trajectory.

    ``instance`` is supplied by the caller so this function cannot silently
    read the formal bank during fixture tests or code review.
    """
    from lower.f7_release_env import F7ReleaseStationEnv
    from lower.f3_release_policy import release_pack
    env = F7ReleaseStationEnv(instance)
    policy = agent.policy_old
    if seed is not None:
        torch_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
    rows, rewards, times, terminals = [], [], [], []
    try:
        for _ in range(len(env.station_ids) * (3 * len(instance.stages) + len(instance.orders) + 5)):
            local, central, mask = env.observe()
            packed, legal = release_pack(local, central, mask)
            action, _ = policy.act(local, mask, sample=sample)
            reward, done, info = env.step(action)
            rows.append(dict(obs=packed.numpy(), mask=legal.numpy(), action=int(action),
                             reward=float(reward), time=float(info["time"]),
                             next_time=float(info["next_time"]), terminal=bool(done),
                             rollout_id=rollout_id, physical_step=bool(action or info["dt"] > 0)))
            rewards.append(float(reward)); times.append(float(info["time"])); terminals.append(bool(done))
            if done:
                break
        if not env.terminated:
            raise RuntimeError("Critic trajectory did not complete")
        target = remaining_return_target(rewards, terminals, time=times,
                                         final_cmax=env.event_env.now, scale=env.reward_scale)
        for row, value in zip(rows, target):
            row["target"] = float(value)
        return dict(rollout_id=rollout_id, rows=rows, Cmax=env.event_env.now,
                    scale=env.reward_scale, schedule=env.event_env.get_schedule().to_dict())
    finally:
        if seed is not None:
            torch.random.set_rng_state(torch_state)


def collect_critic_trajectories(agent, instances, seed):
    """Two real trajectories per supplied training instance (deterministic and
    fixed-seed sampled), yielding 360 rows when the caller supplies 180 items.
    """
    trajectories = []
    for index, instance in enumerate(instances):
        trajectories.append(collect_critic_trajectory(agent, instance, f"{index}:det", sample=False))
        trajectories.append(collect_critic_trajectory(agent, instance, f"{index}:sample", sample=True,
                                                      seed=seed + 100003 + index))
    return trajectories


def pretrain_critic(agent, train_trajectories, validation_trajectories, *, epochs=10,
                    batch_size=128, lr=.0003, checkpoint_dir=None,
                    protocol_sha="", actor_sha_value=None):
    """Run the independent ten-epoch Critic calibration on supplied data."""
    if epochs != 10 or batch_size != 128:
        raise ValueError("F8 Critic calibration is fixed at 10 epochs and batch128")
    rows = pad_trajectory_rows(train_trajectories)
    val_rows = pad_trajectory_rows(validation_trajectories)
    policy = agent.policy
    actor_sha_value = actor_sha_value or actor_hash(policy)
    before = actor_hash(policy)
    with frozen_actor(policy):
        optimizer = critic_optimizer(agent, lr=lr)
        logs, validation = [], []
        def score(items):
            with torch.no_grad():
                values = _values(agent, torch.stack([r["obs"] for r in items]),
                                 torch.stack([r["mask"] for r in items]))
                target = torch.tensor([r["target"] for r in items], dtype=torch.float32)
                return float(torch.nn.functional.mse_loss(values, target))
        validation.append(dict(epoch=0, mse=score(val_rows)))
        best = validation[0]["mse"]; best_epoch = 0
        for epoch in range(1, epochs + 1):
            epoch_rows = rows
            for offset in range(0, len(epoch_rows), batch_size):
                critic_pretrain_step(agent, epoch_rows[offset:offset + batch_size], optimizer)
            loss = score(epoch_rows); row = dict(epoch=epoch, mse=loss)
            logs.append(row)
            if epoch in (5, 10):
                val = dict(epoch=epoch, mse=score(val_rows)); validation.append(val)
                if val["mse"] < best:
                    best, best_epoch = val["mse"], epoch
                    if checkpoint_dir:
                        payload = checkpoint_payload(agent, optimizer, epoch=epoch, best_mse=best,
                                                     protocol_sha=protocol_sha, actor_sha=actor_sha_value)
                        atomic_save(payload, Path(checkpoint_dir) / "critic_best.pt")
        if actor_hash(policy) != before or actor_hash(policy) != actor_sha_value:
            raise AssertionError("Critic calibration changed the frozen Actor")
    return dict(epochs=epochs, train_rows=len(rows), validation=validation, logs=logs,
                best_mse=best, best_epoch=best_epoch, actor_sha_before=before,
                actor_sha_after=actor_hash(policy))


def rebuild_joint_optimizer(agent, *, lr=.0002, betas=(.9, .999)):
    """Unfreeze Actor and rebuild the joint PPO Adam after calibration."""
    if lr != .0002:
        raise ValueError("F8 lower joint learning rate must be exactly 0.0002")
    for parameter in agent.policy.parameters():
        parameter.requires_grad_(True)
    agent.policy.train()
    agent.policy_old.load_state_dict(agent.policy.state_dict())
    agent.lr = lr
    agent.optimizer = torch.optim.Adam(agent.policy.parameters(), lr=lr, betas=betas)
    if any(group["lr"] != .0002 for group in agent.optimizer.param_groups):
        raise AssertionError("F8 joint PPO optimizer was not rebuilt at lr=.0002")
    return agent
