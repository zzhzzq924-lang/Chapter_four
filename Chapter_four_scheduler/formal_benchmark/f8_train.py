"""F8 future formal training orchestration.

All functions require caller-supplied frozen instances and output directories;
the guarded command is the only place that may choose to call them.  Nothing
in this module is imported by the F7 runners.
"""
from pathlib import Path
import json, random, time
import numpy as np
import torch

from upper.io import seed_everything
from upper.f7_gae import F7Memory
from .f7_data import config as f7_config, write
from .f7_runtime import (initialize, load_agent, make_agent, save_agent,
                         tensor_hash, local_rollout, upper_rollout, FactoryCache,
                         rng_state, restore_rng)
from .f8_config import LOWER_LEARNING_RATE, CRITIC_LEARNING_RATE
from .f8_critic_pretrain import (actor_hash, collect_critic_trajectories,
    pretrain_critic, rebuild_joint_optimizer)
from .f8_experts import generate_real_experts


def lower_train_config():
    cfg = dict(f7_config("lower"))
    cfg["lr"] = LOWER_LEARNING_RATE
    return cfg


def _save_resume(agent, path, state, protocol_sha=""):
    payload = dict(format="f8-lower-resume-v1", state=state,
                   policy=agent.policy.state_dict(), policy_old=agent.policy_old.state_dict(),
                   optimizer=agent.optimizer.state_dict(), rng=rng_state(),
                   protocol_sha=protocol_sha)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part"); torch.save(payload, temp); temp.replace(path)


def _restore_resume(agent, path, protocol_sha=""):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if raw.get("format") != "f8-lower-resume-v1" or raw.get("protocol_sha") != protocol_sha:
        raise ValueError("F8 lower resume mismatch")
    agent.policy.load_state_dict(raw["policy"]); agent.policy_old.load_state_dict(raw["policy_old"])
    agent.optimizer.load_state_dict(raw["optimizer"]); restore_rng(raw["rng"])
    return raw["state"]


def train_lower_f8(seed, training_instances, validation_trajectories, *, output_dir,
                   validation_fn, budget=18000, protocol_sha=""):
    """Critic-calibrate then train the shared lower MAPPO on real rollouts."""
    if not training_instances or validation_fn is None:
        raise ValueError("F8 lower training requires explicit instances and validator")
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    agent, initialization = initialize("lower", seed)
    # Formal calibration uses exactly two rollouts per supplied training item.
    trajectories = collect_critic_trajectories(agent, training_instances, seed)
    actor_before = actor_hash(agent.policy)
    calibration = pretrain_critic(agent, trajectories, validation_trajectories,
                                  epochs=10, batch_size=128, lr=CRITIC_LEARNING_RATE,
                                  checkpoint_dir=output_dir, protocol_sha=protocol_sha,
                                  actor_sha_value=actor_before)
    rebuild_joint_optimizer(agent, lr=LOWER_LEARNING_RATE,
                            betas=tuple(f7_config("lower")["betas"]))
    if any(group["lr"] != LOWER_LEARNING_RATE for group in agent.optimizer.param_groups):
        raise AssertionError("F8 joint optimizer learning rate mismatch")
    save_agent(agent, output_dir / "initial.pt", "lower", point=0,
               calibration_best_epoch=calibration["best_epoch"])
    best_score = float("inf"); best_point = 0
    memory = F7Memory(); state = dict(seed=seed, point=0, episode=0, updates=[], validation=[],
                                      best_score=best_score, best_point=best_point,
                                      calibration=calibration, initialization=initialization)
    order = list(range(len(training_instances))); rng = random.Random(seed + 8100)
    started = time.perf_counter()
    while state["point"] < budget or state["episode"] < len(training_instances):
        rng.shuffle(order)
        for index in order:
            result = local_rollout(agent, training_instances[index], True, memory, state["episode"] + 1)
            state["episode"] += 1; state["point"] += result["counts"]["physical"]
            if state["point"] >= budget and state["episode"] >= len(training_instances):
                break
        if len(memory.rewards):
            state["updates"].append(dict(point=state["point"], **agent.update(memory))); memory = F7Memory()
        if state["point"] >= budget:
            score = float(validation_fn(agent))
            state["validation"].append(dict(point=state["point"], mean=score))
            if score < best_score:
                best_score, best_point = score, state["point"]
                state["best_score"], state["best_point"] = best_score, best_point
                save_agent(agent, output_dir / "best.pt", "lower", point=best_point,
                           validation_mean=best_score)
            break
    save_agent(agent, output_dir / "final.pt", "lower", point=state["point"])
    state.update(seconds=time.perf_counter() - started, actual_physical=state["point"],
                 actor_sha_before=actor_before, actor_sha_after=actor_hash(agent.policy),
                 learning_rate=agent.optimizer.param_groups[0]["lr"])
    write(output_dir / "complete.json", state)
    return state


def pretrain_upper_f8(seed, parents, lower, lower_sha, *, output_dir, validation_fn):
    """Generate real diversified experts and run ten BC epochs."""
    if len(parents) != 60:
        raise ValueError("F8 upper expert set must contain exactly 60 training parents")
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    trajectories, examples, manifest = generate_real_experts(parents, lower, lower_sha, seed)
    write(output_dir / "expert_manifest.json", manifest)
    agent, initialization = initialize("upper", seed)
    save_agent(agent, output_dir / "initial.pt", "upper", point=0, lower_sha=lower_sha)
    observations = torch.tensor(np.asarray([row["obs"] for row in examples]), dtype=torch.float32)
    masks = torch.tensor(np.asarray([row["mask"] for row in examples]), dtype=torch.bool)
    actions = torch.tensor([row["teacher_action"] for row in examples], dtype=torch.long)
    targets = torch.tensor([row["target"] for row in examples], dtype=torch.float32)
    optimizer = torch.optim.Adam(agent.policy.parameters(), lr=.0003)
    validation = [{"epoch": 0, "mean": float(validation_fn(agent, lower, lower_sha))}]
    best = validation[0]["mean"]; best_epoch = 0
    for epoch in range(1, 11):
        for start in range(0, len(actions), 64):
            end = min(start + 64, len(actions)); lp, value, ent = agent.policy.evaluate(
                observations[start:end], masks[start:end], actions[start:end])
            active = masks[start:end].sum(1) > 1
            actor = -lp[active].mean() if active.any() else lp.sum() * 0
            loss = actor + .5 * torch.nn.functional.mse_loss(value, targets[start:end]) - .01 * ent.mean()
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), .5); optimizer.step()
        agent.policy_old.load_state_dict(agent.policy.state_dict())
        if epoch in (5, 10):
            score = float(validation_fn(agent, lower, lower_sha)); validation.append({"epoch": epoch, "mean": score})
            if score < best:
                best, best_epoch = score, epoch
                save_agent(agent, output_dir / "pretrain_best.pt", "upper", point=epoch, lower_sha=lower_sha)
        save_agent(agent, output_dir / f"bc_epoch_{epoch:02d}.pt", "upper", point=epoch, lower_sha=lower_sha)
    if not (output_dir / "pretrain_best.pt").exists():
        save_agent(agent, output_dir / "pretrain_best.pt", "upper", point=best_epoch, lower_sha=lower_sha)
    write(output_dir / "pretrain_complete.json", dict(seed=seed, trajectories=len(trajectories),
         examples=len(examples), best_epoch=best_epoch, best_score=best,
         validation=validation, initialization=initialization, lower_sha=lower_sha))
    return agent, trajectories, examples


def train_upper_f8(seed, parents, lower, lower_sha, *, output_dir, validation_fn, episodes=600):
    """Run the F7 upper PPO loop against the supplied frozen F8 lower policy."""
    if episodes != 600 or len(parents) != 60:
        raise ValueError("F8 upper budget is fixed at 600 episodes over 60 parents")
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    agent = load_agent(output_dir / "pretrain_best.pt", "upper")
    cache = FactoryCache(lower, lower_sha); memory = F7Memory(); rng = random.Random(seed + 8200)
    keys = list(range(len(parents))); logs = []; updates = []; best = float("inf"); best_ep = 0
    validation = [{"episode": 0, "mean": float(validation_fn(agent, lower, lower_sha))}]
    for episode in range(1, episodes + 1):
        if (episode - 1) % len(keys) == 0:
            rng.shuffle(keys)
        result = upper_rollout(agent, lower, parents[keys[(episode - 1) % len(keys)]], lower_sha,
                               True, memory, episode, cache)
        logs.append(dict(episode=episode, Cmax=result["Cmax"]))
        if episode % 12 == 0:
            updates.append(dict(episode=episode, **agent.update(memory))); memory = F7Memory()
        if episode % 60 == 0:
            score = float(validation_fn(agent, lower, lower_sha)); validation.append({"episode": episode, "mean": score})
            if score < best:
                best, best_ep = score, episode
                save_agent(agent, output_dir / "rl_best.pt", "upper", point=episode, lower_sha=lower_sha)
    save_agent(agent, output_dir / "final.pt", "upper", point=episodes, lower_sha=lower_sha)
    write(output_dir / "complete.json", dict(seed=seed, episodes=episodes, logs=logs, updates=updates,
         validation=validation, best_score=best, best_episode=best_ep, lower_sha=lower_sha,
         cache_hits=cache.hits, trial_executions=cache.executions))
    return agent
