"""H1 hierarchical feedback training with a frozen RP1 lower policy.

The lower checkpoint is loaded only for real FactoryCoordinator/EventEnv
execution.  No four-allocation result is consulted during rollouts or PPO
updates; the post-hoc allocation table is written only for audit.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from allocation.coordinator import FactoryCoordinator
from model import FactoryAssignment, load_instance
from upper.env import AllocationEnv, FEATURE_NAMES
from upper.io import load_policy, save_checkpoint, seed_everything, write_json
from upper.ppo import Memory, PPO
from lower.quality_io import sha256 as quality_sha256


MODEL_PARAS = dict(feature_dim=len(FEATURE_NAMES), hidden_dim=32, device="cpu")


def feedback_dict(feedback):
    return dict(Cmax=feedback.Cmax, schedule=feedback.schedule.to_dict(), metrics=feedback.metrics,
                factories=feedback.factory_runs, consistency_issues=list(feedback.consistency_issues),
                consistent=not feedback.consistency_issues)


def rollout(instance, lower_checkpoint, policy, *, sample, memory=None, env=None):
    if env is None:
        env = AllocationEnv(instance, lower_policy="mappo", lower_checkpoint=lower_checkpoint)
    obs, mask = env.reset()
    total = 0.0
    transitions = []
    while not env.terminated:
        order_id = env.orders[env.index].id
        action, logprob = policy.act(obs, mask, sample=sample)
        next_obs, next_mask, reward, done, feedback = env.step(action)
        if memory is not None:
            memory.add(obs, mask, action, logprob, reward, done)
        transitions.append(dict(order_id=order_id, factory_id=env.factory_ids[action], action=action,
                                mask=mask.tolist(), logprob=logprob, reward=reward))
        total += reward
        obs, mask = next_obs, next_mask
    if feedback is None or not np.isclose(total, -feedback.Cmax / env.reward_scale):
        raise RuntimeError("H1 rollout did not use the real terminal Cmax reward")
    return feedback, dict(assignments=dict(env.assignments), Cmax=feedback.Cmax, reward=total,
                          consistent=not feedback.consistency_issues, transitions=transitions,
                          schedule=feedback.schedule.to_dict(), metrics=feedback.metrics,
                          factory_Cmax={k: v["Cmax"] for k, v in feedback.factory_runs.items()})


def probe_policy(instance, lower_checkpoint, policy):
    """Record probabilities/value at O3 and each reachable O4 state only."""
    result = {}
    for branch in (None, "F1", "F2"):
        env = AllocationEnv(instance, lower_policy="mappo", lower_checkpoint=lower_checkpoint)
        env.reset()
        env.step(env.factory_ids.index("F1"))
        env.step(env.factory_ids.index("F2"))
        if branch is not None:
            env.step(env.factory_ids.index(branch))
        obs, mask = env.observation(), env.action_mask()
        x, m = torch.as_tensor(obs).unsqueeze(0), torch.as_tensor(mask).unsqueeze(0)
        with torch.no_grad():
            dist = policy.distribution(x, m)
            action = dist.probs.argmax(dim=1)
            _, value, _ = policy.evaluate(x, m, action)
        result["O3" if branch is None else "O4_after_" + branch] = dict(
            probabilities=dist.probs[0].tolist(), critic_value=float(value[0]), entropy=float(dist.entropy()[0]),
            legal_factories=[env.factory_ids[i] for i, valid in enumerate(mask) if valid])
    return result


def allocation_audit(instance, lower_checkpoint, output):
    """Post-hoc audit table; never passed to rollout or PPO.update."""
    rows = []
    for o3 in ("F1", "F2"):
        for o4 in ("F1", "F2"):
            assignment = FactoryAssignment((("O1", "F1"), ("O2", "F2"), ("O3", o3), ("O4", o4)))
            coordinator = FactoryCoordinator(instance, lower_policy="mappo", lower_checkpoint=lower_checkpoint)
            feedback = coordinator.execute(assignment)
            rows.append(dict(O3=o3, O4=o4, Cmax=feedback.Cmax, valid=not feedback.consistency_issues,
                             feedback=feedback_dict(feedback)))
    write_json(Path(output) / "oracle_executions.json", rows)
    return rows


def make_agent(config, init_mode, init_checkpoint, instance):
    agent = PPO(MODEL_PARAS, config["ppo"])
    if init_mode == "finetune":
        if not init_checkpoint:
            raise ValueError("finetune requires an RP1 upper checkpoint")
        source = load_policy(init_checkpoint, instance.digest, FEATURE_NAMES)
        agent.policy.load_state_dict(source.state_dict())
        agent.policy_old.load_state_dict(source.state_dict())
    return agent


def train_one(instance, lower_checkpoint, init_mode, init_checkpoint, config, upper_seed, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    seed_everything(upper_seed)
    lower_before = quality_sha256(lower_checkpoint)
    agent = make_agent(config, init_mode, init_checkpoint, instance)
    env = AllocationEnv(instance, lower_policy="mappo", lower_checkpoint=lower_checkpoint)
    initial_feedback, initial = rollout(instance, lower_checkpoint, agent.policy, sample=False, env=env)
    save_checkpoint(output / "initial_policy.json", agent, MODEL_PARAS, instance.digest, FEATURE_NAMES)
    write_json(output / "initial_execution.json", feedback_dict(initial_feedback) | {"rollout": initial})
    write_json(output / "initial_probes.json", probe_policy(instance, lower_checkpoint, agent.policy))
    best = initial_feedback.Cmax; best_episode = 0
    save_checkpoint(output / "best_policy.json", agent, MODEL_PARAS, instance.digest, FEATURE_NAMES)
    episodes, checkpoints, memory = [], [], Memory()
    for episode in range(1, config["episodes"] + 1):
        feedback, record = rollout(instance, lower_checkpoint, agent.policy_old, sample=True, memory=memory, env=env)
        episodes.append(dict(episode=episode, assignments=record["assignments"], Cmax=record["Cmax"],
                             reward=record["reward"], consistent=record["consistent"],
                             factory_Cmax=record["factory_Cmax"]))
        # Compact complete stage records for every sampled episode; events/occupations are retained for checkpoints.
        with (output / "rollouts.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(dict(episode=episode, assignments=record["assignments"], Cmax=record["Cmax"],
                                         reward=record["reward"], consistent=record["consistent"],
                                         schedule=record["schedule"], factory_Cmax=record["factory_Cmax"]),
                                ensure_ascii=False, separators=(",", ":")) + "\n")
        if episode % config["episodes_per_update"] == 0 or episode == config["episodes"]:
            update = agent.update(memory)
            greedy_feedback_result, greedy = rollout(instance, lower_checkpoint, agent.policy, sample=False, env=env)
            checkpoints.append(dict(episode=episode, greedy_Cmax=greedy["Cmax"],
                                    greedy_assignments=greedy["assignments"], probes=probe_policy(instance, lower_checkpoint, agent.policy),
                                    update=update))
            if greedy["Cmax"] < best:
                best, best_episode = greedy["Cmax"], episode
                save_checkpoint(output / "best_policy.json", agent, MODEL_PARAS, instance.digest, FEATURE_NAMES)
            memory = Memory()
    save_checkpoint(output / "final_policy.json", agent, MODEL_PARAS, instance.digest, FEATURE_NAMES)
    final_feedback, final = rollout(instance, lower_checkpoint, agent.policy, sample=False, env=env)
    write_json(output / "final_execution.json", feedback_dict(final_feedback) | {"rollout": final})
    write_json(output / "final_probes.json", probe_policy(instance, lower_checkpoint, agent.policy))
    write_json(output / "episodes.json", episodes); write_json(output / "checkpoints.json", checkpoints)
    with (output / "curve.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["episode", "sampled_Cmax", "reward", "greedy_Cmax"])
        writer.writeheader(); greedy_by_ep = {x["episode"]: x["greedy_Cmax"] for x in checkpoints}
        for row in episodes:
            writer.writerow(dict(episode=row["episode"], sampled_Cmax=row["Cmax"], reward=row["reward"],
                                 greedy_Cmax=greedy_by_ep.get(row["episode"], "")))
    lower_after = quality_sha256(lower_checkpoint)
    if lower_before != lower_after:
        raise RuntimeError("Frozen lower checkpoint SHA changed during H1 training")
    summary = dict(upper_seed=upper_seed, init_mode=init_mode, lower_checkpoint=str(lower_checkpoint),
                   lower_sha256_before=lower_before, lower_sha256_after=lower_after, episodes=len(episodes),
                   updates=len(checkpoints), initial_greedy_Cmax=initial_feedback.Cmax, final_greedy_Cmax=final_feedback.Cmax,
                   best_checkpoint_Cmax=best, best_checkpoint_episode=best_episode,
                   completion_rate=sum(x["consistent"] for x in episodes) / len(episodes),
                   actor_updated=all(x["update"]["actor_delta"] > 0 for x in checkpoints),
                   critic_updated=all(x["update"]["critic_delta"] > 0 for x in checkpoints))
    write_json(output / "summary.json", summary)
    return summary


def run_experiment(config, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    instance = load_instance(config["instance_path"])
    if instance.digest != config["instance_digest"]:
        raise ValueError("H1 requires the frozen U1 instance digest")
    write_json(output / "config.json", config)
    overall = []
    lower_items = config["lower_checkpoints"].items()
    if config.get("only_lower"):
        lower_items = [(config["only_lower"], config["lower_checkpoints"][config["only_lower"]])]
    modes = (config.get("only_init"),) if config.get("only_init") else ("random", "finetune")
    seeds = [config["only_upper_seed"]] if config.get("only_upper_seed") else config["upper_seeds"]
    for lower_name, lower_checkpoint in lower_items:
        lower_dir = output / lower_name
        audit = allocation_audit(instance, lower_checkpoint, lower_dir)
        for init_mode in modes:
            mode_dir = lower_dir / init_mode
            for upper_seed in seeds:
                run_dir = mode_dir / ("upper_seed_" + str(upper_seed))
                init_checkpoint = config.get("upper_init_checkpoint") if init_mode == "finetune" else None
                summary = train_one(instance, lower_checkpoint, init_mode, init_checkpoint, config, upper_seed, run_dir)
                sampled = json.loads((run_dir / "episodes.json").read_text(encoding="utf-8"))
                target = min(audit, key=lambda x: x["Cmax"])
                first = next((x["episode"] for x in sampled if x["assignments"].get("O3") == target["O3"] and
                              x["assignments"].get("O4") == target["O4"]), None)
                summary["posthoc_target_assignment"] = {"O3": target["O3"], "O4": target["O4"], "Cmax": target["Cmax"]}
                summary["first_target_assignment_episode"] = first
                write_json(run_dir / "summary.json", summary)
                overall.append(dict(lower=lower_name, **summary))
    result = dict(runs=overall, total_runs=len(overall), total_episodes=sum(x["episodes"] for x in overall))
    write_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--only-lower"); parser.add_argument("--only-init", choices=["random", "finetune"])
    parser.add_argument("--only-upper-seed", type=int)
    args = parser.parse_args(); config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.only_lower: config["only_lower"] = args.only_lower
    if args.only_init: config["only_init"] = args.only_init
    if args.only_upper_seed is not None: config["only_upper_seed"] = args.only_upper_seed
    print(json.dumps(run_experiment(config, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
