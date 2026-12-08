"""RP1 fixed-instance learning diagnosis. Oracle enumeration is NEVER a reward table.

Every sampled/greedy terminal allocation executes the existing coordinator.
The four-case enumeration supplies diagnostics only, not training targets.
"""

import argparse
import csv
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from allocation.coordinator import FactoryCoordinator
from model import FactoryAssignment, load_instance
from .env import AllocationEnv, FEATURE_NAMES
from .io import seed_everything, save_checkpoint, write_json
from .ppo import Memory, PPO


def enumerate_allocations(instance):
    env = AllocationEnv(instance)
    feasible = env.feasible
    result = []
    for factories in itertools.product(*(feasible[o.id] for o in instance.orders)):
        assignment = FactoryAssignment(tuple((o.id, f) for o, f in zip(instance.orders, factories)))
        feedback = env.coordinator.execute(assignment)
        result.append(dict(assignments=dict(assignment.order_to_factory), Cmax=feedback.Cmax,
                           reward=-feedback.Cmax / env.reward_scale, schedule=feedback.schedule.to_dict(),
                           consistency_issues=list(feedback.consistency_issues)))
    return result


def decision_states(instance):
    """O3 and both reachable O4 prefixes, with no reward/execution lookup."""
    env = AllocationEnv(instance)
    env.step(0)
    env.step(1)
    result = dict(O3=(env.observation(), env.action_mask()))
    for action, factory in enumerate(env.factory_ids):
        branch = AllocationEnv(instance)
        branch.step(0)
        branch.step(1)
        branch.step(action)
        result['O4_after_' + factory] = (branch.observation(), branch.action_mask())
    return result


@torch.no_grad()
def probe(policy, states, oracle):
    output = {}
    for name, (obs, mask) in states.items():
        x = torch.as_tensor(obs).unsqueeze(0)
        m = torch.as_tensor(mask).unsqueeze(0)
        distribution = policy.distribution(x, m)
        action = distribution.probs.argmax(dim=1)
        _, value, _ = policy.evaluate(x, m, action)
        output[name] = dict(probabilities=distribution.probs[0].tolist(), critic_value=float(value[0]),
                            entropy=float(distribution.entropy()[0]))
    table = {(x['assignments']['O3'], x['assignments']['O4']): x['reward'] for x in oracle}
    q = {}
    for f in ('F1', 'F2'):
        row = output['O4_after_' + f]
        row['expected_return_under_policy'] = sum(p * table[(f, f4)] for p, f4 in zip(row['probabilities'], ('F1', 'F2')))
        row['critic_error'] = row['critic_value'] - row['expected_return_under_policy']
        q[f] = row['expected_return_under_policy']
    row = output['O3']
    row['expected_return_under_policy'] = sum(p * q[f] for p, f in zip(row['probabilities'], ('F1', 'F2')))
    row['critic_error'] = row['critic_value'] - row['expected_return_under_policy']
    return output


@torch.no_grad()
def greedy_feedback(instance, policy):
    env = AllocationEnv(instance)
    obs, mask = env.reset()
    while not env.terminated:
        action, _ = policy.act(obs, mask, sample=False)
        obs, mask, _, _, _ = env.step(action)
    return env.feedback


def run_seed(instance, config, seed, directory, oracle):
    directory = Path(directory)
    seed_everything(seed)
    agent = PPO(dict(feature_dim=len(FEATURE_NAMES), hidden_dim=32, device='cpu'), config['ppo'])
    states = decision_states(instance)
    initial = probe(agent.policy, states, oracle)
    initial_feedback = greedy_feedback(instance, agent.policy)
    save_checkpoint(directory / 'initial_policy.json', agent,
                    dict(feature_dim=len(FEATURE_NAMES), hidden_dim=32, device='cpu'), instance.digest, FEATURE_NAMES)
    env = AllocationEnv(instance)
    episodes, checkpoints, memory = [], [], Memory()
    best = initial_feedback.Cmax
    best_episode = 0
    save_checkpoint(directory / 'best_policy.json', agent,
                    dict(feature_dim=len(FEATURE_NAMES), hidden_dim=32, device='cpu'), instance.digest, FEATURE_NAMES)
    started = time.perf_counter()
    for ep in range(1, config['episodes'] + 1):
        obs, mask = env.reset()
        total = 0.0
        while not env.terminated:
            action, logp = agent.policy_old.act(obs, mask, sample=True)
            next_obs, next_mask, reward, done, _ = env.step(action)
            memory.add(obs, mask, action, logp, reward, done)
            total += reward
            obs, mask = next_obs, next_mask
        episodes.append(dict(episode=ep, assignments=dict(env.assignments), Cmax=env.feedback.Cmax, reward=total))
        if ep % config['episodes_per_update'] == 0 or ep == config['episodes']:
            stats = agent.update(memory)
            feedback = greedy_feedback(instance, agent.policy)
            checked = dict(episode=ep, greedy_Cmax=feedback.Cmax, greedy_assignments=dict(feedback.schedule.assignments.order_to_factory),
                           probes=probe(agent.policy, states, oracle), update=stats)
            checkpoints.append(checked)
            if feedback.Cmax < best:
                best, best_episode = feedback.Cmax, ep
                save_checkpoint(directory / 'best_policy.json', agent,
                                dict(feature_dim=len(FEATURE_NAMES), hidden_dim=32, device='cpu'), instance.digest, FEATURE_NAMES)
            memory = Memory()
    save_checkpoint(directory / 'final_policy.json', agent,
                    dict(feature_dim=len(FEATURE_NAMES), hidden_dim=32, device='cpu'), instance.digest, FEATURE_NAMES)
    final = greedy_feedback(instance, agent.policy)
    write_json(directory / 'initial_diagnostics.json', dict(initial_greedy_Cmax=initial_feedback.Cmax, probes=initial))
    write_json(directory / 'episodes.json', episodes)
    write_json(directory / 'checkpoints.json', checkpoints)
    write_json(directory / 'final_execution.json', dict(schedule=final.schedule.to_dict(), metrics=final.metrics))
    summary = dict(seed=seed, episodes=config['episodes'], updates=len(checkpoints),
                   initial_greedy_Cmax=initial_feedback.Cmax, final_greedy_Cmax=final.Cmax,
                   best_checkpoint_Cmax=best, best_checkpoint_episode=best_episode,
                   final_hits_61=final.Cmax == 61, best_hits_61=best == 61,
                   final_better_than_84=final.Cmax < 84,
                   first_update_hit_61=next((x['episode'] for x in checkpoints if x['greedy_Cmax'] == 61), None),
                   update_hit_61_fraction=sum(x['greedy_Cmax'] == 61 for x in checkpoints) / len(checkpoints),
                   sampled_hit_61_fraction=sum(e['Cmax'] == 61 for e in episodes) / len(episodes),
                   final_probes=checkpoints[-1]['probes'], elapsed_s=time.perf_counter() - started)
    write_json(directory / 'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('final_probes',)}, ensure_ascii=False), flush=True)
    return summary


def run_experiment(config, output):
    output = Path(output)
    instance = load_instance(config['instance_path'])
    if instance.digest != config['instance_digest']:
        raise ValueError('RP1 requires exactly the saved U1 instance')
    oracle = enumerate_allocations(instance)
    if len(oracle) != 4:
        raise ValueError('This diagnostic experiment expects the four-allocation fixture')
    write_json(output / 'oracle_executions.json', oracle)
    write_json(output / 'config.json', config)
    results = [run_seed(instance, config, seed, output / ('seed_' + str(seed)), oracle) for seed in config['seeds']]
    aggregate = dict(results=results, final_61_rate=sum(r['final_hits_61'] for r in results)/len(results),
                     best_61_rate=sum(r['best_hits_61'] for r in results)/len(results),
                     final_better_84_rate=sum(r['final_better_than_84'] for r in results)/len(results))
    write_json(output / 'summary.json', aggregate)
    return aggregate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run_experiment(json.loads(Path(args.config).read_text(encoding='utf-8')), args.output)


if __name__ == '__main__':
    main()
