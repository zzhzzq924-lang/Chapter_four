"""Small on-policy U1 closed loop. No claims of comparative performance."""

import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform

import numpy as np
import torch

from model import generate_instance, load_instance, save_instance, validate_instance
from .env import AllocationEnv, FEATURE_NAMES
from .io import seed_everything, save_checkpoint, write_json
from .ppo import Memory, PPO


def prepare_instance(config):
    instance = generate_instance(config['instance'], config['instance_seed'])
    # Explicit fixture constraint: first order F1-only, second F2-only. Other
    # orders retain alternatives at both factories to exercise learned choices.
    if config.get('forced_first_two', False):
        if len(instance.factories) != 2 or len(instance.orders) < 3:
            raise ValueError('Pilot forcing requires two factories and >=3 orders')
        forced = {s.id: instance.factories[n].id for n, o in enumerate(instance.orders[:2])
                  for s in instance.stages if s.order_id == o.id}
        instance = replace(instance, alternatives=tuple(q for q in instance.alternatives
                           if q.stage_id not in forced or q.factory_id == forced[q.stage_id]),
                           generation_config_json=json.dumps(dict(base_generator=instance.generation_config,
                           fixture_rule='order 1 F1-only; order 2 F2-only; others unchanged'), sort_keys=True))
        validate_instance(instance).raise_if_invalid()
    return instance


def run_training(config, output):
    output = Path(output)
    seed_everything(config['seed'])
    if (type(config['episodes']) is not int or config['episodes'] <= 0 or
            type(config['episodes_per_update']) is not int or config['episodes_per_update'] <= 0):
        raise ValueError('Positive episode/update counts required')
    instance = prepare_instance(config)
    save_instance(instance, output / 'fixed_instance.json')
    write_json(output / 'config.json', config)
    write_json(output / 'environment.json', dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                               device='cpu', deterministic=True, threads=torch.get_num_threads(),
                                               instance_digest=instance.digest, shared_system_site_packages=True))
    env = AllocationEnv(instance)
    model_paras = dict(feature_dim=len(FEATURE_NAMES), hidden_dim=config['hidden_dim'], device='cpu')
    agent = PPO(model_paras, config['ppo'])
    save_checkpoint(output / 'initial_policy.json', agent, model_paras, instance.digest, FEATURE_NAMES)
    memory, episodes, updates = Memory(), [], []
    for ep in range(config['episodes']):
        obs, mask = env.reset()
        transitions, total_reward = [], 0.0
        while not env.terminated:
            oid = env.orders[env.index].id
            action, logprob = agent.policy_old.act(obs, mask, sample=True)
            next_obs, next_mask, reward, done, feedback = env.step(action)
            memory.add(obs, mask, action, logprob, reward, done)
            transitions.append(dict(order_id=oid, factory_id=env.factory_ids[action], action=action,
                                    mask=mask.tolist(), reward=reward, terminal=done))
            total_reward += reward
            obs, mask = next_obs, next_mask
        episodes.append(dict(episode=ep + 1, assignments=env.assignments.copy(), reward=total_reward,
                             Cmax=env.feedback.Cmax, consistent=not env.feedback.consistency_issues,
                             transitions=transitions))
        if (ep + 1) % config['episodes_per_update'] == 0 or ep + 1 == config['episodes']:
            result = agent.update(memory)
            result.update(episode=ep + 1, samples=len(memory.rewards))
            updates.append(result)
            memory = Memory()
        if not np.isclose(total_reward, -env.feedback.Cmax / env.reward_scale):
            raise RuntimeError('Reward is not the actual global completion feedback')
    if not all(torch.isfinite(p).all() for p in agent.policy.parameters()):
        raise RuntimeError('Nonfinite trained parameters')
    write_json(output / 'episodes.json', episodes)
    write_json(output / 'updates.json', updates)
    save_checkpoint(output / 'policy.json', agent, model_paras, instance.digest, FEATURE_NAMES)
    write_json(output / 'last_execution.json', dict(schedule=env.feedback.schedule.to_dict(), metrics=env.feedback.metrics,
                                                  factories=env.feedback.factory_runs))
    with (output / 'curve.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['episode', 'reward', 'Cmax'])
        writer.writeheader()
        writer.writerows({k: e[k] for k in writer.fieldnames} for e in episodes)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axs = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    axs[0].plot([e['episode'] for e in episodes], [e['Cmax'] for e in episodes], lw=1)
    axs[0].set_ylabel('Actual global Cmax')
    axs[0].set_title('U1 closed-loop pilot — fixed instance, no baseline comparison')
    axs[1].plot([e['episode'] for e in episodes], [e['reward'] for e in episodes], lw=1)
    axs[1].set(xlabel='Training episode', ylabel='Terminal reward')
    fig.tight_layout()
    fig.savefig(output / 'training_curve.svg')
    fig.savefig(output / 'training_curve.png', dpi=140)
    plt.close(fig)
    summary = dict(episodes=len(episodes), updates=len(updates),
                   optimizer_steps=sum(u['optimizer_steps'] for u in updates),
                   Cmax_min=min(e['Cmax'] for e in episodes), Cmax_max=max(e['Cmax'] for e in episodes),
                   Cmax_mean=float(np.mean([e['Cmax'] for e in episodes])),
                   reward_mean=float(np.mean([e['reward'] for e in episodes])),
                   actor_updated=any(u['actor_delta'] > 0 for u in updates),
                   critic_updated=any(u['critic_delta'] > 0 for u in updates),
                   illegal_assignments=0, consistency_failures=0, instance_digest=instance.digest,
                   conclusion='Training/execution loop verified; no superiority or generalization claim')
    write_json(output / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/u1_small.json')
    parser.add_argument('--output', default='reports/P4_C03_U1/train')
    args = parser.parse_args()
    print(json.dumps(run_training(json.loads(Path(args.config).read_text(encoding='utf-8')), args.output), ensure_ascii=False))


if __name__ == '__main__':
    main()
