"""L1 single-factory real scheduling rollouts and inherited MAPPO updates."""

import argparse
import csv
import json
from pathlib import Path
import platform
import numpy as np
import torch

from model import load_instance, save_instance
from upper.io import seed_everything, write_json
from .env import StationEnv
from .examples import training_instance, scripted_wait
from .io import model_parameters, save_policy
from .mappo import MAPPO, MultiAgentMemory


def run_episode(env, policy, *, sample=True, memory=None, episode_id=0, reset=True):
    if reset:
        env.reset()
    # Each START consumes a stage; each event consumes completions/releases;
    # a zero-START round either advances time or forces a legal START via mask.
    budget = len(env.station_ids) * (3 * len(env.instance.stages) + len(env.instance.orders) + 3)
    total_reward = 0.0
    for _ in range(budget):
        local, central, mask = env.observe()
        action, logprob = policy.act(local, mask, sample=sample)
        reward, done, info = env.step(action)
        info['old_logprob'] = logprob
        info['chosen_probability'] = float(np.exp(logprob))
        if memory is not None:
            memory.add_transition(local, central, mask, action, logprob, info, episode_id)
        total_reward += reward
        if done:
            result = env.result()  # Always invokes the independent checker.
            if not np.isclose(total_reward, -result['Cmax'] / env.reward_scale):
                raise RuntimeError('Terminal team reward does not match real Cmax')
            return result | dict(reward=total_reward, decision_count=len(env.decisions),
                                 agents=sorted({d['agent_id'] for d in env.decisions}))
    raise RuntimeError('Decision guard exceeded; no incomplete trajectory is rewarded')


def greedy(policy, instance):
    # Greedy diagnostics must not change subsequent training action RNG.
    with torch.random.fork_rng(devices=[]):
        return run_episode(StationEnv(instance), policy, sample=False)


def train_seed(config, instance, seed, output):
    output = Path(output)
    seed_everything(seed)
    env = StationEnv(instance)
    params = model_parameters(env, config['hidden_dim'])
    agent = MAPPO(params, config['ppo'])
    save_policy(output / 'initial_policy.json', agent.policy, params, env)
    initial = greedy(agent.policy, instance)
    write_json(output / 'initial_execution.json', initial)
    best = initial['Cmax']
    save_policy(output / 'best_policy.json', agent.policy, params, env)
    memory, episodes, updates = MultiAgentMemory(), [], []
    for ep in range(1, config['episodes'] + 1):
        execution = run_episode(env, agent.policy_old, memory=memory, episode_id=ep)
        write_json(output / 'executions' / f'episode_{ep:04d}.json', execution)
        episodes.append(dict(episode=ep, Cmax=execution['Cmax'], reward=execution['reward'],
                             valid=execution['valid'], complete=execution['complete'],
                             decisions=execution['decision_count'], agents=execution['agents']))
        if ep % config['episodes_per_update'] == 0 or ep == config['episodes']:
            update = agent.update(memory)  # Inherited PPO.update; no second optimizer loop.
            evaluation = greedy(agent.policy, instance)
            update.update(episode=ep, samples=len(memory.rewards), agent_sample_counts={k: memory.agent_ids.count(k) for k in env.station_ids},
                          event_dt_sum=sum(b-a for a,b in zip(memory.times,memory.next_times)),
                          greedy_Cmax=evaluation['Cmax'], greedy_valid=evaluation['valid'])
            # Per-sample arrays are retained in a separate actual rollout buffer.
            write_json(output / 'buffers' / f'update_{len(updates)+1:03d}.json',
                       dict(agent_ids=memory.agent_ids, times=memory.times, next_times=memory.next_times,
                            episode_ids=memory.episode_ids, rewards=memory.rewards, terminals=memory.is_terminals,
                            actions=memory.action_indexes, masks=[m.tolist() for m in memory.masks],
                            old_logprobs=memory.logprobs, returns=update.pop('return_values'),
                            fixed_advantages=update.pop('fixed_advantages')))
            updates.append(update)
            if evaluation['Cmax'] < best:
                best = evaluation['Cmax']
                save_policy(output / 'best_policy.json', agent.policy, params, env)
            memory = MultiAgentMemory()
    save_policy(output / 'final_policy.json', agent.policy, params, env)
    final = greedy(agent.policy, instance)
    write_json(output / 'final_execution.json', final)
    write_json(output / 'episodes.json', episodes)
    write_json(output / 'updates.json', updates)
    with (output / 'curve.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['episode','Cmax','reward','valid','complete','decisions'])
        writer.writeheader()
        writer.writerows({k: e[k] for k in writer.fieldnames} for e in episodes)
    summary = dict(seed=seed, episodes=len(episodes), updates=len(updates), initial_greedy_Cmax=initial['Cmax'],
                   final_greedy_Cmax=final['Cmax'], best_greedy_Cmax=best,
                   sampled_min_Cmax=min(e['Cmax'] for e in episodes), sampled_max_Cmax=max(e['Cmax'] for e in episodes),
                   sampled_mean_Cmax=float(np.mean([e['Cmax'] for e in episodes])),
                   completion_rate=sum(e['complete'] for e in episodes)/len(episodes),
                   validation_rate=sum(e['valid'] for e in episodes)/len(episodes),
                   actor_updated=all(u['actor_delta'] > 0 for u in updates),
                   critic_updated=all(u['critic_delta'] > 0 for u in updates),
                   actor_total_delta=sum(u['actor_delta'] for u in updates), critic_total_delta=sum(u['critic_delta'] for u in updates),
                   conclusion='CTDE training/execution loop verified; no baseline superiority or joint hierarchy claim')
    write_json(output / 'summary.json', summary)
    return summary


def run_training(config, output):
    if any(type(config[k]) is not int or config[k] <= 0 for k in ['episodes','episodes_per_update','hidden_dim']):
        raise ValueError('Positive integer episode/batch/hidden counts required')
    if not config['seeds'] or len(set(config['seeds'])) != len(config['seeds']):
        raise ValueError('Distinct training seeds required')
    output = Path(output)
    instance = load_instance(config['instance_path']) if config.get('instance_path') else training_instance()
    save_instance(instance, output / 'fixed_instance.json')
    write_json(output / 'config.json', config)
    write_json(output / 'environment.json', dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                                               device='cpu', instance_digest=instance.digest,
                                               protocol=StationEnv.protocol, deterministic=True, gamma=1))
    results = [train_seed(config, instance, seed, output / f'seed_{seed}') for seed in config['seeds']]
    acceptance=[]
    for reserve in (False, True):
        env, execution = scripted_wait(reserve)
        save_instance(env.instance, output / 'acceptance' / 'wait_instance.json')
        write_json(output / 'acceptance' / f'wait_{execution["Cmax"]}.json', execution)
        acceptance.append(dict(Cmax=execution['Cmax'], valid=execution['valid']))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axs = plt.subplots(2, len(results), figsize=(12,6), squeeze=False)
    for col, r in enumerate(results):
        folder = output / f'seed_{r["seed"]}'
        episodes=json.loads((folder/'episodes.json').read_text(encoding='utf-8'))
        updates=json.loads((folder/'updates.json').read_text(encoding='utf-8'))
        axs[0,col].plot([e['episode'] for e in episodes],[e['Cmax'] for e in episodes], lw=.8, label='sampled')
        axs[0,col].plot([u['episode'] for u in updates],[u['greedy_Cmax'] for u in updates], marker='.', label='greedy')
        axs[0,col].set(title=str(r['seed']), ylabel='Actual Cmax');axs[0,col].legend()
        axs[1,col].plot([u['episode'] for u in updates],[u['actor_delta'] for u in updates], label='actor')
        axs[1,col].plot([u['episode'] for u in updates],[u['critic_delta'] for u in updates], label='critic')
        axs[1,col].set(xlabel='Training episode',ylabel='Parameter delta L2');axs[1,col].legend()
    fig.suptitle('L1 CTDE pilot: loop verification, no comparative performance claim')
    fig.tight_layout();fig.savefig(output/'training_curve.svg');fig.savefig(output/'training_curve.png',dpi=140);plt.close(fig)
    result=dict(results=results, total_episodes=sum(r['episodes'] for r in results), wait_acceptance=acceptance)
    write_json(output / 'summary.json', result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/l1_small.json')
    parser.add_argument('--output', default='reports/P4_C03_L1/train')
    args=parser.parse_args()
    print(json.dumps(run_training(json.loads(Path(args.config).read_text(encoding='utf-8')),args.output),ensure_ascii=False))


if __name__ == '__main__':
    main()
