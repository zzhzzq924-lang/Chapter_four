"""RP1 multi-order quality training; same terminal Cmax objective, no oracle labels."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from model import save_instance
from upper.io import seed_everything
from .quality import QualityMAPPO, QualityMemory, QualityStationEnv
from .quality_examples import suites
from .quality_io import parameters, save_policy, write_json, sha256
from .train import run_episode


def quality_execution(env, policy, sample=False):
    result = run_episode(env, policy, sample=sample)
    durations = {q.id: q.duration for q in env.instance.alternatives}
    mins = {s.id: min(q.duration for q in env.instance.alternatives if q.stage_id == s.id) for s in env.instance.stages}
    result['shortest_candidate_fraction'] = sum(durations[r['chosen_alternative_id']] == mins[r['stage_id']] for r in result['schedule']['records']) / len(mins)
    return result


def train_seed(config, train, seed, folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    seed_everything(seed); params = parameters(config['hidden_dim']); agent = QualityMAPPO(params, config['ppo'])
    digests = [i.digest for i in train.values()]; save_policy(folder / 'initial_policy.json', agent.policy, params, digests)
    names = list(train)
    initial = {n: quality_execution(QualityStationEnv(i), agent.policy) for n, i in train.items()}
    scales = {n: QualityStationEnv(i).reward_scale for n, i in train.items()}
    score = lambda values: float(np.mean([v['Cmax'] / scales[n] for n, v in values.items()]))
    best = score(initial); best_episode = 0; save_policy(folder / 'best_policy.json', agent.policy, params, digests)
    memory, episodes, updates, probes = QualityMemory(), [], [], []
    for ep in range(1, config['episodes'] + 1):
        name = names[(ep - 1) % len(names)]; env = QualityStationEnv(train[name])
        result = run_episode(env, agent.policy_old, memory=memory, episode_id=ep)
        result.update(episode=ep, instance_name=name, instance_digest=env.instance.digest)
        durations = {q.id: q.duration for q in env.instance.alternatives}; mins = {s.id: min(q.duration for q in env.instance.alternatives if q.stage_id == s.id) for s in env.instance.stages}
        result['shortest_candidate_fraction'] = sum(durations[r['chosen_alternative_id']] == mins[r['stage_id']] for r in result['schedule']['records']) / len(mins)
        episodes.append(dict(episode=ep, instance=name, Cmax=result['Cmax'], reward=result['reward'], valid=result['valid'], complete=result['complete'], shortest_candidate_fraction=result['shortest_candidate_fraction']))
        if ep % config['episodes_per_update'] == 0 or ep == config['episodes']:
            update = agent.update(memory.padded()); evaluated = {n: quality_execution(QualityStationEnv(i), agent.policy) for n, i in train.items()}
            value = score(evaluated); update.update(episode=ep, greedy_Cmax={n: r['Cmax'] for n, r in evaluated.items()}, normalized_score=value, samples=len(memory.rewards))
            write_json(folder / 'updates' / f'update_{len(updates) + 1:03d}.json', update)
            updates.append(update)
            if value < best - 1e-12:
                best, best_episode = value, ep; save_policy(folder / 'best_policy.json', agent.policy, params, digests)
            memory = QualityMemory()
    save_policy(folder / 'final_policy.json', agent.policy, params, digests)
    final = {n: quality_execution(QualityStationEnv(i), agent.policy) for n, i in train.items()}
    write_json(folder / 'initial_execution.json', initial); write_json(folder / 'final_execution.json', final)
    write_json(folder / 'episodes.json', episodes); write_json(folder / 'updates.json', updates)
    with (folder / 'curve.csv').open('w', encoding='utf-8', newline='') as stream:
        fields = ['episode', 'sampled_Cmax', 'reward', 'valid', 'complete', 'greedy_Cmax_mean']
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        greedy_by_episode = {u['episode']: float(np.mean(list(u['greedy_Cmax'].values()))) for u in updates}
        for item in episodes:
            writer.writerow({'episode': item['episode'], 'sampled_Cmax': item['Cmax'], 'reward': item['reward'],
                             'valid': item['valid'], 'complete': item['complete'],
                             'greedy_Cmax_mean': greedy_by_episode.get(item['episode'], '')})
    summary = dict(seed=seed, episodes=len(episodes), updates=len(updates), best_episode=best_episode, best_normalized_score=best,
                   initial_Cmax={n: r['Cmax'] for n, r in initial.items()}, final_Cmax={n: r['Cmax'] for n, r in final.items()},
                   completion_rate=sum(e['complete'] for e in episodes) / len(episodes), validation_rate=sum(e['valid'] for e in episodes) / len(episodes),
                   actor_updated=all(u['actor_delta'] > 0 for u in updates), critic_updated=all(u['critic_delta'] > 0 for u in updates),
                   lower_checkpoint_sha256=sha256(folder / 'final_policy.json'))
    write_json(folder / 'summary.json', summary); return summary


def evaluate(checkpoint, suite, out, samples=2):
    from .quality_io import load_policy
    out = Path(out); result = {}
    for name, instance in suite.items():
        env = QualityStationEnv(instance); policy = load_policy(checkpoint, env)
        runs = [quality_execution(env, policy)] + [quality_execution(QualityStationEnv(instance), policy, sample=True) for _ in range(samples)]
        write_json(out / (name + '.json'), dict(checkpoint_sha256=sha256(checkpoint), runs=runs))
        result[name] = dict(greedy_Cmax=runs[0]['Cmax'], sampled_Cmax=[r['Cmax'] for r in runs[1:]], valid=all(r['valid'] and r['complete'] for r in runs))
    return result


def run_training(config, output):
    train, test = suites(); output = Path(output)
    for name, instance in (train | test).items(): save_instance(instance, output / 'instances' / (name + '.json'))
    write_json(output / 'config.json', config)
    results = []
    for seed in config['seeds']:
        folder = output / ('seed_' + str(seed)); summary = train_seed(config, train, seed, folder)
        summary['evaluations'] = {'initial': evaluate(folder / 'initial_policy.json', train | test, folder / 'inference' / 'initial', config.get('eval_samples', 2)),
                                  'final': evaluate(folder / 'final_policy.json', train | test, folder / 'inference' / 'final', config.get('eval_samples', 2)),
                                  'best': evaluate(folder / 'best_policy.json', train | test, folder / 'inference' / 'best', config.get('eval_samples', 2))}
        write_json(folder / 'summary.json', summary); results.append(summary)
    result = dict(results=results, total_episodes=sum(r['episodes'] for r in results), training_instances=list(train), held_out_instances=list(test))
    write_json(output / 'summary.json', result); return result


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', default='configs/l2_rp1_quality.json'); p.add_argument('--output', default='reports/P4_C03_L2_RP1/quality')
    a = p.parse_args(); print(json.dumps(run_training(json.loads(Path(a.config).read_text(encoding='utf-8')), a.output), ensure_ascii=False))


if __name__ == '__main__': main()
