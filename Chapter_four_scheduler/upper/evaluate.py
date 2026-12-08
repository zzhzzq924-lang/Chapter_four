"""Independent inference entry (no optimizer or update) for the saved policy."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

from model import load_instance
from .env import AllocationEnv, FEATURE_NAMES
from .io import load_policy, seed_everything, write_json


def evaluate(instance_path, checkpoint, output, episodes=4, seed=20261209, sample=False):
    if type(episodes) is not int or episodes <= 0:
        raise ValueError('Positive evaluation episodes required')
    seed_everything(seed)
    instance = load_instance(instance_path)
    policy = load_policy(checkpoint, instance.digest, FEATURE_NAMES)
    env = AllocationEnv(instance)
    rows = []
    for ep in range(episodes):
        obs, mask = env.reset()
        transitions, total = [], 0.0
        while not env.terminated:
            oid = env.orders[env.index].id
            action, _ = policy.act(obs, mask, sample=sample)
            obs, mask, reward, done, _ = env.step(action)
            transitions.append(dict(order_id=oid, factory_id=env.factory_ids[action], reward=reward))
            total += reward
        rows.append(dict(episode=ep + 1, seed=seed, sample=sample, assignments=env.assignments.copy(),
                         reward=total, Cmax=env.feedback.Cmax, consistent=True, transitions=transitions,
                         schedule=env.feedback.schedule.to_dict(), metrics=env.feedback.metrics,
                         factory_trace_files=[]))
        for fid, run in env.feedback.factory_runs.items():
            trace_path = Path(output).parent / 'eval_trace' / f'episode_{ep+1}_{quote(fid, safe="")}.json'
            write_json(trace_path, run)
            rows[-1]['factory_trace_files'].append(str(trace_path.relative_to(Path(output).parent)))
    write_json(output, rows)
    return [dict(episode=r['episode'], Cmax=r['Cmax'], reward=r['reward'], assignments=r['assignments']) for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--instance', default='reports/P4_C03_U1/train/fixed_instance.json')
    parser.add_argument('--checkpoint', default='reports/P4_C03_U1/train/policy.json')
    parser.add_argument('--output', default='reports/P4_C03_U1/evaluation.json')
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261209)
    parser.add_argument('--sample', action='store_true')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.instance, args.checkpoint, args.output, args.episodes, args.seed, args.sample), ensure_ascii=False))


if __name__ == '__main__':
    main()
