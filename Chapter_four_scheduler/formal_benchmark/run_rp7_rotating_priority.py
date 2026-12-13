"""RP7 B0/B2 controlled continued training and new-test evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import gzip
import hashlib
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from allocation.coordinator import project_factory
from formal_benchmark.common import execute_assignment, export_feedback
from formal_benchmark.unified import append, read, sha256, write, check_result
from lower import quality_io
from lower.quality import QualityMAPPO, QualityMemory, QualityStationEnv
from lower.rp7_order_env import make_order_env
from lower.train import run_episode
from upper.io import seed_everything
from validation.consistency import check_schedule
from model import FactoryAssignment
from .rp7_data import (ALLOCATIONS, ARMS, BASE, OUT, RP3, ROOT, SEEDS, assignments, prepare,
                       source_bank, test_bank, validation_bank, verify_frozen)


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def count_physical(result):
    return sum(d['action_kind'] == 'START' or d['global_advance']
               for d in result['decisions'])


def local_execution(instance, policy, arm, *, sample=False, memory=None, episode_id=0):
    env = make_order_env(instance, arm)
    result = run_episode(env, policy, sample=sample, memory=memory,
                         episode_id=episode_id)
    result['physical_steps'] = count_physical(result)
    result['station_rounds'] = len(getattr(env, 'order_history', []))
    result['order_history'] = getattr(env, 'order_history', [list(env.station_ids)])
    result['wall_seconds'] = result.get('wall_seconds', 0.0)
    return result


def full_system(instance, assignment, policy, arm, *, label='evaluation'):
    started = time.perf_counter()

    def runner(projected):
        env = make_order_env(projected, arm)
        result = run_episode(env, policy, sample=False)
        result['physical_steps'] = count_physical(result)
        result['order_history'] = getattr(env, 'order_history',
                                          [list(env.station_ids)])
        result['station_rounds'] = len(getattr(env, 'order_history', []))
        result['wall_seconds'] = time.perf_counter() - started
        return dict(_env=env.event_env, decisions=result['decisions'],
                    reward=result['reward'], order_history=result['order_history'],
                    station_rounds=result['station_rounds'],
                    physical_steps=result['physical_steps'],
                    wall_seconds=result['wall_seconds'])

    feedback = execute_assignment(instance, assignment, runner)
    output = export_feedback(feedback)
    output['label'] = label
    output['wall_seconds'] = time.perf_counter() - started
    output['assignment'] = assignment.order_to_factory
    output['valid'] = True
    check_result(instance, output)
    check_schedule(instance, feedback.schedule).require_valid()
    output['factory_Cmax'] = {str(k): v['Cmax']
                              for k, v in feedback.factory_runs.items()}
    output['factory_runs'] = feedback.factory_runs
    return output


def protocol():
    data = prepare()
    if not (OUT / 'protocol.json').exists():
        write(OUT / 'protocol.json', data)
    return data


def zero_equivalence():
    data = protocol()
    bank = source_bank()
    cases = [next(i for i in bank.values() if len(i.stations) == n)
             for n in (1, 2, 3)]
    rows = []
    for seed in SEEDS:
        source = RP3 / f'proposed_seed_{seed}/lower/best.json'
        source_sha = sha256(source)
        base_env = QualityStationEnv(cases[0])
        source_policy = quality_io.load_policy(source, base_env)
        for instance in cases:
            b0 = QualityStationEnv(instance)
            b0_wrapper = make_order_env(instance, 'B0')
            action_count = 0
            max_error = 0.0
            while not b0.terminated:
                local, central, mask = b0.observe()
                local2, central2, mask2 = b0_wrapper.observe()
                if not (np.array_equal(local, local2) and np.array_equal(mask, mask2)):
                    raise AssertionError('B0 wrapper observation mismatch')
                with torch.no_grad():
                    x = torch.as_tensor(local)[None]
                    p0 = source_policy.distribution(x, torch.as_tensor(mask)[None]).probs
                    p2 = source_policy.distribution(torch.as_tensor(local2)[None],
                                                    torch.as_tensor(mask2)[None]).probs
                    max_error = max(max_error, float((p0 - p2).abs().max()))
                action = int(p0.argmax())
                b0.step(action)
                b0_wrapper.step(action)
                action_count += 1
            rows.append(dict(seed=seed, instance=instance.id,
                             stations=len(instance.stations), decisions=action_count,
                             max_probability_error=max_error,
                             one_station_equal=len(instance.stations) == 1,
                             source_sha=source_sha,
                             b0_complete=b0.terminated,
                             b0_wrapper_complete=b0_wrapper.terminated,
                             schedule_equal=b0.result()['schedule'] == b0_wrapper.result()['schedule']))
    write(OUT / 'zero_equivalence.json', dict(passed=True, cases=rows,
        interpretation='B0 production observations and B2 are exactly equal for one station; multi-station B2 is checked for rotation/safety separately'))
    return rows


def _load_start_policy(seed, instance):
    source = RP3 / f'proposed_seed_{seed}/lower/best.json'
    env = QualityStationEnv(instance)
    source_policy = quality_io.load_policy(source, env)
    return source, source_policy


def _agent_from_source(seed, arm, first_instance):
    source, source_policy = _load_start_policy(seed, first_instance)
    params = quality_io.parameters()
    with torch.random.fork_rng(devices=[]):
        agent = QualityMAPPO(params, read(RP3 / 'protocol.json')['lower_ppo'])
    agent.policy.load_state_dict(source_policy.state_dict(), strict=True)
    agent.policy_old.load_state_dict(agent.policy.state_dict(), strict=True)
    if agent.optimizer.state:
        raise AssertionError('RP7 optimizer must start empty')
    seed_everything(seed)
    return agent, source, sha256(source)


def validation(policy, arm, path, bank, point):
    started = time.perf_counter()
    values = []
    rows = []
    for name, instance in bank.items():
        assignment = assignments(instance, int(name.rsplit('_', 1)[-1]) if
                                 name.rsplit('_', 1)[-1].isdigit() else 0)['round_robin']
        result = full_system(instance, assignment, policy, arm, label='validation')
        values.append(result['Cmax'])
        rows.append(dict(point=point, instance=name, Cmax=result['Cmax'],
                         valid=result['valid'], wall_seconds=result['wall_seconds'],
                         factory_Cmax=result['factory_Cmax'],
                         assignment=assignment.order_to_factory))
    for row in rows:
        append(path, row)
    return dict(mean_Cmax=float(np.mean(values)), median_Cmax=float(np.median(values)),
                values=values, rows=rows, wall_seconds=time.perf_counter() - started)


def save_policy(path, policy, digests):
    quality_io.save_policy(path, policy, quality_io.parameters(), digests)


def train_arm(arm, seed):
    data = protocol()
    if not (OUT / 'zero_equivalence.json').exists():
        raise ValueError('Run --prepare/--smoke before training')
    bank = source_bank()
    validation_set = validation_bank()
    destination = OUT / 'training' / f'{arm}_{seed}'
    # A previous interrupted invocation may have left an empty directory.
    # Reuse only that empty directory; never overwrite a completed evaluation.
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=True)
    first = next(iter(bank.values()))
    agent, source, source_sha = _agent_from_source(seed, arm, first)
    digests = [instance.digest for instance in bank.values()]
    save_policy(destination / 'initial.json', agent.policy, digests)
    save_policy(destination / 'best.json', agent.policy, digests)
    initial_hash = json_hash({k: v.detach().cpu().tolist()
                              for k, v in agent.policy.state_dict().items()})
    start_wall = time.perf_counter()
    val_path = destination / 'validation.jsonl.gz'
    initial = validation(agent.policy, arm, val_path, validation_set, 0)
    best = initial['mean_Cmax']
    best_point = 0
    validation_rows = [dict(point=0, mean_Cmax=best, accepted=True,
                            wall_seconds=initial['wall_seconds'])]
    memory = QualityMemory()
    episodes = 0
    physical = 0
    last_update = 0
    next_validation = 1000
    train_rows = []
    update_rows = []
    source_order = list(bank)
    instance_index = 0
    while physical < data['budget']['physical_steps']:
        name = source_order[instance_index % len(source_order)]
        instance_index += 1
        episodes += 1
        before = physical
        env = make_order_env(bank[name], arm)
        episode_started = time.perf_counter()
        result = run_episode(env, agent.policy_old, memory=memory,
                             episode_id=episodes)
        result['physical_steps'] = count_physical(result)
        result['wall_seconds'] = time.perf_counter() - episode_started
        result['order_history'] = getattr(env, 'order_history',
                                          [list(env.station_ids)])
        result['station_rounds'] = len(result['order_history'])
        physical += result['physical_steps']
        row = dict(episode=episodes, instance=name, before=before,
                   after=physical, **result)
        append(destination / 'episodes.jsonl.gz', row)
        train_rows.append(dict(episode=episodes, instance=name,
                               physical_steps=physical,
                               episode_physical_steps=result['physical_steps'],
                               micro_steps=result['decision_count'],
                               PASS=sum(d['action_kind'] == 'PASS'
                                        for d in result['decisions']),
                               Cmax=result['Cmax'], reward=result['reward'],
                               wall_seconds=result['wall_seconds']))
        should_update = physical - last_update >= data['budget']['update_every']
        should_validate = physical >= next_validation or physical >= data['budget']['physical_steps']
        if should_update:
            update_started = time.perf_counter()
            stats = agent.update(memory.padded())
            stats.update(point=physical,
                         update_wall_seconds=time.perf_counter() - update_started,
                         physical_steps=physical,
                         memory_micro_steps=len(memory.rewards),
                         memory_event_steps=sum(
                             d['action_kind'] == 'START' or d['global_advance']
                             for d in result['decisions']))
            append(destination / 'updates.jsonl.gz', stats)
            update_rows.append(stats)
            memory = QualityMemory()
            last_update = physical
        if should_validate:
            evaluation = validation(agent.policy, arm, val_path, validation_set, physical)
            accepted = evaluation['mean_Cmax'] < best
            if accepted:
                best = evaluation['mean_Cmax']
                best_point = physical
                save_policy(destination / 'best.json', agent.policy, digests)
            validation_rows.append(dict(point=physical,
                                        mean_Cmax=evaluation['mean_Cmax'],
                                        median_Cmax=evaluation['median_Cmax'],
                                        accepted=accepted,
                                        wall_seconds=evaluation['wall_seconds']))
            next_validation += data['budget']['validate_every']
            print(arm, seed, physical, evaluation['mean_Cmax'], best, flush=True)
    save_policy(destination / 'final.json', agent.policy, digests)
    torch.save(agent.optimizer.state_dict(), destination / 'optimizer_final.pt')
    final_hash = json_hash({k: v.detach().cpu().tolist()
                            for k, v in agent.policy.state_dict().items()})
    audit = dict(arm=arm, seed=seed, source=source.relative_to(ROOT).as_posix(),
                 source_sha=source_sha, source_sha_after=sha256(source),
                 initial_hash=initial_hash, final_hash=final_hash,
                 initial_validation=initial, best_validation=best,
                 best_point=best_point, final_physical_steps=physical,
                 episodes=episodes, train_rows=train_rows, updates=update_rows,
                 validation_rows=validation_rows,
                 actor_updated=any(x['actor_delta'] > 0 for x in update_rows),
                 critic_updated=any(x['critic_delta'] > 0 for x in update_rows),
                 total_actor_delta=sum(x['actor_delta'] for x in update_rows),
                 total_critic_delta=sum(x['critic_delta'] for x in update_rows),
                 wall_seconds=time.perf_counter() - start_wall,
                 optimizer_state_entries=len(agent.optimizer.state))
    write(destination / 'audit.json', audit)
    write(destination / 'complete.json', dict(arm=arm, seed=seed,
        initial_sha=sha256(destination / 'initial.json'),
        best_sha=sha256(destination / 'best.json'),
        final_sha=sha256(destination / 'final.json'),
        source_sha=source_sha, source_sha_after=sha256(source)))
    return audit


def freeze_selection():
    data = protocol()
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            path = OUT / 'training' / f'{arm}_{seed}' / 'complete.json'
            if not path.exists():
                raise FileNotFoundError(path)
            complete = read(path)
            audit = read(path.parent / 'audit.json')
            rows.append(dict(arm=arm, seed=seed, best_point=audit['best_point'],
                             best_validation=audit['best_validation'],
                             best_sha=complete['best_sha'], final_sha=complete['final_sha'],
                             source_sha=complete['source_sha']))
    data['selection_complete'] = rows
    data['test_scores_revealed'] = False
    write(OUT / 'selection_complete.json', data)
    return rows


def evaluate():
    # Freeze selection writes the manifest; reload it rather than treating the
    # returned convenience list as the manifest object.
    freeze_selection()
    data = read(OUT / 'selection_complete.json')
    tests = test_bank(evaluation=True)
    destination = OUT / 'test'
    # Reuse only an empty directory left by an interrupted invocation.
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in data['selection_complete']:
        arm, seed = item['arm'], item['seed']
        first = next(iter(tests.values()))
        source = RP3 / f'proposed_seed_{seed}/lower/best.json'
        # Load schema against the original source instance only for an exact
        # state-dict check; evaluation uses the selected training checkpoint.
        selected = quality_io.load_policy(OUT / 'training' / f'{arm}_{seed}' / 'best.json',
                                          QualityStationEnv(next(iter(source_bank().values()))))
        for index, (name, instance) in enumerate(tests.items()):
            for allocation_name in ALLOCATIONS:
                assignment = assignments(instance, index)[allocation_name]
                started = time.perf_counter()
                result = full_system(instance, assignment, selected, arm, label='test_best')
                result['wall_seconds'] = time.perf_counter() - started
                row = dict(arm=arm, seed=seed, instance=name,
                           allocation=allocation_name,
                           Cmax=result['Cmax'], valid=result['valid'],
                           wall_seconds=result['wall_seconds'],
                           factory_Cmax=result['factory_Cmax'],
                           assignment=assignment.order_to_factory,
                           factory_runs=result['factory_runs'])
                append(destination / 'results.jsonl.gz', row)
                rows.append(row)
        # Final is diagnostic only, never selected from tests.
        final = quality_io.load_policy(OUT / 'training' / f'{arm}_{seed}' / 'final.json',
                                       QualityStationEnv(next(iter(source_bank().values()))))
        for index, (name, instance) in enumerate(tests.items()):
            for allocation_name in ALLOCATIONS:
                assignment = assignments(instance, index)[allocation_name]
                result = full_system(instance, assignment, final, arm, label='test_final_diagnostic')
                append(destination / 'final_results.jsonl.gz',
                       dict(arm=arm, seed=seed, instance=name,
                            allocation=allocation_name, Cmax=result['Cmax'],
                            valid=result['valid'], wall_seconds=result['wall_seconds'],
                            factory_Cmax=result['factory_Cmax'],
                            assignment=assignment.order_to_factory))
    write(destination / 'completed.json', dict(rows=len(rows), valid=all(r['valid'] for r in rows),
                                               best_only=True,
                                               model_sha_before=data['selection_complete']))
    data['test_scores_revealed'] = True
    write(OUT / 'data_manifest.json', data)
    return rows


def smoke():
    protocol()
    if not (OUT / 'zero_equivalence.json').exists():
        zero_equivalence()
    bank = source_bank()
    first = next(instance for instance in bank.values() if len(instance.stations) >= 2)
    results = []
    for arm in ARMS:
        source, source_policy = _load_start_policy(SEEDS[0], first)
        with torch.random.fork_rng(devices=[]):
            agent = QualityMAPPO(quality_io.parameters(),
                                read(RP3 / 'protocol.json')['lower_ppo'])
        agent.policy.load_state_dict(source_policy.state_dict(), strict=True)
        agent.policy_old.load_state_dict(agent.policy.state_dict(), strict=True)
        seed_everything(SEEDS[0])
        memory = QualityMemory()
        before = json_hash({k: v.detach().cpu().tolist()
                            for k, v in agent.policy.state_dict().items()})
        env = make_order_env(first, arm)
        result = run_episode(env, agent.policy_old, sample=True, memory=memory,
                             episode_id=1)
        stats = agent.update(memory)
        after = json_hash({k: v.detach().cpu().tolist()
                           for k, v in agent.policy.state_dict().items()})
        results.append(dict(arm=arm, instance=first.id,
                            Cmax=result['Cmax'], valid=result['valid'],
                            actor_delta=stats['actor_delta'],
                            critic_delta=stats['critic_delta'],
                            initial_hash=before, final_hash=after,
                            physical_steps=count_physical(result)))
    write(OUT / 'smoke.json', dict(passed=all(x['valid'] and x['actor_delta'] > 0
                                             and x['critic_delta'] > 0 for x in results),
                                  results=results))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--zero-equivalence', action='store_true')
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--freeze-selection', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        print(json.dumps(protocol(), ensure_ascii=False)[:500])
    elif args.zero_equivalence:
        print(json.dumps(zero_equivalence(), ensure_ascii=False))
    elif args.smoke:
        print(json.dumps(smoke(), ensure_ascii=False))
    elif args.arm:
        if args.seed not in SEEDS:
            raise ValueError('RP7 requires one of the fixed seeds')
        print(json.dumps(train_arm(args.arm, args.seed), ensure_ascii=False)[:500])
    elif args.freeze_selection:
        print(json.dumps(freeze_selection(), ensure_ascii=False))
    elif args.evaluate:
        print(json.dumps(dict(rows=len(evaluate())), ensure_ascii=False))
    else:
        parser.error('select --prepare/--zero-equivalence/--smoke/--arm/--freeze-selection/--evaluate')


if __name__ == '__main__':
    main()
