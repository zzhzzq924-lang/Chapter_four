"""Explicit runtime bridge; never called by static preparation."""
from __future__ import annotations

from collections import Counter
import copy
import importlib.util
from pathlib import Path

from .protocol import ROOT, REPO, inside, read, sha


def bootstrap():
    # F11 lives at repository root; the stable core lives one level below it.
    import formal_benchmark
    import upper
    for package, directory in ((formal_benchmark, 'formal_benchmark'), (upper, 'upper')):
        path = str(REPO / directory)
        if path not in package.__path__:
            package.__path__.append(path)


def create(method, layer, cfg):
    if method not in ('DQN', 'D3QN', 'PPO-IPPO') or layer not in ('upper', 'lower'):
        raise ValueError('Unsupported learned method/layer')
    bootstrap()
    from formal_benchmark.f2_adapters import create as original
    from formal_benchmark.f2_data import BUDGET
    from formal_benchmark.decoders.d3qn_env import LOWER_FEATURES
    from upper.h2 import FEATURES
    width = len(FEATURES) if layer == 'upper' else len(LOWER_FEATURES) + 1
    capacity = 3 if layer == 'upper' else cfg['q_runtime_capacity']
    if method in ('DQN', 'D3QN'):
        from formal_benchmark.algorithms.dqn import Agent as DQN
        from formal_benchmark.algorithms.d3qn import Agent as D3QN
        cls = DQN if method == 'DQN' else D3QN
        return cls(width - 1, capacity, **BUDGET['q'])
    return original(method, layer)


def network(method, agent):
    from formal_benchmark.f2_adapters import network as original
    return original(method, agent)


def load_pair(method, seed, identity):
    bootstrap()
    import torch
    selected = [r for r in identity['models'] if r['algorithm'] == method and r['seed'] == seed]
    if len(selected) != 2 or {r['layer'] for r in selected} != {'upper', 'lower'}:
        raise ValueError('Missing selected upper/lower pair')
    pair = {}
    for row in selected:
        path = inside(ROOT, row['path'])
        if sha(path) != row['sha256']:
            raise ValueError('Model changed before load')
        if method == 'F11-B':
            from formal_benchmark.f4_adapters import load_frozen_lower
            from formal_benchmark.run_f4_three_comparison import load_upper
            agent = (load_upper if row['layer'] == 'upper' else load_frozen_lower)(path)
            net = agent.policy
        else:
            raw = torch.load(path, map_location='cpu', weights_only=True)
            if (raw['method'], raw['layer']) != (method, row['layer']):
                raise ValueError('Checkpoint method/layer mismatch')
            with torch.random.fork_rng():
                agent = create(method, row['layer'], identity)
            net = network(method, agent)
            net.load_state_dict(raw['weights'], strict=True)
        if not all(torch.isfinite(x).all() for x in net.parameters()):
            raise ValueError('Nonfinite model parameter')
        net.requires_grad_(False)
        net.eval()
        pair[row['layer']] = agent
        if row['layer'] == 'lower':
            pair['lower_sha'] = row['sha256']
    return pair


def local(method, agent, inst, identity):
    from formal_benchmark.f2_adapters import local as original, pick
    from formal_benchmark.decoders.d3qn_env import LowerEnv
    from validation.consistency import check_schedule
    if method == 'PPO-IPPO':
        return original(method, agent, inst)
    capacity = identity['q_runtime_capacity']
    if len(inst.alternatives) + 1 > capacity:
        raise ValueError('No candidate truncation allowed')
    env = LowerEnv(inst, capacity)
    obs = env.observation()
    for _ in range(2 * len(inst.stages) + len(inst.orders) + 2):
        idx, lp = pick(method, agent, obs, False, 0.)
        nxt, reward, done = env.step(idx)
        obs = nxt
        if done:
            break
    if not env.terminated:
        raise RuntimeError('Incomplete local schedule; no fallback')
    check_schedule(inst, env.event_env.get_schedule()).require_valid()
    return dict(_env=env.event_env, decisions=env.decisions, lower_policy=method)


def system(method, upper, lower, inst, identity, lower_sha):
    from formal_benchmark.decoders.d3qn_env import UpperEnv
    from formal_benchmark.f2_adapters import counts, pick
    from formal_benchmark.common import export_feedback
    from formal_benchmark.unified import check_result, check_prefixes
    stats = Counter()
    def run(projected):
        result = local(method, lower, projected, identity)
        stats.update(counts(result['decisions']))
        stats['factory_executions'] += 1
        result['lower_sha'] = lower_sha
        return result
    env = UpperEnv(inst, 3, run)
    obs = env.observe()
    actions = []
    while not env.terminated:
        idx, lp = pick(method, upper, obs, False, 0.)
        nxt, reward, done = env.step(idx)
        actions.append(dict(order=env.orders[env.index-1].id, factory=env.factory_ids[idx],
                            mask=obs['mask'].tolist(), action=idx, reward=reward,
                            partial=env.partial, method=method, lower_sha=lower_sha))
        obs = nxt
    result = dict(**export_feedback(env.feedback), allocation_decisions=actions,
                  prefixes=env.prefixes, counts=dict(stats, upper=len(actions)))
    check_prefixes(inst, result)
    check_result(inst, result)
    return result


def isolated_rules():
    cfg = read(ROOT / 'configs/final_cdr_f9.json')
    source = ROOT / 'formal_benchmark/algorithms/dispatching_rules.py'
    if sha(source) != cfg['source_sha256']:
        raise ValueError('Rule source changed')
    spec = importlib.util.spec_from_file_location('_flexhrca_final_cdr', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DEFINITIONS = copy.deepcopy(cfg['rules'])
    return module


def solve(inst, method, seed, identity, pair=None):
    bootstrap()
    if method.startswith('CDR'):
        return isolated_rules().run_rule(inst, method), {}
    if method in ('GA', 'DE'):
        from formal_benchmark.algorithms import ga, de
        cfg = read(ROOT / 'configs/flexhrca_comparison_v1.json')
        kwargs = dict(population=cfg['population'], generations=cfg['generations'])
        if method == 'GA':
            kwargs['mutation_rate'] = cfg['ga_mutation']
        raw = (ga if method == 'GA' else de).search(inst, seed, **kwargs)
        return raw['result'], {k: v for k, v in raw.items() if k != 'result'}
    if pair is None:
        raise ValueError('No selected model pair')
    if method == 'F11-B':
        from formal_benchmark.f11_adapters import native, enhance
        base, trials, stats = native(inst, pair['upper'], pair['lower'], pair['lower_sha'])
        cfg = read(REPO / 'configs/f11_enhancement.json')
        result, feedback = enhance(inst, pair['upper'], pair['lower'], pair['lower_sha'],
                                   base, trials, cfg, 'B')
        return result, dict(initial_Cmax=base['Cmax'], initial_stats=stats, feedback=feedback)
    return system(method, pair['upper'], pair['lower'], inst, identity, pair['lower_sha']), {}
