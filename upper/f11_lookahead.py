"""One forced allocation followed by the native deterministic PPO suffix."""
from copy import copy
from hashlib import sha256
import torch
from upper.f3_trial_env import F3TrialEnv
from formal_benchmark.f11_schedule_cache import Exhausted, pairs
from formal_benchmark.common import export_feedback
from formal_benchmark.unified import check_result


def branch(env):
    # Only read-only feedback, trial memo and the call ledger are shared.
    child = copy(env)
    child.assignments = env.assignments.copy()
    child.prefixes = env.prefixes.copy()
    child.partial = {k: v.copy() for k, v in env.partial.items()}
    child.previous = {k: v.copy() for k, v in env.previous.items()}
    return child


def rollout(env, first, policy, log):
    action = first
    while True:
        obs, _, done, _ = env.step(action)
        if done:
            result = export_feedback(env.feedback)
            check_result(env.instance, result)
            return result
        action, _ = policy.act(obs['obs'], obs['mask'], sample=False)
        log.append(dict(order=env.orders[env.index].id, mask=obs['mask'].tolist(),
                        prefix=dict(env.assignments), factory=env.factory_ids[action],
                        obs_sha=sha256(obs['obs'].tobytes()).hexdigest(),
                        feedback=env.partial))


def improve(ctx, upper, baseline, trials):
    best = baseline
    try:
        ctx.guard()
        env = F3TrialEnv(ctx.instance, 3, ctx.evaluate, trial_cache=trials,
                         lower_sha=ctx.sha)
        obs = env.observe()
        while not env.terminated:
            ctx.guard()
            mask = torch.as_tensor(obs['mask'])[None]
            probs = upper.policy.distribution(torch.as_tensor(obs['obs'])[None], mask).probs[0]
            legal = sorted((i for i, ok in enumerate(obs['mask']) if ok),
                           key=lambda i: (-float(probs[i]), i))
            oid = env.orders[env.index].id
            for i in legal:
                ctx.guard()
                row = dict(order=oid, prefix=dict(env.assignments), mask=obs['mask'].tolist(),
                           factory=env.factory_ids[i], probability=float(probs[i]),
                           before=best['Cmax'], suffix=[], status='incomplete')
                ctx.steps.append(row)
                candidate = rollout(branch(env), i, upper.policy, row['suffix'])
                win = candidate['Cmax'] < best['Cmax']
                row.update(status='improved' if win else 'retained', Cmax=candidate['Cmax'],
                           allocation=pairs(candidate))
                if win:
                    best = candidate
            ctx.guard()
            action = env.factory_ids.index(dict(pairs(best))[oid])
            ctx.steps[-1]['commit_factory'] = env.factory_ids[action]
            obs, _, _, _ = env.step(action)
    except Exhausted:
        pass
    return best
