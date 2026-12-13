"""F4 adapters: frozen RP4 release-aware MAPPO and cached F4 upper trials."""
from collections import Counter
from dataclasses import asdict
import time
import torch

from lower.f3_release_env import ReleaseStationEnv
from lower.f3_release_policy import ReleaseMAPPO, parameters as lower_parameters, FEATURE_VERSION as LOWER_FEATURE_VERSION
from upper.f3_trial_env import F3TrialEnv
from formal_benchmark.common import execute_assignment, export_feedback
from formal_benchmark.f2_data import BUDGET as F2_BUDGET
from validation.consistency import check_schedule
from allocation.coordinator import FactoryCoordinator, project_factory
from model import FactoryAssignment, validate_assignment
from model.records import Schedule
from evaluation.metrics import compute_metrics
from dataclasses import asdict


def load_frozen_lower(path):
    raw = torch.load(path, map_location='cpu', weights_only=True)
    if raw.get('feature_version') != LOWER_FEATURE_VERSION:
        raise ValueError(f"RP4 lower feature mismatch: {raw.get('feature_version')} != {LOWER_FEATURE_VERSION}")
    agent = ReleaseMAPPO(lower_parameters(), F2_BUDGET['lower_ppo'])
    agent.policy.load_state_dict(raw['weights'], strict=True)
    agent.policy_old.load_state_dict(raw['weights'], strict=True)
    for p in agent.policy.parameters(): p.requires_grad_(False)
    for p in agent.policy_old.parameters(): p.requires_grad_(False)
    agent.policy.eval(); agent.policy_old.eval()
    return agent


def lower_frozen(agent, instance):
    env = ReleaseStationEnv(instance)
    limit = len(env.station_ids) * (3 * len(instance.stages) + len(instance.orders) + 4)
    decisions = []
    for _ in range(limit):
        local, central, mask = env.observe()
        action, _ = agent.policy.act(local, mask, sample=False)
        _, done, info = env.step(action)
        decisions.append(info)
        if done: break
    if not env.terminated:
        raise RuntimeError('F4 frozen lower incomplete')
    check_schedule(instance, env.event_env.get_schedule()).require_valid()
    return dict(_env=env.event_env, decisions=decisions, lower_policy='F4-RP4-frozen',
                release_details=env.last_release_detail)


def execute_frozen(agent, instance, assignment, *, validate=True):
    """Execute projected factories with the frozen lower policy.

    ``validate=False`` is used only for intermediate upper-training trials:
    EventEnv still performs all resource/DAG legality checks, while the
    expensive duplicate full consistency scan is deferred to the completed
    training episode and every final evaluation schedule.
    """
    if validate:
        return execute_assignment(instance, assignment, lambda projected: lower_frozen(agent, projected))
    coordinator = FactoryCoordinator(instance)
    validate_assignment(coordinator.compiled, assignment).raise_if_invalid()
    records, runs = [], {}
    for factory in instance.factories:
        projected = project_factory(instance, assignment, factory.id)
        if projected is None:
            runs[factory.id] = dict(idle=True,Cmax=0,records=[],events=[],occupations=[],decisions=[])
            continue
        result = lower_frozen(agent, projected); env = result.pop('_env')
        schedule = env.get_schedule(); records.extend(schedule.records)
        runs[factory.id] = dict(idle=False,Cmax=schedule.observed_time,
                                records=[asdict(r) for r in schedule.records],
                                events=[asdict(e) for e in env.get_trace()],
                                occupations=[asdict(o) for o in env.get_resource_occupations()], **result)
    cmax=max(r['Cmax'] for r in runs.values())
    schedule=Schedule(instance.digest,assignment,tuple(sorted(records,key=lambda r:r.stage_id)),True,cmax)
    return __import__('allocation.coordinator',fromlist=['ExecutionFeedback']).ExecutionFeedback(
        schedule,cmax,compute_metrics(instance,schedule).to_dict(),runs)


def run_system(upper, lower_agent, instance, *, lower_sha='', training=False, memory=None, trial_cache=None):
    stats = Counter()
    cache = {} if trial_cache is None else trial_cache
    def runner(projected, assignment=None):
        if assignment is None:
            result = lower_frozen(lower_agent, projected)
        else:
            result = execute_frozen(lower_agent, projected, assignment, validate=not training)
        if isinstance(result, dict) and '_env' in result:
            decisions = result['decisions']
            starts = sum(d.get('action', 0) != 0 for d in decisions)
            waits = sum(d.get('next_time', d.get('time', 0)) > d.get('time', 0) for d in decisions)
            stats.update(START=starts, WAIT=waits, PASS=sum(d.get('action_kind') == 'PASS' for d in decisions),
                         micro=len(decisions), physical=starts + waits)
        stats['factory_executions'] += 1
        return result

    env = F3TrialEnv(instance, 3, runner, trial_cache=cache, lower_sha=lower_sha)
    obs = env.observe(); actions = []
    t0 = time.perf_counter()
    while not env.terminated:
        policy = upper.policy_old if training else upper.policy
        idx, lp = policy.act(obs['obs'], obs['mask'], sample=training)
        nxt, reward, done, _ = env.step(idx)
        if training:
            if memory is None: raise ValueError('training run requires upper memory')
            memory.add(obs['obs'], obs['mask'], idx, lp, reward, done)
        actions.append(dict(order=env.orders[env.index-1].id, factory=env.factory_ids[idx], action=idx,
                            mask=obs['mask'].tolist(), reward=reward, method='F4-PPO-MAPPO', lower_sha=lower_sha))
        obs = nxt
    if env.feedback is None: raise RuntimeError('F4 upper incomplete')
    result = export_feedback(env.feedback)
    result['allocation_decisions'] = actions
    result['prefixes'] = env.prefixes
    result['counts'] = dict(stats, upper=len(actions))
    result['trial_cache_hits'] = env.trial_cache_hits
    result['trial_executions'] = env.trial_executions
    result['trial_cache_hit_rate'] = env.trial_cache_hits / max(1, env.trial_cache_hits + env.trial_executions)
    result['online_seconds'] = time.perf_counter() - t0
    result['lower_sha'] = lower_sha
    return result

