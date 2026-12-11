"""RP8 explicit cross-station proposal arbitration on the real EventEnv.

The production 31-dimensional QualityMAPPO actor remains frozen.  At a
physical state each station proposes up to two legal STARTs.  Only proposal
pairs sharing a worker, robot, or object conflict group reach the small
arbitrator; otherwise the B0 sorted-station greedy decision is retained.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import itertools
import math
import random

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from engine import StartAction, WaitAction
from lower.quality import QualityStationEnv
from lower import quality_io
from model import compile_alternatives
from validation.consistency import check_schedule


def resource_set(env, q):
    stage = env.stages[q.stage_id]
    result = {('STATION', q.station_id)}
    if q.worker_id is not None:
        result.add(('WORKER', q.worker_id))
    if q.robot_id is not None:
        result.add(('ROBOT', q.robot_id))
    result.update(('OBJECT', g) for g in stage.object_ids)
    return result


def successor_load(env, q):
    s = env.stages[q.stage_id]
    todo = [x for x in env.stages.values() if s.id in x.predecessors]
    return sum(min(a.duration for a in env.instance.alternatives if a.stage_id == x.id)
               for x in todo) / max(1, env.reward_scale)


class ArbitrationPolicy(nn.Module):
    """Masked proposal-level actor and value head used only by RP8."""
    feature_version = 'rp8-proposal-arbiter-v1'

    def __init__(self, feature_dim=35, hidden=64):
        super().__init__()
        self.feature_dim, self.hidden = feature_dim, hidden
        self.actor = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(),
                                   nn.Linear(hidden, 1))
        self.value = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(),
                                   nn.Linear(hidden, 1))

    def logits(self, features):
        return self.actor(features).squeeze(-1)

    def act(self, features, sample=True):
        dist = Categorical(logits=self.logits(features))
        action = dist.sample() if sample else dist.probs.argmax()
        return int(action.item()), dist.log_prob(action), dist

    def value_of(self, features):
        return self.value(features).squeeze(-1).mean()


@dataclass
class Proposal:
    station_id: str
    action: int
    alternative_id: str
    stage_id: str
    mode: str
    worker_id: str | None
    robot_id: str | None
    duration: int
    resources: tuple
    features: np.ndarray
    probability: float
    logit: float


def _station_candidates(env, policy, station_id, top_k=2):
    idx = env.station_ids.index(station_id)
    old_cursor = env.cursor
    env.cursor = idx
    local, _, mask = env.observe()
    # The local actor is the unchanged frozen QualityMAPPO actor.
    with torch.no_grad():
        obs = torch.as_tensor(local, dtype=torch.float32).unsqueeze(0)
        m = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
        dist = policy.distribution(obs, m)
        probs = dist.probs[0].cpu().numpy()
        logits = policy.actor(obs).squeeze(-1)[0].cpu().numpy()
    env.cursor = old_cursor
    legal = [i for i in range(1, len(mask)) if mask[i]]
    legal.sort(key=lambda i: (-float(probs[i]), i))
    result = []
    for i in legal[:top_k]:
        q = env.candidates[station_id][i - 1]
        resources = tuple(sorted(resource_set(env, q)))
        conflict_count = 0
        for other_station in env.station_ids:
            if other_station == station_id:
                continue
            for j in range(1, len(env.candidates[other_station]) + 1):
                if j >= len(mask):
                    continue
                oq = env.candidates[other_station][j - 1]
                if oq.id in {a.alternative_id for a in _legal_starts(env)} and set(resources) & resource_set(env, oq):
                    conflict_count += 1
        feature = np.concatenate([local[i], np.asarray([
            conflict_count / max(1, len(env.instance.alternatives)),
            successor_load(env, q),
            q.duration / max(1, env.reward_scale),
            float(q.mode == 'HR'),
        ], dtype=np.float32)]).astype(np.float32)
        result.append(Proposal(station_id, i, q.id, q.stage_id, q.mode, q.worker_id,
                               q.robot_id, q.duration, resources, feature,
                               float(probs[i]), float(logits[i])))
    return result


def _legal_starts(env):
    return [a for a in env.event_env.get_legal_actions() if isinstance(a, StartAction)]


def _has_conflict(proposals):
    pairs = []
    for a, b in itertools.combinations(proposals, 2):
        overlap = sorted(set(a.resources) & set(b.resources))
        # Station itself is never shared across different stations.
        overlap = [x for x in overlap if x[0] != 'STATION']
        if overlap:
            pairs.append((a, b, overlap))
    return pairs


def run_coordination(instance, actor, arbiter=None, *, sample=False, train=False,
                     seed=0, max_steps=None):
    env = QualityStationEnv(instance)
    rng = random.Random(seed)
    records = []
    transitions = []
    physical = 0
    calls = 0
    changed = 0
    pass_count = 0
    wait_count = 0
    budget = max_steps or (4 * len(instance.stages) + 2 * len(instance.orders) + 4)
    while not env.terminated and physical <= budget * 2:
        starts = _legal_starts(env)
        if starts:
            proposals = []
            by_station = {}
            for sid in env.station_ids:
                ps = _station_candidates(env, actor, sid, 2)
                by_station[sid] = ps
                proposals.extend(ps)
            pairs = _has_conflict(proposals)
            all_candidate = []
            if pairs:
                calls += 1
                seen = set()
                for a, b, _ in pairs:
                    for p in (a, b):
                        if p.alternative_id not in seen:
                            seen.add(p.alternative_id); all_candidate.append(p)
                features = torch.as_tensor(np.stack([p.features for p in all_candidate]), dtype=torch.float32)
                if arbiter is None:
                    # A single deterministic fallback is allowed only as a technical
                    # compatibility path; RP8 still records it as untrained.
                    choice = max(range(len(all_candidate)),
                                 key=lambda i: (all_candidate[i].duration * -1,
                                                successor_load(env, next(q for q in env.candidates[all_candidate[i].station_id]
                                                                        if q.id == all_candidate[i].alternative_id)),
                                                all_candidate[i].alternative_id))
                    logprob = None
                else:
                    choice, logprob, _ = arbiter.act(features, sample=sample)
                selected = all_candidate[choice]
                # B0's next station/action is the first sorted station's greedy legal start.
                b0 = next((p for sid in env.station_ids for p in by_station[sid]
                           if p.action == next((i for i in range(1, len(env.candidates[sid])+1)
                                                if env.candidates[sid][i-1].id in {x.alternative_id for x in starts}), -1)), None)
                if b0 is not None and selected.alternative_id != b0.alternative_id:
                    changed += 1
                if train and arbiter is not None and logprob is not None:
                    transitions.append(dict(features=features.detach(), action=choice,
                                            old_logprob=float(logprob.detach()),
                                            proposal_ids=[p.alternative_id for p in all_candidate]))
                token = next(a for a in starts if a.alternative_id == selected.alternative_id)
                before = env.event_env.state_version
                env.event_env.step(token)
                records.append(dict(time=env.event_env.now, kind='START', station_id=selected.station_id,
                                    stage_id=selected.stage_id, alternative_id=selected.alternative_id,
                                    mode=selected.mode, resources=list(selected.resources),
                                    conflict=bool(pairs), state_version_before=before,
                                    state_version_after=env.event_env.state_version,
                                    proposals=[p.alternative_id for p in all_candidate]))
                physical += 1
                continue
            # No conflict: sorted B0 priority, first station with a legal START.
            chosen = None
            chosen_station = None
            for sid in env.station_ids:
                for a in starts:
                    if a.alternative_id in {p.alternative_id for p in by_station[sid]}:
                        chosen = a; chosen_station = sid; break
                if chosen is not None:
                    break
            if chosen is None:
                chosen = min(starts, key=lambda a: (a.stage_id, a.alternative_id))
                chosen_station = next(q.station_id for q in env.instance.alternatives if q.id == chosen.alternative_id)
            before = env.event_env.state_version
            env.event_env.step(chosen)
            qchosen = next(q for q in env.candidates[chosen_station]
                           if q.id == chosen.alternative_id)
            records.append(dict(time=env.event_env.now, kind='START', station_id=chosen_station,
                                stage_id=qchosen.stage_id, alternative_id=chosen.alternative_id,
                                conflict=False, state_version_before=before,
                                state_version_after=env.event_env.state_version,
                                proposals=[a.alternative_id for a in starts]))
            physical += 1
            continue
        legal = env.event_env.get_legal_actions()
        waits = [a for a in legal if isinstance(a, WaitAction)]
        if not waits:
            raise RuntimeError('RP8 deadlock: no START and no legal WAIT')
        before_time, before = env.event_env.now, env.event_env.state_version
        env.event_env.advance_to_next_event()
        wait_count += 1
        physical += 1
        records.append(dict(time=before_time, next_time=env.event_env.now, kind='WAIT',
                            state_version_before=before, state_version_after=env.event_env.state_version,
                            global_advance=True))
    if not env.terminated:
        raise RuntimeError('RP8 decision guard exceeded')
    checked = check_schedule(instance, env.event_env.get_schedule()).require_valid()
    reward = -checked.Cmax / env.reward_scale
    for t in transitions:
        t['reward'] = reward
        t['Cmax'] = checked.Cmax
    return dict(Cmax=checked.Cmax, valid=True, complete=True, schedule=env.event_env.get_schedule().to_dict(),
                events=[asdict(e) for e in env.event_env.get_trace()],
                occupations=[asdict(o) for o in env.event_env.get_resource_occupations()],
                decisions=records, transitions=transitions, physical_steps=physical,
                arbitrations=calls, changed_priorities=changed, wait_count=wait_count,
                pass_count=pass_count, reward=reward, reward_scale=env.reward_scale,
                station_order=list(env.station_ids))


def ppo_update(policy, optimizer, transitions, *, clip=0.2, epochs=4):
    if not transitions:
        return dict(actor_delta=0.0, critic_delta=0.0, active_samples=0)
    before = [p.detach().clone() for p in policy.parameters()]
    actions = []
    old = []
    returns = []
    for x in transitions:
        actions.append(x['action']); old.append(x['old_logprob']); returns.append(x['reward'])
    actions = torch.as_tensor(actions, dtype=torch.long)
    old = torch.as_tensor(old, dtype=torch.float32)
    returns = torch.as_tensor(returns, dtype=torch.float32)
    with torch.no_grad():
        values = torch.stack([policy.value_of(x['features']) for x in transitions])
        adv = returns - values
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    for _ in range(epochs):
        # Each transition's candidate set has different length; evaluate row-wise.
        lp = []; vv = []
        for x in transitions:
            d = Categorical(logits=policy.logits(x['features']))
            lp.append(d.log_prob(torch.tensor(x['action'])))
            vv.append(policy.value_of(x['features']))
        lp = torch.stack(lp); vv = torch.stack(vv)
        ratio = (lp - old).exp()
        loss_a = -torch.min(ratio * adv, torch.clamp(ratio, 1-clip, 1+clip) * adv).mean()
        loss_v = 0.5 * (vv - returns).pow(2).mean()
        loss = loss_a + loss_v
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    deltas = [float(torch.norm(p.detach() - b)) for p, b in zip(policy.parameters(), before)]
    return dict(actor_delta=float(sum(deltas[:2])), critic_delta=float(sum(deltas[2:])),
                active_samples=len(transitions), loss=float(loss.item()),
                return_mean=float(returns.mean()), advantage_mean=float(adv.mean()))
