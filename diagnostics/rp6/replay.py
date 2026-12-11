"""Frozen-policy station replay. All starts and waits go through the original EventEnv."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import random
import time

import numpy as np
import torch

from engine import ActionError, StartAction, WaitAction
from lower.quality import QualityStationEnv, quality_pack
from lower.cross_warmstart import WarmStationEnv, pack as warm_pack
from validation.consistency import check_schedule


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     default=lambda x: x.tolist() if isinstance(x, np.ndarray) else asdict(x)
                                     ).encode()).hexdigest()


class OrderMixin:
    """Only the diagnostic turn pointer differs. station_ids and feature ranks stay canonical."""
    order_mode = 'B0'
    order_seed = 0

    def reset(self):
        self.turn_order = self.station_ids
        self.order_history = [list(self.turn_order)]
        self._order_rng = random.Random(self.order_seed)
        return super().reset()

    @property
    def agent_id(self):
        return self.turn_order[self.cursor]

    def action_mask(self):
        mask = np.zeros(self.max_actions, dtype=bool)
        if self.terminated:
            return mask
        starts, future = self._context()
        mask[0] = True
        for n, q in enumerate(self.candidates[self.agent_id], 1):
            mask[n] = q.id in starts
        later = any(q.id in starts for k in self.turn_order[self.cursor + 1:]
                    for q in self.candidates[k])
        if not future and not self.round_started and mask[1:].any() and not later:
            mask[0] = False
        return mask

    def _next_order(self):
        if self.order_mode == 'B0':
            return self.station_ids
        if self.order_mode == 'B1':
            return self.station_ids[::-1]
        if self.order_mode == 'B2':
            n = self.round_index % len(self.station_ids)
            return self.station_ids[n:] + self.station_ids[:n]
        if self.order_mode == 'B3':
            value = list(self.station_ids)
            self._order_rng.shuffle(value)
            return tuple(value)
        raise ValueError(self.order_mode)

    def step(self, action):
        if self.terminated:
            raise ActionError('EPISODE_FINISHED', 'All stages actually completed')
        mask = self.action_mask()
        if type(action) is not int or not 0 <= action < self.max_actions or not mask[action]:
            raise ActionError('INVALID_STATION_ACTION', 'Action violates current station mask')
        sid, now, version = self.agent_id, self.event_env.now, self.event_env.state_version
        alternative = None
        if action:
            alternative = self.candidates[sid][action - 1]
            starts, _ = self._context()
            self.event_env.step(starts[alternative.id])  # fresh version token
            self.round_started = True
        self.cursor += 1
        advanced = False
        if self.cursor == len(self.turn_order):
            self.cursor = 0
            self.round_index += 1
            if not self.round_started:
                self.event_env.advance_to_next_event()
                advanced = True
            self.round_started = False
            self.turn_order = self._next_order()
            self.order_history.append(list(self.turn_order))
        done = self.terminated
        checked = check_schedule(self.instance, self.event_env.get_schedule()).require_valid() if done else None
        reward = -checked.Cmax / self.reward_scale if done else 0.0
        info = dict(agent_id=sid, round=self.round_index, time=now, next_time=self.event_env.now,
                    dt=self.event_env.now-now, action=action, action_kind='START' if action else 'PASS',
                    alternative_id=alternative.id if alternative else None,
                    stage_id=alternative.stage_id if alternative else None,
                    mask=mask.tolist(), state_version_before=version,
                    state_version_after=self.event_env.state_version,
                    global_advance=advanced, reward=reward, terminal=done)
        self.decisions.append(info)
        return reward, done, info


class OrderedQuality(OrderMixin, QualityStationEnv):
    pass


class OrderedWarm(OrderMixin, WarmStationEnv):
    pass


def make_env(instance, arm, order='B0', seed=0):
    cls = OrderedQuality if arm == 'quality_continue' else OrderedWarm
    env = cls(instance)
    env.order_mode, env.order_seed = order, seed
    env.reset()
    if order != 'B0':
        env.turn_order = env._next_order()
        env.order_history = [list(env.turn_order)]
    return env


def canonical(env, action):
    q = env.candidates[env.agent_id][action - 1] if action else None
    return dict(station_id=env.agent_id, kind='START' if q else 'PASS',
                stage_id=q.stage_id if q else None, alternative_id=q.id if q else None)


def action_index(env, entry):
    if env.agent_id != entry['station_id']:
        raise ValueError('Prefix station mismatch')
    if entry['kind'] == 'PASS':
        index = 0
    else:
        index = next((n for n, q in enumerate(env.candidates[env.agent_id], 1)
                      if q.stage_id == entry['stage_id'] and q.id == entry['alternative_id']), None)
    if index is None or not env.action_mask()[index]:
        raise ValueError('Prefix/forced action outside fresh legal mask')
    return index


def environment_state(env):
    """Version, all calendars/trace, turn protocol, current mask and candidate map."""
    return dict(instance_digest=env.instance.digest, event=env.event_env.snapshot(),
                cursor=env.cursor, round_started=env.round_started, round_index=env.round_index,
                order=list(env.turn_order), agent=env.agent_id if not env.terminated else None,
                candidates={k:[q.id for q in env.candidates[k]] for k in env.station_ids},
                mask=env.action_mask().tolist())


def fingerprint(env, include_observation=False):
    state = environment_state(env)
    if include_observation and not env.terminated:
        local, central, mask = env.observe()
        state['local_sha'] = digest(local)
        state['central_tokens_sha'] = digest(central.tokens)
        state['central_context_sha'] = digest(central.context)
        state['mask'] = mask.tolist()
    return digest(state)


def decision(env, policy):
    local, central, mask = env.observe()
    with torch.no_grad():
        x = torch.as_tensor(local, dtype=torch.float32)[None]
        m = torch.as_tensor(mask, dtype=torch.bool)[None]
        logits = policy.actor(x).squeeze(0).squeeze(-1)
        dist = policy.distribution(x, m)
        action = int(dist.probs.argmax().item())
        packed, valid = (quality_pack if isinstance(env, QualityStationEnv)
                         and not isinstance(env, WarmStationEnv) else warm_pack)(local, central, mask)
        value = float(policy.evaluate(torch.as_tensor(packed)[None],
                                      torch.as_tensor(valid)[None],
                                      torch.tensor([action]))[1].item())
    return dict(action=action, legal=[canonical(env, int(n)) | {'index':int(n),
                       'logit':float(logits[n]), 'prob':float(dist.probs[0,n])}
                       for n in np.flatnonzero(mask)],
                value=value, mask=mask.tolist(), local_sha=digest(local),
                central_sha=digest(central.tokens), context_sha=digest(central.context))


def replay(instance, arm, prefix, *, order='B0', seed=0):
    env = make_env(instance, arm, order, seed)
    for entry in prefix:
        env.step(action_index(env, entry))
    return env


def finish(env, policy, *, sample=False, random_seed=None):
    started = time.perf_counter()
    budget = len(env.station_ids) * (3*len(env.instance.stages)+len(env.instance.orders)+3)
    if random_seed is not None:
        torch.manual_seed(random_seed)
    moves = []
    while not env.terminated and len(moves) < budget:
        local, _, mask = env.observe()
        action, _ = policy.act(local, mask, sample=sample)
        move = canonical(env, action)
        env.step(action)
        moves.append(move)
    if not env.terminated:
        raise RuntimeError('Decision guard reached')
    result = env.result()  # independent record checker
    return dict(Cmax=result['Cmax'], reward=result['reward'] if 'reward' in result else -result['Cmax']/env.reward_scale,
                valid=result['valid'], moves=moves, decisions=result['decisions'],
                schedule=result['schedule'], events=result['events'],
                occupations=result['occupations'],
                order_history=getattr(env, 'order_history', [list(env.station_ids)]),
                wall_seconds=time.perf_counter()-started,
                micro_steps=len(result['decisions']),
                physical_steps=sum(d['global_advance'] for d in result['decisions']))
