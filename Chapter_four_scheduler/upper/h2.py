"""Versioned H2 policy with real partial-assignment scheduling feedback."""

import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from allocation.coordinator import FactoryCoordinator
from model import FactoryAssignment
from upper.env import AllocationEnv, FEATURE_NAMES
from upper.policy import AllocationPolicy
from upper.ppo import Memory

FEATURES = FEATURE_NAMES + ('partial_Cmax', 'worker_busy', 'robot_busy', 'station_busy',
                           'partial_delta', 'partial_stage_count', 'factory_present')
VERSION = 'h2-real-partial-feedback-v1'


def subset(instance, order_ids):
    stages = tuple(s for s in instance.stages if s.order_id in order_ids)
    ids = {s.id for s in stages}; groups = {g for s in stages for g in s.object_ids}
    qs = tuple(q for q in instance.alternatives if q.stage_id in ids)
    bound = max(o.release_time for o in instance.orders if o.id in order_ids) + sum(
        max(q.duration for q in qs if q.stage_id == s.id) for s in stages)
    return replace(instance, orders=tuple(o for o in instance.orders if o.id in order_ids), stages=stages,
                   tasks=tuple(t for t in instance.tasks if t.order_id in order_ids), alternatives=qs,
                   object_ids=tuple(g for g in instance.object_ids if g in groups), time_upper_bound=bound,
                   generation_config_json='{}')


class FeedbackEnv(AllocationEnv):
    """Offline prefix re-scheduling after each assignment; not rolling commitment.

    Prefix feedback contains only assigned orders; current-order static demand
    remains available in the inherited observation. No future-order schedules.
    """
    def reset(self):
        self.partial = {}; self.previous = {}; self.prefix_feedback = []
        return super().reset()

    def observation(self):
        base = super().observation()
        extra = np.zeros((len(self.factory_ids), 7), dtype=np.float32)
        extra[:, -1] = 1
        for index, fid in enumerate(self.factory_ids):
            row = self.partial.get(fid, {})
            extra[index, :6] = [row.get('Cmax', 0) / 100, row.get('WORKER', 0) / 100,
                               row.get('ROBOT', 0) / 100, row.get('STATION', 0) / 100,
                               (row.get('Cmax', 0) - self.previous.get(fid, {}).get('Cmax', 0)) / 100,
                               row.get('stages', 0) / 50]
        return np.concatenate((base, extra), axis=1)

    def step(self, action):
        if self.terminated or type(action) is not int or not 0 <= action < len(self.factory_ids) or not self.action_mask()[action]:
            raise ValueError('Illegal H2 assignment')
        proposed = dict(self.assignments); proposed[self.orders[self.index].id] = self.factory_ids[action]
        partial_instance = subset(self.instance, set(proposed))
        coordinator = FactoryCoordinator(partial_instance, lower_policy='mappo', lower_checkpoint=self.coordinator.lower_checkpoint)
        feedback = coordinator.execute(FactoryAssignment(tuple(proposed.items())))
        self.previous = self.partial; self.partial = {}
        for fid, run in feedback.factory_runs.items():
            row = dict(Cmax=run['Cmax'], stages=len(run['records']))
            for occupation in run['occupations']:
                kind = occupation['resource']['kind']
                row[kind] = row.get(kind, 0) + occupation['end'] - occupation['start']
            self.partial[fid] = row
        self.prefix_feedback.append(dict(assigned_orders=list(proposed), schedule=feedback.schedule.to_dict(),
                                         factories=feedback.factory_runs, partial=self.partial))
        self.assignments = proposed; self.index += 1
        if self.terminated:
            # Final execution is checked against the full original instance too.
            from validation.consistency import check_schedule
            full = replace(feedback.schedule, instance_digest=self.instance.digest)
            check_schedule(self.instance, full).require_valid()
            self.feedback = replace(feedback, schedule=full)
        reward = -feedback.Cmax / self.reward_scale if self.terminated else 0.0
        return self.observation(), self.action_mask(), reward, self.terminated, self.feedback


class FeedbackPolicy(AllocationPolicy):
    def evaluate(self, observations, mask, actions):
        dist = self.distribution(observations, mask)
        if not mask.gather(1, actions[:, None]).all():
            raise ValueError('Illegal saved action')
        present = observations[:, :, -1] > .5
        if not present.any(dim=1).all():
            raise ValueError('Missing factory entity')
        mean = (observations * present[..., None]).sum(dim=1) / present.sum(dim=1, keepdim=True)
        maximum = observations.masked_fill(~present[..., None], float('-inf')).max(dim=1).values
        pooled = torch.cat((mean, maximum), dim=-1)
        return dist.log_prob(actions), self.critic(pooled).squeeze(-1), dist.entropy()


class FeedbackMemory(Memory):
    def padded(self):
        result = Memory(); count = max(len(x) for x in self.observations)
        for obs, mask, a, lp, r, done in zip(self.observations, self.masks, self.action_indexes,
                                           self.logprobs, self.rewards, self.is_terminals):
            x = np.zeros((count, len(FEATURES)), dtype=np.float32); m = np.zeros(count, dtype=bool)
            x[:len(obs)] = obs.numpy(); m[:len(mask)] = mask.numpy()
            result.add(x, m, a, lp, r, done)
        return result


def parameters():
    return dict(feature_dim=len(FEATURES), hidden_dim=32, device='cpu')


def save(path, policy):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(format=VERSION, features=FEATURES, pooling='present-mean-max',
                                   model_paras=parameters(), state_dict={k: v.detach().tolist() for k, v in policy.state_dict().items()}),
                               separators=(',', ':'), allow_nan=False), encoding='utf-8')


def load(path):
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    if raw['format'] != VERSION or raw['features'] != list(FEATURES) or raw['model_paras'] != parameters() or raw['pooling'] != 'present-mean-max':
        raise ValueError('H2 feature/structure mismatch')
    with torch.random.fork_rng(): policy = FeedbackPolicy(parameters())
    policy.load_state_dict({k: torch.tensor(v) for k, v in raw['state_dict'].items()})
    if not all(torch.isfinite(x).all() for x in policy.parameters()): raise ValueError('Nonfinite checkpoint')
    policy.eval(); return policy
