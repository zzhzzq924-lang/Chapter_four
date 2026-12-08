"""RP1 quality features and policies; L1/L2 classes remain unchanged."""

import numpy as np
import torch
from torch import nn
from .env import LOCAL_FEATURES, STATUSES
from .variable import (VariableStationEnv, VariableMemory, MaskedEntityCritic,
                       FEATURE_VERSION as L2_FEATURE_VERSION, E, C)
from third_party.fjsp_gnn_drl.mlp import MLPActor
from upper.policy import AllocationPolicy
from upper.ppo import PPO

QUALITY_FEATURE_VERSION = 'l2-rp1-quality-v2'
QUALITY_LOCAL_FEATURES = LOCAL_FEATURES + (
    'relative_stage_duration', 'successor_load', 'remaining_executable_fraction',
    'hr_load', 'candidate_station_competition', 'candidate_worker_competition',
    'candidate_robot_competition', 'resource_busy_fraction',
)
QL = len(QUALITY_LOCAL_FEATURES)
QUALITY_PACKED_DIM = QL + E + 1 + C


class QualityStationEnv(VariableStationEnv):
    feature_version = QUALITY_FEATURE_VERSION

    def _competition(self, q, stage):
        alternatives = [x for x in self.instance.alternatives
                        if x.stage_id in self.stage_ids and x.station_id == q.station_id]
        worker = [x for x in self.instance.alternatives if q.worker_id is not None and x.worker_id == q.worker_id]
        robot = [x for x in self.instance.alternatives if q.robot_id is not None and x.robot_id == q.robot_id]
        ready = {s for s in self.event_env.get_ready_stages()}
        return (sum(x.stage_id in ready for x in alternatives) / max(1, len(alternatives)),
                sum(x.stage_id in ready for x in worker) / max(1, len(worker)),
                sum(x.stage_id in ready for x in robot) / max(1, len(robot)))

    def local_observation(self):
        snap = self.event_env.snapshot()
        statuses, now, scale = snap['statuses'], self.event_env.now, self.reward_scale
        records = {r['stage_id']: r for r in snap['records']}
        remaining = self._remaining()
        k = self.agent_id
        rows = np.zeros((self.max_actions, QL), dtype=np.float32)
        rows[0, 0] = 1
        rows[0, 8] = self._rank(k, self.station_ids)
        rows[0, 16] = remaining.get(('STATION', k), 0) / scale
        rows[0, 21:] = (now / scale, float(self.round_started), 0, 0, 0, 0, 0, 0, 0, 0)
        for i, q in enumerate(self.candidates[k], 1):
            s = self.stages[q.stage_id]
            pred = s.predecessors
            successors = [x for x in self.stages.values() if s.id in x.predecessors]
            descendants = [x for x in self.stages.values() if x.order_id == s.order_id and x.id != s.id]
            comp_k, comp_h, comp_r = self._competition(q, s)
            min_stage = min(x.duration for x in self.instance.alternatives if x.stage_id == s.id)
            chain_load = sum(min(x.duration for x in self.instance.alternatives if x.stage_id == d.id)
                             for d in successors + descendants if d.id not in pred) / scale
            executable = sum(statuses[x.id] in ('READY', 'NOT_READY') for x in self.stages.values()) / max(1, len(self.stages))
            hr_load = sum(x.allowed_modes == ('HR',) or 'HR' in x.allowed_modes for x in self.stages.values()) / max(1, len(self.stages))
            busy = sum(v > 0 for v in remaining.values()) / max(1, len(self.resources))
            rows[i] = [0, self._rank(s.id, self.stage_ids), q.duration / scale,
                       float(q.mode == 'H'), float(q.mode == 'R'), float(q.mode == 'HR'),
                       self._rank(q.worker_id, self.worker_ids), self._rank(q.robot_id, self.robot_ids),
                       self._rank(k, self.station_ids), *[float(statuses[s.id] == v) for v in STATUSES],
                       sum(statuses[p] == 'COMPLETED' for p in pred) / max(1, len(pred)),
                       max((max(0, records.get(p, {}).get('end', now) - now) for p in pred), default=0) / scale,
                       max(0, self.orders[s.order_id].release_time - now) / scale,
                       remaining.get(('STATION', k), 0) / scale,
                       remaining.get(('WORKER', q.worker_id), 0) / scale,
                       remaining.get(('ROBOT', q.robot_id), 0) / scale,
                       max((remaining.get(('OBJECT', g), 0) for g in s.object_ids), default=0) / scale,
                       len(s.object_ids) / max(1, len(self.instance.object_ids)), now / scale, float(self.round_started),
                       q.duration / max(1, min_stage), chain_load, executable, hr_load,
                       comp_k, comp_h, comp_r, busy]
        return rows


def quality_pack(local, central, mask):
    n = max(len(local), len(central.tokens))
    packed = np.zeros((n, QUALITY_PACKED_DIM), dtype=np.float32)
    padded = np.zeros(n, dtype=bool)
    packed[:len(local), :QL] = local
    packed[:len(central.tokens), QL:QL + E] = central.tokens
    packed[:len(central.tokens), QL + E] = 1
    packed[:, QL + E + 1:] = central.context
    padded[:len(mask)] = mask
    return packed, padded


class QualityPolicy(AllocationPolicy):
    def __init__(self, model_paras):
        nn.Module.__init__(self)
        if model_paras.get('feature_version') != QUALITY_FEATURE_VERSION:
            raise ValueError('Quality feature version mismatch')
        hidden = model_paras['hidden_dim']
        self.actor = MLPActor(3, QL, hidden, 1)
        self.critic = MaskedEntityCritic(hidden)

    def evaluate(self, observations, mask, actions):
        if observations.ndim != 3 or observations.shape[-1] != QUALITY_PACKED_DIM:
            raise ValueError('Invalid quality packed feature layout')
        dist = self.distribution(observations[:, :, :QL], mask)
        if not mask.gather(1, actions[:, None]).all():
            raise ValueError('Quality buffer action violates mask')
        values = self.critic(observations[:, :, QL:QL + E],
                             observations[:, :, QL + E] > .5,
                             observations[:, 0, QL + E + 1:])
        return dist.log_prob(actions), values, dist.entropy()


class QualityMAPPO(PPO):
    def __init__(self, model_paras, train_paras):
        if train_paras.get('advantage_mode') != 'fixed_active_normalized':
            raise ValueError('Quality MAPPO requires fixed active advantages')
        super().__init__(model_paras, train_paras, policy_class=QualityPolicy)


class QualityMemory(VariableMemory):
    def add_transition(self, local, central, mask, action, logprob, info, episode_id):
        obs, legal = quality_pack(local, central, mask)
        self.add(obs, legal, action, logprob, info['reward'], info['terminal'])
        self.agent_ids.append(info['agent_id']); self.times.append(info['time'])
        self.next_times.append(info['next_time']); self.episode_ids.append(episode_id)
