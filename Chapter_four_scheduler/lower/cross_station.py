"""RP4 Actor-only coordination features on the unchanged station protocol.

No resource reservation, action arbitration, reward or PPO update is implemented
here. All legality comes from the live shared EventEnv, not from READY flags.
"""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from engine.calendars import required_resources
from .quality import QualityStationEnv, QUALITY_LOCAL_FEATURES, QL
from .variable import VariableMemory, MaskedEntityCritic, E, C
from upper.policy import AllocationPolicy
from upper.ppo import PPO
from third_party.fjsp_gnn_drl.mlp import MLPActor

VERSION = 'rp4-cross-station-v1'
RISK_FEATURES = ('resource_block_fraction', 'blocked_urgency_fraction',
                 'blocked_station_fraction', 'same_stage_exclusion_fraction')
COORD_FEATURES = ('other_legal_count_squashed', 'other_legal_stage_fraction',
                  'other_max_path_load', 'other_min_duration', 'other_active_station_fraction')
FEATURES = QUALITY_LOCAL_FEATURES + RISK_FEATURES + COORD_FEATURES
X = len(FEATURES)
PACKED_DIM = X + E + 1 + C


class CrossStationEnv(QualityStationEnv):
    feature_version = VERSION

    def coordination(self):
        # Only immutable DAG/resource sets are cached. Legal actions are ALWAYS
        # queried anew, including after a preceding station commits a START.
        if not hasattr(self, '_cross_static'):
            self._cross_static = {
                q.id: frozenset(required_resources(self.stages[q.stage_id], q))
                for qs in self.candidates.values() for q in qs}
            self._cross_min = {s: min(q.duration for q in self.instance.alternatives if q.stage_id == s)
                               for s in self.stage_ids}
            self._cross_succ = {s: tuple(t.id for t in self.stages.values() if s in t.predecessors)
                                for s in self.stage_ids}
        starts, _ = self._context()
        statuses = self.event_env.snapshot()['statuses']
        @lru_cache(None)
        def path(s):
            if statuses[s] == 'COMPLETED': return 0
            return self._cross_min[s] + max((path(t) for t in self._cross_succ[s]), default=0)
        others = [q for k, qs in self.candidates.items() if k != self.agent_id
                  for q in qs if q.id in starts]
        n = len(others); stations = max(1, len(self.station_ids)-1)
        loads = {q.id: path(q.stage_id) for q in others}
        context = np.asarray([n/(1+n), len({q.stage_id for q in others})/len(self.stage_ids),
                              max(loads.values(), default=0)/self.reward_scale,
                              min((q.duration for q in others), default=0)/self.reward_scale,
                              len({q.station_id for q in others})/stations], dtype=np.float32)
        risk = np.zeros((self.max_actions, len(RISK_FEATURES)), dtype=np.float32)
        for row, q in enumerate(self.candidates[self.agent_id], 1):
            # Typed key intersection includes H, R and OBJECT; stations differ.
            blocked = [p for p in others if self._cross_static[q.id] & self._cross_static[p.id]]
            risk[row] = [len(blocked)/max(1,n),
                         sum(loads[p.id] for p in blocked)/max(1,sum(loads.values())),
                         len({p.station_id for p in blocked})/stations,
                         sum(p.stage_id == q.stage_id for p in others)/max(1,n)]
        return risk, context

    def local_observation(self):
        local = super().local_observation()
        risk, context = self.coordination()
        result = np.concatenate((local, risk, np.broadcast_to(context, (len(local),len(context)))), axis=1)
        if not np.isfinite(result).all(): raise ValueError('Nonfinite cross-station features')
        return result

    def step(self, action):
        # Annotation only: StationEnv still performs validation and execution.
        before = self.local_observation()
        _, done, info = super().step(action)
        info['cross_features'] = dict(zip(RISK_FEATURES+COORD_FEATURES, map(float,before[action,QL:])))
        return info['reward'], done, info


class FusionActor(nn.Module):
    """Small local/risk and shared-context encoders using donor MLPActor."""
    def __init__(self, hidden):
        super().__init__()
        self.local = MLPActor(2, QL+len(RISK_FEATURES), hidden, hidden//2)
        self.context = MLPActor(2, len(COORD_FEATURES), hidden//2, hidden//4)
        self.score = MLPActor(2, hidden//2+hidden//4, hidden, 1)

    def forward(self, rows):
        return self.score(torch.cat((self.local(rows[..., :QL+len(RISK_FEATURES)]),
                                     self.context(rows[..., QL+len(RISK_FEATURES):])), dim=-1))


def pack(local, central, mask):
    n = max(len(local),len(central.tokens)); result = np.zeros((n,PACKED_DIM),dtype=np.float32)
    legal = np.zeros(n,dtype=bool)
    result[:len(local),:X] = local
    result[:len(central.tokens),X:X+E] = central.tokens
    result[:len(central.tokens),X+E] = 1
    result[:,X+E+1:] = central.context
    legal[:len(mask)] = mask
    return result,legal


class CrossPolicy(AllocationPolicy):
    def __init__(self, model_paras):
        nn.Module.__init__(self)
        if model_paras.get('feature_version') != VERSION: raise ValueError('Cross feature version mismatch')
        hidden=model_paras['hidden_dim']
        if hidden < 8 or hidden%4: raise ValueError('Cross hidden must be a multiple of4 >=8')
        self.actor=FusionActor(hidden)
        self.critic=MaskedEntityCritic(hidden)  # EXACT unchanged centralized Critic.

    def evaluate(self, observations, mask, actions):
        if observations.ndim!=3 or observations.shape[-1]!=PACKED_DIM: raise ValueError('Invalid cross packed layout')
        dist=self.distribution(observations[:,:,:X],mask)
        if not mask.gather(1,actions[:,None]).all(): raise ValueError('Cross buffer mask violation')
        values=self.critic(observations[:,:,X:X+E],observations[:,:,X+E]>.5,observations[:,0,X+E+1:])
        return dist.log_prob(actions),values,dist.entropy()


class CrossMAPPO(PPO):
    def __init__(self, model_paras, train_paras):
        if train_paras.get('advantage_mode')!='fixed_active_normalized': raise ValueError('Cross requires existing fixed advantages')
        super().__init__(model_paras,train_paras,policy_class=CrossPolicy)


class CrossMemory(VariableMemory):
    def add_transition(self,local,central,mask,action,logprob,info,episode_id):
        obs,legal=pack(local,central,mask)
        self.add(obs,legal,action,logprob,info['reward'],info['terminal'])
        self.agent_ids.append(info['agent_id']); self.times.append(info['time'])
        self.next_times.append(info['next_time']); self.episode_ids.append(episode_id)
