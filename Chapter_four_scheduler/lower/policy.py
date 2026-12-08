"""CTDE adapter; ACTUAL U1 masked distribution/act and donor MLP classes reused."""

import torch
from torch import nn
from third_party.fjsp_gnn_drl.mlp import MLPActor, MLPCritic
from upper.policy import AllocationPolicy


class StationPolicy(AllocationPolicy):
    def __init__(self, model_paras):
        nn.Module.__init__(self)
        self.local_dim, self.global_dim = model_paras['local_dim'], model_paras['global_dim']
        self.actor = MLPActor(3, self.local_dim, model_paras['hidden_dim'], 1)
        self.critic = MLPCritic(3, self.global_dim, model_paras['hidden_dim'], 1)

    # distribution() and act() inherited unchanged; act receives LOCAL only.
    def evaluate(self, observations, mask, actions):
        if observations.ndim != 3 or observations.shape[-1] != self.local_dim + self.global_dim:
            raise ValueError('Training expects packed local candidates + repeated central state')
        local = observations[:, :, :self.local_dim]
        central = observations[:, 0, self.local_dim:]
        dist = self.distribution(local, mask)
        if not mask.gather(1, actions[:, None]).all():
            raise ValueError('Buffer action violates its saved station mask')
        return dist.log_prob(actions), self.critic(central).squeeze(-1), dist.entropy()


def pack_observation(local, central):
    import numpy as np
    return np.concatenate((local, np.broadcast_to(central, (len(local), len(central)))), axis=1).copy()
