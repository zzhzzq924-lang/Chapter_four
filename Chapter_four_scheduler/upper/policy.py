"""Factory-scoring adapter using the ACTUAL vendored FJSP MLP classes."""

import torch
from torch import nn
from torch.distributions import Categorical

from third_party.fjsp_gnn_drl.mlp import MLPActor, MLPCritic


class AllocationPolicy(nn.Module):
    def __init__(self, model_paras):
        super().__init__()
        dim, hidden = model_paras['feature_dim'], model_paras['hidden_dim']
        self.actor = MLPActor(3, dim, hidden, 1)
        self.critic = MLPCritic(3, dim * 2, hidden, 1)

    def distribution(self, observations, mask):
        if observations.ndim != 3 or mask.shape != observations.shape[:2] or mask.dtype != torch.bool:
            raise ValueError('Expected [batch,factory,feature] and matching bool mask')
        if not mask.any(dim=1).all() or not torch.isfinite(observations).all():
            raise ValueError('Empty legal mask or nonfinite observation')
        # Adapted from PPO_model.py:267-275, replacing operation-machine pairs.
        scores = self.actor(observations).squeeze(-1)
        scores = scores.masked_fill(~mask, float('-inf'))
        action_probs = torch.softmax(scores, dim=1)
        return Categorical(action_probs)

    def evaluate(self, observations, mask, actions):
        dist = self.distribution(observations, mask)
        if not mask.gather(1, actions[:, None]).all():
            raise ValueError('Buffer action violates its saved mask')
        pooled = torch.cat((observations.mean(dim=1), observations.max(dim=1).values), dim=-1)
        return dist.log_prob(actions), self.critic(pooled).squeeze(-1), dist.entropy()

    @torch.no_grad()
    def act(self, observation, mask, sample=True):
        device = next(self.parameters()).device
        obs = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        masks = torch.as_tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
        dist = self.distribution(obs, masks)
        action = dist.sample() if sample else dist.probs.argmax(dim=1)
        return int(action.item()), float(dist.log_prob(action).item())
