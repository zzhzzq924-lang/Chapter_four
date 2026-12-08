"""MODIFIED from downloaded FJSP-GNN-DRL/PPO_model.py (Apache-2.0).

Actual transplanted update lines 432-443 below; see original reference and
source_manifest.json. Replaced graph buffer/input, fixed empty minibatches,
removed per-episode return normalization for sparse terminal Cmax rewards,
added finite-gradient clipping. No HGNN/CTDE/MAPPO claim.
"""

import copy
from dataclasses import dataclass, field
import torch
from torch import nn
from .policy import AllocationPolicy


@dataclass
class Memory:
    observations: list = field(default_factory=list)
    masks: list = field(default_factory=list)
    action_indexes: list = field(default_factory=list)
    logprobs: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    is_terminals: list = field(default_factory=list)

    def add(self, obs, mask, action, logprob, reward, terminal):
        self.observations.append(torch.as_tensor(obs.copy(), dtype=torch.float32))
        self.masks.append(torch.as_tensor(mask.copy(), dtype=torch.bool))
        self.action_indexes.append(action)
        self.logprobs.append(logprob)
        self.rewards.append(reward)
        self.is_terminals.append(terminal)


class PPO:
    def __init__(self, model_paras, train_paras):
        # Adapted donor constructor PPO_model.py:354-371.
        self.lr = train_paras['lr']
        self.betas = tuple(train_paras['betas'])
        self.gamma = train_paras['gamma']
        self.eps_clip = train_paras['eps_clip']
        self.K_epochs = train_paras['K_epochs']
        self.A_coeff = train_paras['A_coeff']
        self.vf_coeff = train_paras['vf_coeff']
        self.entropy_coeff = train_paras['entropy_coeff']
        self.device = torch.device(model_paras.get('device', 'cpu'))
        self.minibatch_size = train_paras['minibatch_size']
        if not (0 < self.lr and 0 < self.eps_clip < 1 and self.gamma == 1
                and type(self.K_epochs) is int and self.K_epochs > 0
                and type(self.minibatch_size) is int and self.minibatch_size > 0):
            raise ValueError('U1 requires valid PPO parameters and gamma=1 for terminal Cmax objective')
        self.policy = AllocationPolicy(model_paras).to(self.device)
        self.policy_old = copy.deepcopy(self.policy)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr, betas=self.betas)
        self.MseLoss = nn.MSELoss()

    def update(self, memory):
        if not memory.rewards or not memory.is_terminals[-1]:
            raise ValueError('Update requires nonempty, complete allocation episodes')
        old_observations = torch.stack(memory.observations).to(self.device)
        old_masks = torch.stack(memory.masks).to(self.device)
        old_logprobs = torch.tensor(memory.logprobs, device=self.device)
        old_action_envs = torch.tensor(memory.action_indexes, dtype=torch.long, device=self.device)
        # Transplanted donor backwards discounted-return logic, lines 397-402;
        # retain episode boundaries but do NOT center sparse equal returns away.
        rewards, discounted_reward = [], 0.0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
        rewards_envs = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        if not torch.isfinite(rewards_envs).all():
            raise ValueError('Nonfinite PPO returns')
        before = {k: v.detach().clone() for k, v in self.policy.state_dict().items()}
        loss_epochs, grad_norms, steps = 0, [], 0
        full_batch_size, minibatch_size = len(rewards), self.minibatch_size
        for _ in range(self.K_epochs):
            # The original complete_minibatches+1 loop could yield an empty slice.
            for start_idx in range(0, full_batch_size, minibatch_size):
                end_idx = min(start_idx + minibatch_size, full_batch_size)
                logprobs, state_values, dist_entropy = self.policy.evaluate(
                    old_observations[start_idx:end_idx], old_masks[start_idx:end_idx], old_action_envs[start_idx:end_idx])
                ratios = torch.exp(logprobs - old_logprobs[start_idx:end_idx].detach())
                advantages = rewards_envs[start_idx:end_idx] - state_values.detach()
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
                loss = - self.A_coeff * torch.min(surr1, surr2)\
                       + self.vf_coeff * self.MseLoss(state_values, rewards_envs[start_idx:end_idx])\
                       - self.entropy_coeff * dist_entropy
                loss_epochs += loss.mean().detach()

                self.optimizer.zero_grad()
                loss.mean().backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError('Nonfinite PPO gradient')
                grad_norms.append(float(grad_norm))
                self.optimizer.step()
                steps += 1

        # Original donor policy_old synchronization, line 446.
        self.policy_old.load_state_dict(self.policy.state_dict())
        delta = lambda name: float(torch.sqrt(sum(torch.sum((v - before[k]) ** 2) for k, v in self.policy.state_dict().items() if k.startswith(name))))
        return dict(loss=float(loss_epochs) / steps, optimizer_steps=steps,
                    max_grad_norm=max(grad_norms), actor_delta=delta('actor'), critic_delta=delta('critic'))
