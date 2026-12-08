"""MODIFIED from downloaded FJSP-GNN-DRL/PPO_model.py (Apache-2.0).

Actual transplanted update lines 432-443 below; see original reference and
source_manifest.json. Replaced graph buffer/input, fixed empty minibatches,
removed per-episode return normalization for sparse terminal Cmax rewards,
added finite-gradient clipping. No HGNN/CTDE/MAPPO claim.
RP1 adds opt-in frozen active advantages and gradient/value diagnostics while
retaining the original U1 loss as the reproducible default compatibility path.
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
    def __init__(self, model_paras, train_paras, *, policy_class=AllocationPolicy):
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
        self.advantage_mode = train_paras.get('advantage_mode', 'legacy')
        if self.advantage_mode not in ('legacy', 'fixed_active_normalized'):
            raise ValueError('Unknown advantage mode')
        if not (0 < self.lr and 0 < self.eps_clip < 1 and self.gamma == 1
                and type(self.K_epochs) is int and self.K_epochs > 0
                and type(self.minibatch_size) is int and self.minibatch_size > 0):
            raise ValueError('U1 requires valid PPO parameters and gamma=1 for terminal Cmax objective')
        # L1 injects a CTDE policy; the optimizer and update below are shared.
        self.policy = policy_class(model_paras).to(self.device)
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
        # RP1: keep the old U1 path reproducible, while allowing standard frozen
        # rollout advantages. Oracle values are never supplied to this method.
        with torch.no_grad():
            _, rollout_values, _ = self.policy_old.evaluate(old_observations, old_masks, old_action_envs)
        active = old_masks.sum(dim=1) > 1
        fixed_advantages = frozen_active_advantages(rewards_envs, rollout_values, active)
        before = {k: v.detach().clone() for k, v in self.policy.state_dict().items()}
        loss_epochs, grad_norms, steps = 0, [], 0
        actor_grads, critic_grads, baseline_drifts = [], [], []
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
                # Compatibility loss above is the transplanted U1 objective.
                # RP1 changes only advantage timing/normalization and reduction;
                # ratio clipping, value MSE, entropy and optimizer remain PPO.
                if self.advantage_mode == 'fixed_active_normalized':
                    a = fixed_advantages[start_idx:end_idx]
                    decision_mask = active[start_idx:end_idx]
                    fixed_surr1 = ratios * a
                    fixed_surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * a
                    policy_loss = -torch.min(fixed_surr1, fixed_surr2)[decision_mask].mean() if decision_mask.any() else logprobs.sum() * 0
                    entropy = dist_entropy[decision_mask].mean() if decision_mask.any() else dist_entropy.sum() * 0
                    loss = self.A_coeff * policy_loss + self.vf_coeff * self.MseLoss(state_values, rewards_envs[start_idx:end_idx]) - self.entropy_coeff * entropy
                baseline_drifts.append(float((state_values.detach() - rollout_values[start_idx:end_idx]).abs().max()))
                loss_epochs += loss.mean().detach()

                self.optimizer.zero_grad()
                loss.mean().backward()
                actor_grads.append(float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in self.policy.actor.parameters() if p.grad is not None))))
                critic_grads.append(float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in self.policy.critic.parameters() if p.grad is not None))))
                grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError('Nonfinite PPO gradient')
                grad_norms.append(float(grad_norm))
                self.optimizer.step()
                steps += 1

        # Original donor policy_old synchronization, line 446.
        self.policy_old.load_state_dict(self.policy.state_dict())
        delta = lambda name: float(torch.sqrt(sum(torch.sum((v - before[k]) ** 2) for k, v in self.policy.state_dict().items() if k.startswith(name))))
        with torch.no_grad():
            _, final_values, _ = self.policy.evaluate(old_observations, old_masks, old_action_envs)
        return dict(loss=float(loss_epochs) / steps, optimizer_steps=steps,
                    max_grad_norm=max(grad_norms), actor_delta=delta('actor'), critic_delta=delta('critic'),
                    actor_grad_norm_mean=sum(actor_grads) / len(actor_grads),
                    critic_grad_norm_mean=sum(critic_grads) / len(critic_grads),
                    return_mean=float(rewards_envs.mean()), return_std=float(rewards_envs.std(unbiased=False)),
                    advantage_mode=self.advantage_mode, active_samples=int(active.sum()),
                    return_values=rewards_envs.cpu().tolist(), fixed_advantages=fixed_advantages.cpu().tolist(),
                    maximum_value_drift_during_update=max(baseline_drifts),
                    value_mse_before=float(((rollout_values - rewards_envs) ** 2).mean()),
                    value_mse_after=float(((final_values - rewards_envs) ** 2).mean()))


def frozen_active_advantages(returns, old_values, active):
    """Detached advantages, standardized once over genuine decision samples.

    Forced one-option decisions do not affect normalization. A singleton or
    zero-variance set keeps its raw advantage; never normalize a scalar to zero.
    """
    result = (returns - old_values).detach().clone()
    selected = result[active]
    if selected.numel() > 1 and selected.std(unbiased=False) > 1e-8:
        result[active] = (selected - selected.mean()) / selected.std(unbiased=False)
    result[~active] = 0
    return result
