"""Independent PPO critic: local candidate pooling only, no centralized entities."""
from __future__ import annotations
import torch
from torch import nn
from lower.quality import QUALITY_FEATURE_VERSION, QL, QUALITY_PACKED_DIM
from lower.variable import VariableMemory
from lower.quality import quality_pack
from upper.ppo import PPO
from upper.ppo import Memory
from upper.policy import AllocationPolicy
from third_party.fjsp_gnn_drl.mlp import MLPActor, MLPCritic

class IPPOPolicy(AllocationPolicy):
    def __init__(self,model_paras):
        nn.Module.__init__(self); self.actor=MLPActor(3,QL,model_paras['hidden_dim'],1); self.critic=MLPCritic(3,QL,model_paras['hidden_dim'],1)
    def evaluate(self,observations,mask,actions):
        dist=self.distribution(observations[:,:,:QL],mask)
        if not mask.gather(1,actions[:,None]).all(): raise ValueError('IPPO action violates mask')
        local=observations[:,:,:QL]; present=mask.float().unsqueeze(-1); pooled=(local*present).sum(1)/present.sum(1).clamp_min(1); value=self.critic(pooled).squeeze(-1)
        return dist.log_prob(actions),value,dist.entropy()

class IPPO(PPO):
    def __init__(self,model_paras,train_paras): super().__init__(model_paras,train_paras,policy_class=IPPOPolicy)

class IPMemory(Memory):
    """Local-only rollout buffer; central entity/context tensors are omitted."""
    def add_transition(self,local,mask,action,logprob,reward,terminal):
        self.add(local,mask,action,logprob,reward,terminal)
    def padded(self):
        result=Memory(); n=max(len(x) for x in self.observations)
        import numpy as np
        for obs,mask,a,lp,r,d in zip(self.observations,self.masks,self.action_indexes,self.logprobs,self.rewards,self.is_terminals):
            o=np.zeros((n,obs.shape[1]),dtype=np.float32); m=np.zeros(n,dtype=bool); o[:len(obs)]=obs.numpy();m[:len(mask)]=mask.numpy();result.add(o,m,a,lp,r,d)
        return result
