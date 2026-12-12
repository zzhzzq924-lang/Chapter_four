"""Versioned upper PPO policy for real candidate trial feedback."""
import numpy as np, torch
from third_party.fjsp_gnn_drl.mlp import MLPActor
from upper.policy import AllocationPolicy
from upper.ppo import PPO, Memory

BASE_FEATURES=29
EXTRA_FEATURES=('trial_C_after','trial_delta_factory','trial_global_after',
                'trial_delta_global','trial_hr_wait')
FEATURES=tuple(f'base_{i}' for i in range(BASE_FEATURES))+EXTRA_FEATURES+('factory_present',)
FEATURE_VERSION='f3-real-trial-feedback-v1'
DIM=35

class F3UpperPolicy(AllocationPolicy):
    def __init__(self,model_paras):
        torch.nn.Module.__init__(self)
        if model_paras.get('feature_version')!=FEATURE_VERSION: raise ValueError('F3 upper feature mismatch')
        h=model_paras['hidden_dim'];self.actor=MLPActor(3,DIM,h,1)
        self.critic=torch.nn.Sequential(torch.nn.Linear(2*DIM,h),torch.nn.Tanh(),
                                        torch.nn.Linear(h,1))
    def evaluate(self,observations,mask,actions):
        d=self.distribution(observations,mask)
        if not mask.gather(1,actions[:,None]).all():raise ValueError('F3 upper mask')
        present=observations[:,:,-1]>.5
        mean=(observations*present[...,None]).sum(1)/present.sum(1,keepdim=True)
        maximum=observations.masked_fill(~present[...,None],float('-inf')).max(1).values
        return d.log_prob(actions),self.critic(torch.cat((mean,maximum),-1)).squeeze(-1),d.entropy()

class F3UpperPPO(PPO):
    def __init__(self,model_paras,train_paras):
        super().__init__(model_paras,train_paras,policy_class=F3UpperPolicy)

class F3UpperMemory(Memory):
    def padded(self):
        result=Memory();n=max(len(x) for x in self.observations)
        for o,m,a,l,r,d in zip(self.observations,self.masks,self.action_indexes,self.logprobs,self.rewards,self.is_terminals):
            x=np.zeros((n,DIM),dtype=np.float32);mm=np.zeros(n,dtype=bool)
            x[:len(o)]=o.numpy();mm[:len(m)]=m.numpy();result.add(x,mm,a,l,r,d)
        return result

def parameters(hidden=32):
    return dict(feature_version=FEATURE_VERSION,hidden_dim=hidden,device='cpu')
