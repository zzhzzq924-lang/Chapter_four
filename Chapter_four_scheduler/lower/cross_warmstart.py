"""Original three-layer donor Actor, expanded31->40; unchanged PPO/CTDE."""
import copy
import numpy as np
import torch
from torch import nn
from .quality import QualityStationEnv,QUALITY_LOCAL_FEATURES,QL
from .cross_stage_features import compute,RISK_FEATURES,COORD_FEATURES
from .cross_station import pack,CrossMemory
from .variable import MaskedEntityCritic,E,C
from upper.policy import AllocationPolicy
from upper.ppo import PPO
from third_party.fjsp_gnn_drl.mlp import MLPActor

VERSION='rp5-stage-aware-zero-expand-v1'
FEATURES=QUALITY_LOCAL_FEATURES+RISK_FEATURES+COORD_FEATURES
PACKED_DIM=40+E+1+C

class WarmStationEnv(QualityStationEnv):
    feature_version=VERSION
    def local_observation(self):
        local=super().local_observation();risk,ctx=compute(self)
        out=np.concatenate((local,risk,np.broadcast_to(ctx,(len(local),5))),axis=1)
        if not np.isfinite(out).all():raise ValueError('Nonfinite stage features')
        return out

class WarmPolicy(AllocationPolicy):
    def __init__(self,params):
        nn.Module.__init__(self)
        if params['feature_version']!=VERSION:raise ValueError('Warm feature mismatch')
        self.actor=MLPActor(3,40,params['hidden_dim'],1);self.critic=MaskedEntityCritic(params['hidden_dim'])
    def evaluate(self,observations,mask,actions):
        if observations.shape[-1]!=PACKED_DIM:raise ValueError('Warm packed layout mismatch')
        dist=self.distribution(observations[:,:,:40],mask)
        if not mask.gather(1,actions[:,None]).all():raise ValueError('Warm saved mask violation')
        value=self.critic(observations[:,:,40:40+E],observations[:,:,40+E]>.5,observations[:,0,41+E:])
        return dist.log_prob(actions),value,dist.entropy()

class WarmMAPPO(PPO):
    def __init__(self,params,config):super().__init__(params,config,policy_class=WarmPolicy)

class WarmMemory(CrossMemory):pass  # identical 40+30+valid+8 packing, new semantics

def inherit(dst,src):
    assert src.actor.linears[0].weight.shape==(32,31)
    assert dst.actor.linears[0].weight.shape==(32,40)
    with torch.no_grad():
        dst.actor.linears[0].weight.zero_();dst.actor.linears[0].weight[:,:31].copy_(src.actor.linears[0].weight)
        dst.actor.linears[0].bias.copy_(src.actor.linears[0].bias)
        for j in (1,2):dst.actor.linears[j].load_state_dict(src.actor.linears[j].state_dict(),strict=True)
        dst.critic.load_state_dict(src.critic.state_dict(),strict=True)
    assert torch.count_nonzero(dst.actor.linears[0].weight[:,31:])==0
