"""F3 36-feature MAPPO policy and memory."""
import torch
from third_party.fjsp_gnn_drl.mlp import MLPActor
from .quality import QUALITY_LOCAL_FEATURES,E,C
from .variable import VariableMemory,MaskedEntityCritic
from upper.policy import AllocationPolicy
from upper.ppo import PPO
BASE_FEATURES=QUALITY_LOCAL_FEATURES
FEATURES=BASE_FEATURES+('hr_max_start_delay','hr_mean_start_delay','hr_delayed_target_fraction','earliest_hr_start_remaining','next_event_remaining')
FEATURE_VERSION='f3-dag-descendant-release-lookahead-v2'
F3_PACKED_DIM=len(FEATURES)+E+1+C
class ReleasePolicy(AllocationPolicy):
    def __init__(self,model_paras):
        torch.nn.Module.__init__(self)
        if model_paras.get('feature_version')!=FEATURE_VERSION: raise ValueError('F3 feature version mismatch')
        h=model_paras['hidden_dim'];self.actor=MLPActor(3,len(FEATURES),h,1);self.critic=MaskedEntityCritic(h)
    def evaluate(self,observations,mask,actions):
        if observations.ndim!=3 or observations.shape[-1]!=F3_PACKED_DIM: raise ValueError('F3 packed observation mismatch')
        dist=self.distribution(observations[:,:,:len(FEATURES)],mask)
        if not mask.gather(1,actions[:,None]).all(): raise ValueError('F3 action violates current mask')
        st=len(FEATURES); values=self.critic(observations[:,:,st:st+E],observations[:,:,st+E]>.5,observations[:,0,st+E+1:])
        return dist.log_prob(actions),values,dist.entropy()
class ReleaseMAPPO(PPO):
    def __init__(self,model_paras,train_paras):
        if train_paras.get('advantage_mode')!='fixed_active_normalized': raise ValueError('F3 requires fixed active advantage mode')
        super().__init__(model_paras,train_paras,policy_class=ReleasePolicy)
def release_pack(local,central,mask):
    n=max(len(local),len(central.tokens));packed=torch.zeros((n,F3_PACKED_DIM));padded=torch.zeros(n,dtype=torch.bool)
    packed[:len(local),:len(FEATURES)]=torch.as_tensor(local,dtype=torch.float32)
    packed[:len(central.tokens),len(FEATURES):len(FEATURES)+E]=torch.as_tensor(central.tokens)
    packed[:len(central.tokens),len(FEATURES)+E]=1;packed[:,len(FEATURES)+E+1:]=torch.as_tensor(central.context)
    padded[:len(mask)]=torch.as_tensor(mask,dtype=torch.bool);return packed,padded
class ReleaseMemory(VariableMemory):
    def add_transition(self,local,central,mask,action,logprob,info,episode_id):
        obs,legal=release_pack(local,central,mask);self.add(obs.numpy(),legal.numpy(),action,logprob,info['reward'],info['terminal'])
        self.agent_ids.append(info['agent_id']);self.times.append(info['time']);self.next_times.append(info['next_time']);self.episode_ids.append(episode_id)
def parameters(hidden=32): return dict(feature_version=FEATURE_VERSION,hidden_dim=hidden,device='cpu')
def warm_start(old_policy,new_policy):
    old=old_policy.state_dict(); new=new_policy.state_dict()
    for key,value in new.items():
        if key.startswith('critic.') and key in old and old[key].shape==value.shape: value.copy_(old[key])
        elif key.startswith('actor.') and key in old:
            if value.ndim==2 and old[key].ndim==2: value.zero_();value[:,:min(value.shape[1],old[key].shape[1])].copy_(old[key][:,:min(value.shape[1],old[key].shape[1])])
            elif value.shape==old[key].shape:value.copy_(old[key])
    new_policy.load_state_dict(new,strict=True);return new_policy

