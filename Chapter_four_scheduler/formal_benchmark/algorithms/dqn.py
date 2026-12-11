"""Ordinary single-Q DQN adapter; deliberately no Double or Dueling component."""
from __future__ import annotations
import hashlib, numpy as np, torch
from torch import nn
from tianshou.data import Batch, ReplayBuffer
from gymnasium.spaces import Discrete
from formal_benchmark.algorithms.d3qn import MLP, SOURCE
from tianshou.algorithm.modelfree.dqn import DQN, DiscreteQLearningPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.algorithm.algorithm_base import policy_within_training_step
from formal_benchmark.decoders.d3qn_env import LOWER_FEATURES

VERSION='f1-ordinary-dqn-v1'
class CandidateQ(nn.Module):
    def __init__(self,feature_dim,hidden=64):
        super().__init__(); self.encoder=MLP(input_dim=feature_dim,output_dim=hidden,hidden_sizes=[hidden]); self.head=MLP(input_dim=hidden,output_dim=1,hidden_sizes=[hidden])
    def forward(self,obs,state=None,info=None):
        x=torch.as_tensor(obs,dtype=torch.float32); z=self.encoder(x[:,:,:-1].reshape(-1,x.shape[-1]-1)).reshape(x.shape[0],x.shape[1],-1); q=self.head(z.reshape(-1,z.shape[-1])).reshape(x.shape[0],x.shape[1]); return q,state

class Agent:
    def __init__(self,feature_dim,capacity,*,lr=3e-4,hidden=64,buffer_size=4096,batch_size=32,target_update=100,n_step=3):
        self.config=dict(feature_dim=feature_dim,capacity=capacity,lr=lr,hidden=hidden,buffer_size=buffer_size,batch_size=batch_size,target_update=target_update,n_step=n_step)
        self.net=CandidateQ(feature_dim,hidden); self.policy=DiscreteQLearningPolicy(model=self.net,action_space=Discrete(capacity))
        self.algorithm=DQN(policy=self.policy,optim=AdamOptimizerFactory(lr=lr),gamma=1.,n_step_return_horizon=n_step,target_update_freq=target_update,is_double=False,huber_loss_delta=1.)
        self.buffer=ReplayBuffer(buffer_size); self.updates=[]; self.transitions=0
    def act(self,obs,epsilon=0.):
        legal=np.flatnonzero(obs['mask']);
        if not len(legal): raise ValueError('empty legal DQN mask')
        if epsilon and np.random.random()<epsilon: return int(np.random.choice(legal))
        with torch.no_grad(): q,_=self.net(torch.as_tensor(obs['obs'][None]))
        q=q[0].numpy(); q[~obs['mask']]=-np.inf; return int(np.argmax(q))
    def remember(self,obs,action,reward,next_obs,done):
        self.buffer.add(Batch(obs=Batch(**obs),act=action,rew=reward,terminated=done,truncated=False,obs_next=Batch(**next_obs),info=Batch())); self.transitions+=1
    def update(self):
        if len(self.buffer)<self.config['batch_size']: return None
        before={k:p.detach().clone() for k,p in self.net.named_parameters()}
        with policy_within_training_step(self.policy): stat=self.algorithm.update(self.buffer,sample_size=self.config['batch_size'])
        delta=sum(float((p.detach()-before[k]).abs().sum()) for k,p in self.net.named_parameters()); row=dict(update=len(self.updates)+1,loss=float(stat.loss),parameter_delta_l1=delta,target_iteration=self.algorithm._iter,algorithm='ordinary_dqn')
        if not np.isfinite(row['loss']): raise RuntimeError('nonfinite DQN loss')
        self.updates.append(row); return row
    def fingerprint(self): return hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in self.net.state_dict().values())).hexdigest()
    def save(self,path): torch.save(dict(format=VERSION,config=self.config,network=self.net.state_dict(),algorithm=self.algorithm.state_dict(),iteration=self.algorithm._iter,transitions=self.transitions,update_count=len(self.updates)),path)
    @classmethod
    def load(cls,path):
        raw=torch.load(path,map_location='cpu',weights_only=False)
        if raw['format']!=VERSION: raise ValueError('DQN checkpoint version mismatch')
        a=cls(**raw['config']); a.net.load_state_dict(raw['network']); a.policy.model=a.net; a.algorithm.load_state_dict(raw['algorithm']); a.algorithm._iter=raw['iteration']; a.transitions=raw['transitions']; return a
