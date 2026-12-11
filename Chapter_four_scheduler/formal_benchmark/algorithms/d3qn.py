"""Actual Tianshou 2.1.0 Double DQN, replay, target and optimizer execution.

Only candidate features, variable-size dueling heads and scheduling interfaces
are new. The Bellman target, return calculation, loss and update run upstream.
"""
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

SOURCE = Path(__file__).resolve().parents[2] / 'third_party' / 'f0_sources'
sys.path.insert(0, str(SOURCE))
import tianshou
from tianshou.algorithm.modelfree.dqn import DQN, DiscreteQLearningPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.algorithm.algorithm_base import policy_within_training_step
from tianshou.data import Batch, ReplayBuffer
from tianshou.utils.net.common import MLP
from gymnasium.spaces import Discrete

if Path(tianshou.__file__).resolve().parent != (SOURCE / 'tianshou').resolve():
    raise ImportError('D3QN must use the committed local-source Tianshou snapshot')

VERSION = 'f0-candidate-dueling-double-v1'


class CandidateDuelingQ(nn.Module):
    """Adapt upstream Net's Q - mean(Q) + V to present candidate entities.

    Shared upstream MLP encodes candidates. Value sees mean/max global pooling;
    advantages see candidate + pooled state. Padding is excluded from pooling
    and advantage centering, independent of the current legal action mask.
    """
    def __init__(self, feature_dim, hidden=64):
        super().__init__()
        self.encoder = MLP(input_dim=feature_dim,output_dim=hidden,hidden_sizes=[hidden])
        self.Q = MLP(input_dim=3*hidden,output_dim=1,hidden_sizes=[hidden])
        self.V = MLP(input_dim=2*hidden,output_dim=1,hidden_sizes=[hidden])

    def components(self, obs):
        x=torch.as_tensor(obs,dtype=torch.float32)
        present=x[:,:,-1]>.5
        if not present.any(1).all(): raise ValueError('Empty candidate entity set')
        b,n,_=x.shape
        z=self.encoder(x[:,:,:-1].reshape(b*n,-1)).reshape(b,n,-1)
        mean=z.masked_fill(~present[:,:,None],0).sum(1)/present.sum(1,keepdim=True)
        maximum=z.masked_fill(~present[:,:,None],float('-inf')).max(1).values
        state=torch.cat([mean,maximum],-1)
        a=self.Q(torch.cat([z,state[:,None,:].expand(-1,n,-1)],-1).reshape(b*n,-1)).reshape(b,n)
        v=self.V(state)
        centered=(a*present).sum(1,keepdim=True)/present.sum(1,keepdim=True)
        return v,a,centered

    def forward(self,obs,state=None,info=None):
        v,a,centered=self.components(obs)
        return a-centered+v,state


class Agent:
    def __init__(self, feature_dim, capacity, *, lr=3e-4, hidden=64, buffer_size=4096,
                 batch_size=32, target_update=100, n_step=3):
        self.config=dict(feature_dim=feature_dim,capacity=capacity,lr=lr,hidden=hidden,
                         buffer_size=buffer_size,batch_size=batch_size,target_update=target_update,n_step=n_step)
        self.net=CandidateDuelingQ(feature_dim,hidden)
        self.policy=DiscreteQLearningPolicy(model=self.net,action_space=Discrete(capacity))
        self.algorithm=DQN(policy=self.policy,optim=AdamOptimizerFactory(lr=lr),gamma=1.,
                           n_step_return_horizon=n_step,target_update_freq=target_update,
                           is_double=True,huber_loss_delta=1.)
        self.buffer=ReplayBuffer(buffer_size)
        self.updates=[]; self.transitions=0

    def act(self,obs,epsilon=0.):
        if not obs['mask'].any(): raise ValueError('Cannot select action in terminal/empty action set')
        batch=Batch(obs=Batch(obs=obs['obs'][None],mask=obs['mask'][None]),info=Batch())
        self.policy.eval()
        with torch.no_grad(): result=self.policy(batch)
        action=int(result.act[0])
        # Native Tianshou masked epsilon exploration; no replacement on error.
        if epsilon:
            self.policy.set_eps_training(epsilon)
            with policy_within_training_step(self.policy):
                action=int(self.policy.add_exploration_noise(np.array([action]),batch)[0])
        if not obs['mask'][action]: raise RuntimeError('Tianshou selected illegal action')
        return action

    def remember(self,obs,action,reward,next_obs,done):
        self.buffer.add(Batch(obs=Batch(**obs),act=action,rew=reward,terminated=done,truncated=False,
                              obs_next=Batch(**next_obs),info=Batch()))
        self.transitions+=1

    def update(self):
        if len(self.buffer)<self.config['batch_size']: return None
        before={k:p.detach().clone() for k,p in self.net.named_parameters()}
        with policy_within_training_step(self.policy):
            stat=self.algorithm.update(self.buffer,sample_size=self.config['batch_size'])
        gradients={k:float(p.grad.norm()) for k,p in self.net.named_parameters() if p.grad is not None}
        delta=sum(float((p.detach()-before[k]).abs().sum()) for k,p in self.net.named_parameters())
        if not np.isfinite(stat.loss): raise RuntimeError('Nonfinite D3QN loss')
        row=dict(update=len(self.updates)+1,loss=stat.loss,parameter_delta_l1=delta,
                 gradient_norm=sum(gradients.values()),target_iteration=self.algorithm._iter,
                 target_sync=(self.algorithm._iter-1)%self.config['target_update']==0)
        self.updates.append(row)
        return row

    def fingerprint(self):
        return hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in self.net.state_dict().values())).hexdigest()

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(format=VERSION,config=self.config,tianshou_version=tianshou.__version__,
                        network=self.net.state_dict(),algorithm=self.algorithm.state_dict(),
                        iteration=self.algorithm._iter,transitions=self.transitions,update_count=len(self.updates)),path)

    @classmethod
    def load(cls,path):
        raw=torch.load(path,map_location='cpu',weights_only=False)
        if raw['format']!=VERSION or raw['tianshou_version']!=tianshou.__version__:
            raise ValueError('D3QN checkpoint feature/source version mismatch')
        with torch.random.fork_rng(): agent=cls(**raw['config'])
        agent.algorithm.load_state_dict(raw['algorithm'])
        agent.algorithm._iter=raw['iteration']; agent.transitions=raw['transitions']
        if not all(torch.isfinite(p).all() for p in agent.net.parameters()): raise ValueError('Nonfinite checkpoint')
        return agent


def run_lower(instance,agent,*,train=False,epsilon=0.,update_every=4):
    from formal_benchmark.decoders.d3qn_env import LowerEnv,LOWER_FEATURES
    if agent.config['feature_dim']!=len(LOWER_FEATURES): raise ValueError('Wrong lower feature version')
    env=LowerEnv(instance,agent.config['capacity']);obs=env.observation();total=0.
    # At most S starts and S+O real-event advances. Positive time only.
    for _ in range(2*len(instance.stages)+len(instance.orders)+2):
        if env.terminated: break
        action=agent.act(obs,epsilon if train else 0.)
        next_obs,reward,done=env.step(action);total+=reward
        if train:
            agent.remember(obs,action,reward,next_obs,done)
            if agent.transitions%update_every==0: agent.update()
        obs=next_obs
    if not env.terminated: raise RuntimeError('Lower D3QN failed to complete; never substitute another policy')
    from validation.consistency import check_schedule
    checked=check_schedule(instance,env.event_env.get_schedule()).require_valid()
    if not np.isclose(total,-checked.Cmax/env.scale): raise RuntimeError('Reward telescoping failed')
    return dict(_env=env.event_env,decisions=env.decisions,reward=total,lower_policy='d3qn')


def run_upper(instance,upper,lower,*,train=False,epsilon=0.):
    from formal_benchmark.decoders.d3qn_env import UpperEnv
    from formal_benchmark.common import export_feedback
    env=UpperEnv(instance,upper.config['capacity'],lambda i:run_lower(i,lower))
    obs=env.observe();decisions=[]
    while not env.terminated:
        action=upper.act(obs,epsilon if train else 0.)
        next_obs,reward,done=env.step(action)
        if train:
            upper.remember(obs,action,reward,next_obs,done);upper.update()
        decisions.append(dict(order=env.orders[env.index-1].id,factory=env.factory_ids[action],reward=reward))
        obs=next_obs
    return dict(**export_feedback(env.feedback),allocation_decisions=decisions,prefixes=env.prefixes)
