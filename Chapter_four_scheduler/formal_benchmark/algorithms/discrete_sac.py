"""Small mask-aware discrete SAC implementation with twin critics and temperature."""
from __future__ import annotations
import copy, numpy as np, torch
from torch import nn
from torch.distributions import Categorical

class DiscreteSAC(nn.Module):
    def __init__(self,obs_dim,actions,hidden=64,lr=3e-4,alpha=.2,tau=.01):
        super().__init__(); self.actions=actions; self.actor=nn.Sequential(nn.Linear(obs_dim,hidden),nn.ReLU(),nn.Linear(hidden,actions)); self.q1=nn.Sequential(nn.Linear(obs_dim,hidden),nn.ReLU(),nn.Linear(hidden,actions)); self.q2=copy.deepcopy(self.q1); self.tq1=copy.deepcopy(self.q1); self.tq2=copy.deepcopy(self.q2); self.log_alpha=nn.Parameter(torch.tensor(np.log(alpha),dtype=torch.float32)); self.target_entropy=float(np.log(actions)*.8); self.opt=torch.optim.Adam(self.parameters(),lr=lr); self.transitions=[]; self.tau=tau; self.updates=0
    def probs(self,x,mask):
        x=x.reshape(x.shape[0],-1); logits=torch.nan_to_num(self.actor(x),nan=0.0,posinf=20.0,neginf=-20.0).clamp(-20,20).masked_fill(~mask,float('-inf')); return torch.softmax(logits,-1)
    def act(self,obs,mask,sample=False):
        x=torch.as_tensor(obs,dtype=torch.float32).reshape(1,-1); m=torch.as_tensor(mask,dtype=torch.bool).reshape(1,-1); p=self.probs(x,m); return int((Categorical(p).sample() if sample else p.argmax(-1)).item())
    def remember(self,s,m,a,r,ns,nm,d): self.transitions.append((np.asarray(s),np.asarray(m),a,r,np.asarray(ns),np.asarray(nm),d))
    def update(self,batch_size=32):
        if len(self.transitions)<batch_size:return None
        idx=np.random.choice(len(self.transitions),batch_size,False); b=[self.transitions[i] for i in idx]; s=torch.tensor(np.array([x[0] for x in b]),dtype=torch.float32); m=torch.tensor(np.array([x[1] for x in b]),dtype=torch.bool); a=torch.tensor([x[2] for x in b]); r=torch.tensor([x[3] for x in b],dtype=torch.float32); ns=torch.tensor(np.array([x[4] for x in b]),dtype=torch.float32); nm=torch.tensor(np.array([x[5] for x in b]),dtype=torch.bool); d=torch.tensor([x[6] for x in b],dtype=torch.float32)
        with torch.no_grad():
            p=self.probs(ns,nm); nsf=ns.reshape(ns.shape[0],-1); q=torch.min(self.tq1(nsf),self.tq2(nsf)); ent=-(p.clamp_min(1e-8)*p.clamp_min(1e-8).log()).sum(-1); target=r+(1-d)*(p*(q-torch.exp(self.log_alpha)*p.clamp_min(1e-8).log())).sum(-1)
        sf=s.reshape(s.shape[0],-1); q1=self.q1(sf).gather(1,a[:,None]).squeeze(1);q2=self.q2(sf).gather(1,a[:,None]).squeeze(1); lossq=((q1-target)**2+(q2-target)**2).mean(); p=self.probs(s,m); q=torch.min(self.q1(sf),self.q2(sf)); entropy=-(p.clamp_min(1e-8)*p.clamp_min(1e-8).log()).sum(-1); lossa=(p*(torch.exp(self.log_alpha)*p.clamp_min(1e-8).log()-q)).sum(-1).mean(); alpha_loss=-(self.log_alpha*(entropy.detach()-self.target_entropy)).mean(); loss=lossq+lossa+alpha_loss; self.opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.parameters(),1.0);self.opt.step();
        with torch.no_grad():
            for t,sr in zip(self.tq1.parameters(),self.q1.parameters()):t.mul_(1-self.tau).add_(self.tau*sr)
            for t,sr in zip(self.tq2.parameters(),self.q2.parameters()):t.mul_(1-self.tau).add_(self.tau*sr)
        self.log_alpha.data.clamp_(-5,2); self.updates+=1; return dict(update=self.updates,loss=float(loss.detach()),q_loss=float(lossq.detach()),alpha=float(torch.exp(self.log_alpha.detach())))
