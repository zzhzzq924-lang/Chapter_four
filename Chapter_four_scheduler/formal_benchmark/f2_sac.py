"""F2 correction of F1 masked categorical SAC. Gamma=1, finite horizon."""
from collections import deque
import copy
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .f2_data import BUDGET


class SAC(nn.Module):
    def __init__(self, capacity, width):
        super().__init__()
        cfg = BUDGET['sac']
        self.shape = (capacity,width)
        def network():
            return nn.Sequential(nn.Linear(capacity*width,cfg['hidden']),nn.ReLU(),
                                 nn.Linear(cfg['hidden'],capacity))
        self.actor, self.q1, self.q2 = network(),network(),network()
        self.tq1 = copy.deepcopy(self.q1).requires_grad_(False)
        self.tq2 = copy.deepcopy(self.q2).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(cfg['alpha']).log())
        self.opt = torch.optim.Adam(self.parameters(),lr=cfg['lr'])
        self.buffer = deque(maxlen=cfg['replay'])
        self.updates = []

    def policy(self,x,mask):
        if not mask.any(1).all():
            raise ValueError('Empty live SAC mask')
        logits = self.actor(x)
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite SAC actor')
        logp = logits.masked_fill(~mask,-torch.inf).log_softmax(1)
        return logp.exp(),logp.masked_fill(~mask,0.)

    @torch.no_grad()
    def act(self,obs,sample):
        p,_ = self.policy(torch.from_numpy(obs['obs']).reshape(1,-1),torch.from_numpy(obs['mask'])[None])
        return int(Categorical(p).sample().item() if sample else p.argmax().item())

    @torch.no_grad()
    def target(self,x,mask,reward,done):
        target = reward.clone()
        live = ~done
        if live.any():
            p,lp = self.policy(x[live],mask[live])
            q = torch.minimum(self.tq1(x[live]),self.tq2(x[live]))
            target[live] += (p*(q-self.log_alpha.exp()*lp)).sum(1)
        return target

    def learn(self,o,a,r,n,d):
        if not o['mask'][a]:
            raise ValueError('Illegal action in SAC replay')
        self.buffer.append((o['obs'],o['mask'],a,r,n['obs'],n['mask'],d))
        cfg = BUDGET['sac']
        if len(self.buffer)<cfg['batch']:
            return
        idx = np.random.choice(len(self.buffer),cfg['batch'],replace=False)
        s,m,a,r,ns,nm,d = [torch.from_numpy(np.asarray(col)) for col in
                            zip(*(self.buffer[i] for i in idx))]
        s = s.flatten(1)
        y = self.target(ns.flatten(1),nm,r.float(),d)
        q1,q2 = self.q1(s),self.q2(s)
        loss_q = sum((q.gather(1,a[:,None]).flatten()-y).square().mean() for q in (q1,q2))
        p,lp = self.policy(s,m)
        value = torch.minimum(q1,q2).detach()
        loss_actor = (p*(self.log_alpha.detach().exp()*lp-value)).sum(1).mean()
        entropy = -(p*lp).sum(1).detach()
        desired = cfg['entropy_ratio']*m.sum(1).float().log()
        loss_alpha = self.log_alpha*(entropy-desired).mean()
        loss = loss_q+loss_actor+loss_alpha
        self.opt.zero_grad()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.parameters(),1.,error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            self.log_alpha.clamp_(-5.,2.)
            for t,q in ((self.tq1,self.q1),(self.tq2,self.q2)):
                for v,w in zip(t.parameters(),q.parameters()):
                    v.lerp_(w,cfg['tau'])
            gap = float((self.q1[-1].weight-self.q2[-1].weight).norm())
            if not gap>0:
                raise RuntimeError('Identical SAC critics')
            self.updates.append(dict(loss=loss.item(),q_loss=loss_q.item(),actor_loss=loss_actor.item(),
                                     grad=float(norm),alpha=self.log_alpha.exp().item(),q_gap=gap,
                                     entropy=entropy.mean().item(),target_entropy=desired.mean().item()))
