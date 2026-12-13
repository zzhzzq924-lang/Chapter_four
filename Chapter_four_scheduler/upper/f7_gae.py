"""Opt-in GAE on the transplanted FJSP PPO/Adam/clipped-loss path.

Old PPO defaults and both policy structures remain untouched. Central-value
GAE follows the real station-sequential microdecision stream, not agent-wise
fragments. Pure zero-time PASS transitions have lambda=1.
"""
import copy
import numpy as np
import torch
from upper.ppo import PPO, Memory
from lower.f3_release_policy import ReleasePolicy, release_pack
from upper.f3_trial_policy import F3UpperPolicy

MODE='gae_fixed_active_normalized_v1'

def gae(rewards,values,dones,episode_ids,physical_steps,gamma=1.,lam=.95):
    if not 0<=lam<=1 or gamma!=1:raise ValueError('F7 requires gamma=1 and lambda in [0,1]')
    r=torch.as_tensor(rewards,dtype=torch.float64).detach()
    v=torch.as_tensor(values,dtype=torch.float64).detach()
    n=len(r)
    if not n or len(v)!=n or not(len(dones)==len(episode_ids)==len(physical_steps)==n) or not dones[-1]:raise ValueError('Complete aligned episodes required')
    for t in range(n-1):
        if episode_ids[t]!=episode_ids[t+1] and not dones[t]:raise ValueError('Missing episode terminal')
    effective=torch.tensor([lam if p else 1. for p in physical_steps],dtype=torch.float64)
    a=torch.zeros_like(r);delta=torch.zeros_like(r);tail=0.
    for t in range(n-1,-1,-1):
        cont=not dones[t]
        nxt=v[t+1] if cont else 0.
        delta[t]=r[t]+gamma*nxt-v[t]
        a[t]=delta[t]+gamma*effective[t]*(tail if cont else 0.)
        tail=a[t]
    if not torch.isfinite(a).all():raise FloatingPointError('GAE not finite')
    return dict(raw=a.detach(),targets=(a+v).detach(),delta=delta.detach(),values=v,effective_lambda=effective)

def actor_advantages(raw,active):
    result=raw.detach().clone();selected=result[active]
    if selected.numel()>1 and selected.std(unbiased=False)>1e-8:
        result[active]=(selected-selected.mean())/selected.std(unbiased=False)
    result[~active]=0
    return result

class F7Memory(Memory):
    def __init__(self):
        super().__init__();self.metadata=[]
    def transition(self,obs,mask,action,logprob,reward,done,episode_id,agent_id=None,time=0,next_time=0,physical_step=True):
        self.add(obs,mask,action,logprob,reward,done)
        self.metadata.append(dict(episode_id=episode_id,agent_id=agent_id,time=time,next_time=next_time,
                                  dt=next_time-time,physical_step=bool(physical_step),rollout_index=len(self.metadata)))
    def lower(self,local,central,mask,action,logprob,info,episode_id):
        obs,legal=release_pack(local,central,mask)
        self.transition(obs.numpy(),legal.numpy(),action,logprob,info['reward'],info['terminal'],episode_id,
                        info['agent_id'],info['time'],info['next_time'],info['physical_step'])
    def padded(self):
        if not self.observations or len(self.metadata)!=len(self.rewards):raise ValueError('Metadata alignment')
        out=copy.copy(self);n=max(len(x) for x in self.observations)
        out.observations=[torch.nn.functional.pad(x,(0,0,0,n-len(x))) for x in self.observations]
        out.masks=[torch.nn.functional.pad(x,(0,n-len(x)),value=False) for x in self.masks]
        out.metadata=copy.deepcopy(self.metadata)
        return out

class F7PPO(PPO):
    def __init__(self,model_paras,train_paras,*,policy_class):
        if train_paras.get('advantage_mode')!=MODE:raise ValueError('Explicit F7 GAE mode required')
        # Reuse original construction, policy deepcopy and Adam implementation.
        legacy=dict(train_paras,advantage_mode='fixed_active_normalized')
        super().__init__(model_paras,legacy,policy_class=policy_class)
        self.advantage_mode=MODE;self.gae_lambda=train_paras.get('gae_lambda',.95)
    def update(self,memory):
        m=memory.padded();obs=torch.stack(m.observations).to(self.device);mask=torch.stack(m.masks).to(self.device)
        actions=torch.tensor(m.action_indexes,dtype=torch.long,device=self.device)
        old_log=torch.tensor(m.logprobs,device=self.device)
        with torch.no_grad():_,old_v,_=self.policy_old.evaluate(obs,mask,actions)
        audit=gae(m.rewards,old_v.cpu(),m.is_terminals,[x['episode_id'] for x in m.metadata],
                  [x['physical_step'] for x in m.metadata],self.gamma,self.gae_lambda)
        active=mask.sum(1)>1
        raw=audit['raw'].to(self.device,dtype=torch.float32)
        fixed_adv=actor_advantages(raw,active)
        targets=audit['targets'].to(self.device,dtype=torch.float32)
        before={k:v.detach().clone() for k,v in self.policy.state_dict().items()};logs=[]
        for epoch in range(self.K_epochs):
            for start in range(0,len(actions),self.minibatch_size):
                end=min(len(actions),start+self.minibatch_size);sel=slice(start,end);valid=active[sel]
                lp,value,ent=self.policy.evaluate(obs[sel],mask[sel],actions[sel])
                ratios=torch.exp(lp-old_log[sel].detach())
                surr1=ratios*fixed_adv[sel];surr2=torch.clamp(ratios,1-self.eps_clip,1+self.eps_clip)*fixed_adv[sel]
                actor=-torch.minimum(surr1,surr2)[valid].mean() if valid.any() else lp.sum()*0
                entropy=ent[valid].mean() if valid.any() else ent.sum()*0
                critic=self.MseLoss(value,targets[sel])
                loss=self.A_coeff*actor+self.vf_coeff*critic-self.entropy_coeff*entropy
                self.optimizer.zero_grad();loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(self.policy.parameters(),1.)
                if not torch.isfinite(grad):raise FloatingPointError('F7 nonfinite gradient')
                self.optimizer.step()
                logs.append(dict(actor_loss=float(actor.detach()),critic_loss=float(critic.detach()),entropy=float(entropy.detach()),
                    grad_norm=float(grad),approx_kl=float(((ratios-1)-(lp-old_log[sel])).detach().mean()),
                    clip_fraction=float((abs(ratios-1)>self.eps_clip).float().mean())))
        self.policy_old.load_state_dict(self.policy.state_dict())
        delta=lambda prefix:float(torch.sqrt(sum(((v-before[k])**2).sum() for k,v in self.policy.state_dict().items() if k.startswith(prefix))))
        indices=list(range(min(24,len(actions))))
        return dict(mode=MODE,samples=len(actions),active_samples=int(active.sum()),optimizer_steps=len(logs),
                    actor_delta=delta('actor'),critic_delta=delta('critic'),
                    **{k:float(np.mean([r[k] for r in logs])) for k in logs[0]},
                    gae=dict(n=len(actions),raw_mean=float(audit['raw'].mean()),raw_std=float(audit['raw'].std(unbiased=False)),
                             targets_mean=float(audit['targets'].mean()),pass_lambda1=sum(not x['physical_step'] for x in m.metadata),
                             audit_rows=[dict(index=i,**m.metadata[i],reward=m.rewards[i],done=m.is_terminals[i],
                                   raw=float(audit['raw'][i]),normalized=float(fixed_adv[i]),value_target=float(audit['targets'][i]),
                                   value_old=float(audit['values'][i]),td_delta=float(audit['delta'][i]),
                                   effective_lambda=float(audit['effective_lambda'][i])) for i in indices]))

class F7ReleaseMAPPO(F7PPO):
    def __init__(self,model_paras,train_paras):super().__init__(model_paras,train_paras,policy_class=ReleasePolicy)

class F7UpperPPO(F7PPO):
    def __init__(self,model_paras,train_paras):super().__init__(model_paras,train_paras,policy_class=F3UpperPolicy)
