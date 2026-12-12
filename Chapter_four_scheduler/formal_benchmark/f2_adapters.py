"""F2 uses the existing UpperEnv. Its packed present bit completes H2 FEATURES."""
from collections import Counter
import numpy as np
import torch
from upper.h2 import FeedbackPolicy, FeedbackMemory, parameters, FEATURES
from upper.ppo import PPO
from lower.quality import QualityStationEnv
from lower.train import run_episode
from lower.quality_io import load_policy, mapping
from validation.consistency import check_schedule
from .f2_data import S, M, I, BUDGET, resolve, bank
from .algorithms.d3qn import Agent as D3QN
from .algorithms.dqn import Agent as DQN
from .algorithms.ippo import IPPO, IPMemory
from .decoders.d3qn_env import UpperEnv, LowerEnv, LOWER_FEATURES
from .common import export_feedback
from .unified import check_result, check_prefixes
from .f2_sac import SAC


def create(a,layer):
    upper = layer=='upper'
    capacity = BUDGET['factories' if upper else 'capacity']
    width = len(FEATURES) if upper else len(LOWER_FEATURES)+1
    if a in ('DQN','D3QN'):
        cls = DQN if a=='DQN' else D3QN
        return cls(width-1,capacity,**BUDGET['q'])
    if a==S:
        return SAC(capacity,width)
    if upper:
        return PPO(parameters(),BUDGET['upper_ppo'],policy_class=FeedbackPolicy)
    if a==I:
        return IPPO(dict(hidden_dim=32,device='cpu'),BUDGET['lower_ppo'])
    raise ValueError('B0 lower is load only')


def network(a,agent):
    if a in ('DQN','D3QN'):
        return agent.net
    if a==S:
        return agent
    return getattr(agent,'policy',agent)


def load(a,layer,row):
    path = resolve(row)
    if a==M and layer=='lower':
        return load_policy(path,QualityStationEnv(next(iter(bank('local_train').values()))))
    raw = torch.load(path,map_location='cpu',weights_only=True)
    if (raw['method'],raw['layer']) != (a,layer):
        raise ValueError('Incorrect model identity')
    with torch.random.fork_rng():
        model = create(a,layer)
    net = network(a,model)
    net.load_state_dict(raw['weights'],strict=True)
    if not all(torch.isfinite(x).all() for x in net.parameters()):
        raise ValueError('Nonfinite checkpoint')
    net.eval()
    return model


def pick(a,agent,o,training,eps):
    if a==S:
        return agent.act(o,training),None
    if a in (I,M):
        policy = agent.policy_old if training else agent.policy
        return policy.act(o['obs'],o['mask'],sample=training)
    return agent.act(o,eps if training else 0.),None


def learn(a,agent,o,action,lp,reward,nxt,done,mem,interval):
    if a==S:
        agent.learn(o,action,reward,nxt,done)
    elif a in (I,M):
        mem.add(o['obs'],o['mask'],action,lp,reward,done)
    else:
        agent.remember(o,action,reward,nxt,done)
        if agent.transitions%interval==0:
            agent.update()


def local(a,agent,inst,training=False,mem=None,eps=0.):
    if a in (I,M):
        env = QualityStationEnv(inst)
        if a==M:
            mapping(env)
        policy = agent.policy_old if training else network(a,agent)
        for _ in range(len(env.station_ids)*(3*len(inst.stages)+len(inst.orders)+3)):
            local_obs,_,mask = env.observe()
            idx,lp = policy.act(local_obs,mask,sample=training)
            reward,done,_ = env.step(idx)
            if training:
                mem.add_transition(local_obs,mask,idx,lp,reward,done)
            if done:
                break
    else:
        env = LowerEnv(inst,BUDGET['capacity'])
        obs = env.observation()
        for _ in range(2*len(inst.stages)+len(inst.orders)+2):
            idx,lp = pick(a,agent,obs,training,eps)
            nxt,reward,done = env.step(idx)
            if training:
                learn(a,agent,obs,idx,lp,reward,nxt,done,mem,4)
            obs = nxt
            if done:
                break
    if not env.terminated:
        raise RuntimeError('Incomplete local schedule')
    check_schedule(inst,env.event_env.get_schedule()).require_valid()
    return dict(_env=env.event_env,decisions=env.decisions,lower_policy=a)


def counts(decisions):
    starts = sum(d['action']!=0 for d in decisions)
    waits = sum(d['next_time']>d['time'] for d in decisions)
    return Counter(START=starts,WAIT=waits,physical=starts+waits,micro=len(decisions),
                   PASS=sum(d.get('action_kind')=='PASS' for d in decisions))


def system(a,upper,lower,inst,training=False,mem=None,eps=0.,lower_sha=None):
    stats = Counter()
    def run(projected):
        result = local(a,lower,projected)
        stats.update(counts(result['decisions']))
        stats['factory_executions'] += 1
        result['lower_sha'] = lower_sha
        return result
    env = UpperEnv(inst,3,run)
    obs = env.observe()
    actions = []
    while not env.terminated:
        idx,lp = pick(a,upper,obs,training,eps)
        nxt,r,done = env.step(idx)
        if training:
            learn(a,upper,obs,idx,lp,r,nxt,done,mem,1)
        actions.append(dict(order=env.orders[env.index-1].id,factory=env.factory_ids[idx],
                            mask=obs['mask'].tolist(),action=idx,reward=r,partial=env.partial,
                            method=a,lower_sha=lower_sha))
        obs = nxt
    result = dict(**export_feedback(env.feedback),allocation_decisions=actions,
                  prefixes=env.prefixes,counts=dict(stats,upper=len(actions)))
    check_prefixes(inst,result)
    check_result(inst,result)
    return result
