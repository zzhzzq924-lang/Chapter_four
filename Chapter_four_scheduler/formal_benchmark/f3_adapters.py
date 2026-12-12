"""F3 adapters joining ReleaseStationEnv, TrialEnv and the existing EventEnv."""
from collections import Counter
from pathlib import Path
import time, torch, numpy as np
from lower.f3_release_env import ReleaseStationEnv
from lower.f3_release_policy import ReleaseMAPPO, ReleaseMemory, parameters as lower_parameters
from upper.f3_trial_env import F3TrialEnv
from upper.f3_trial_policy import F3UpperPPO, F3UpperMemory, parameters as upper_parameters
from upper.io import seed_everything
from formal_benchmark.common import execute_assignment, export_feedback
from validation.consistency import check_schedule
from model import FactoryAssignment
from .f2_data import BUDGET
from .f3_data import OUT, resolve3, bank

def lower(agent,instance,training=False,memory=None,eps=0.0):
    env=ReleaseStationEnv(instance)
    policy=agent.policy_old if training else agent.policy
    for _ in range(len(env.station_ids)*(3*len(env.instance.stages)+len(env.instance.orders)+4)):
        local,central,mask=env.observe()
        a,lp=policy.act(local,mask,sample=training)
        reward,done,info=env.step(a)
        if training:
            memory.add_transition(local,central,mask,a,lp,info,0)
        if done:break
    if not env.terminated: raise RuntimeError('F3 lower incomplete')
    check_schedule(instance,env.event_env.get_schedule()).require_valid()
    return dict(_env=env.event_env,decisions=env.decisions,lower_policy='F3-PPO-MAPPO',
                release_details=env.last_release_detail)

def counts(decisions):
    return Counter(START=sum(d['action']!=0 for d in decisions),
                   WAIT=sum(d['next_time']>d['time'] for d in decisions),
                   PASS=sum(d.get('action_kind')=='PASS' for d in decisions),
                   micro=len(decisions),physical=sum(d['action']!=0 for d in decisions)+
                   sum(d['next_time']>d['time'] for d in decisions))

def execute(agent,instance,assignment):
    return execute_assignment(instance,assignment,lambda x:lower(agent,x))

def system(upper,lower_agent,instance,training=False,memory=None):
    stats=Counter()
    def runner(projected,assignment=None):
        if assignment is None:
            return lower(lower_agent,projected)
        return execute(lower_agent,projected,assignment)
    env=F3TrialEnv(instance,3,runner)
    env.reset()
    obs=env.observe()
    actions=[]
    while not env.terminated:
        a,lp=(upper.policy_old if training else upper.policy).act(obs['obs'],obs['mask'],sample=training)
        nxt,r,done=env.step(a)
        if training: memory.add(obs['obs'],obs['mask'],a,lp,r,done)
        actions.append(dict(order=env.orders[env.index-1].id,factory=env.factory_ids[a],action=a,
                            mask=obs['mask'].tolist(),method='F3-PPO-MAPPO'))
        obs=nxt if isinstance(nxt,dict) else env.observe()
    if env.feedback is None: raise RuntimeError('F3 upper incomplete')
    result=export_feedback(env.feedback)
    result['allocation_decisions']=actions
    result['prefixes']=env.prefixes
    result['counts']=dict(stats,upper=len(actions))
    return result

def make_env(instance,lower_agent):
    def runner(projected,assignment=None):
        if assignment is None:
            return lower(lower_agent,projected)
        return execute(lower_agent,projected,assignment)
    return F3TrialEnv(instance,3,runner)
