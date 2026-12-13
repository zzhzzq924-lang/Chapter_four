from dataclasses import replace
import numpy as np
import pytest
from engine.examples import fixture_instance,wait_instance
from lower.f7_release_env import F7ReleaseStationEnv
from lower.f3_release_env import ReleaseStationEnv
from upper.f7_trial_env import prefix_reward
from model.examples import example_hrc,examples
from formal_benchmark.f7_runtime import initialize,local_rollout,FactoryCache,make_upper_env

def test_prefix_decrease_is_positive_and_telescopes():
    seq=[0,5,5,3,9]
    rewards=[prefix_reward(a,b,10) for a,b in zip(seq,seq[1:])]
    assert rewards==[-.5,0,.2,-.6]
    assert sum(rewards)==pytest.approx(-.9)

def test_lower_release_active_wait_parallel_and_terminal_reward():
    i=wait_instance();i=replace(i,orders=tuple(replace(o,release_time=3) for o in i.orders))
    env=F7ReleaseStationEnv(i);rewards=[]
    for _ in range(100):
        if env.terminated:break
        mask=env.action_mask();choices=env.candidates[env.agent_id];records={r['stage_id'] for r in env.event_env.snapshot()['records']}
        desired='P' if 'P' not in records else 'A_HR' if 'A_HR' not in records else 'A_R' if 'A_R' not in records else 'B'
        indices=[j for j,q in enumerate(choices,1) if q.stage_id==desired and mask[j]]
        action=indices[0] if indices else 0
        if action==0 and not mask[0]:action=int(np.flatnonzero(mask)[0])
        reward,done,info=env.step(action);rewards.append(reward)
        assert env.decisions[-1]['reward']==reward
        assert info['physical_step']==bool(action or info['dt']>0)
    assert env.terminated and env.event_env.now==17
    assert sum(rewards)==pytest.approx(-17/env.reward_scale)
    assert any(x['action_kind']=='PASS' and x['dt']==0 for x in env.decisions)
    assert any(x['time']==0 and x['next_time']==3 for x in env.decisions)
    hr=[o for o in env.event_env.get_resource_occupations() if o.stage_id=='A_HR']
    assert len({(o.start,o.end) for o in hr})==1

def test_inherited_actor_observation_and_schedule_unchanged():
    i=example_hrc();old=ReleaseStationEnv(i);new=F7ReleaseStationEnv(i)
    for _ in range(100):
        a=old.observe();b=new.observe()
        assert np.array_equal(a[0],b[0]) and np.array_equal(a[2],b[2])
        if old.terminated:break
        action=int(np.flatnonzero(a[2])[0]);old.step(action);new.step(action)
    assert old.terminated and old.event_env.get_schedule()==new.event_env.get_schedule()

def test_upper_cached_and_uncached_features_actions_and_records_match():
    lower,_=initialize('lower',20268411);inst=examples()['example_distributed.json']
    cached=FactoryCache(lower,'test',True);uncached=FactoryCache(lower,'test',False)
    a=make_upper_env(inst,cached);b=make_upper_env(inst,uncached)
    rewards=[]
    while not a.terminated:
        oa=a.observe();ob=b.observe()
        assert np.array_equal(oa['obs'],ob['obs']) and np.array_equal(oa['mask'],ob['mask'])
        oid=a.orders[a.index].id;action=int(np.flatnonzero(oa['mask'])[0])
        _,r,_,_=a.step(action);b.step(action);rewards.append(r)
        assert set(a.assignments)=={o.id for o in inst.orders[:a.index]}
    assert a.feedback.schedule==b.feedback.schedule
    assert sum(rewards)==pytest.approx(-a.feedback.Cmax/a.reward_scale)
    assert cached.hits>0
