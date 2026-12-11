"""RP6 diagnostic wrappers must leave frozen production code and models unchanged."""
from pathlib import Path
import numpy as np
import pytest
import torch

from allocation.coordinator import project_factory
from formal_benchmark.aligned_data import dataset
from formal_benchmark.cross_stage_data import allocations
from lower.quality import QualityStationEnv
from lower.train import run_episode
from lower.quality_io import load_policy, sha256
from lower.cross_warmstart_io import load_policy as load_warm
from diagnostics.rp6.protocol import ROOT, RP5, freeze, verify, ARMS
from diagnostics.rp6.replay import (make_env, replay, finish, fingerprint, decision,
                                    canonical, action_index)
from diagnostics.rp6.action import contention
from upper.ppo import frozen_active_advantages


@pytest.fixture(scope='module')
def local():
    i=dataset('train')['aligned_train_00']
    a=allocations(i,0)['round_robin']
    return project_factory(i,a,i.factories[0].id)


def test_frozen_inputs_and_model_width(local):
    m=freeze()
    assert verify(m)
    a=make_env(local,ARMS[0]);b=make_env(local,ARMS[1])
    old=load_policy(RP5/'quality_continue_20262111/best.json',a)
    warm=load_warm(RP5/'cross_warmstart_20262111/best.json',b)
    assert old.actor.linears[0].weight.shape[1]==31
    assert warm.actor.linears[0].weight.shape[1]==40
    assert old.actor.linears[0].weight.isfinite().all()
    assert warm.actor.linears[0].weight.isfinite().all()
    assert m['checkpoints']['quality_continue_20262111']['sha256']==sha256(RP5/'quality_continue_20262111/best.json')


@pytest.mark.parametrize('arm',ARMS)
def test_b0_wrapper_matches_original_greedy(local,arm):
    if arm==ARMS[0]:
        from lower.quality import QualityStationEnv
        loader=load_policy
    else:
        from lower.cross_warmstart import WarmStationEnv
        loader=load_warm
    name=f'{arm}_20262111/best.json'
    base=loader(RP5/name,loader_env:= (QualityStationEnv(local) if arm==ARMS[0] else WarmStationEnv(local)))
    original=run_episode(loader_env,base,sample=False)
    wrapped=finish(make_env(local,arm),base)
    assert wrapped['Cmax']==original['Cmax']
    assert wrapped['schedule']==original['schedule']
    keys=('agent_id','time','next_time','action_kind','alternative_id','stage_id','mask','global_advance')
    assert [tuple(d[k] for k in keys) for d in wrapped['decisions']]==[
        tuple(d[k] for k in keys) for d in original['decisions']]


def test_same_prefix_replay_and_fresh_token(local):
    env=make_env(local,ARMS[0]);p=load_policy(RP5/'quality_continue_20262111/best.json',env)
    prefix=[]
    for _ in range(3):
        d=decision(env,p);move=canonical(env,d['action'])
        prefix.append(move);env.step(d['action'])
    clone=replay(local,ARMS[0],prefix)
    assert fingerprint(env,True)==fingerprint(clone,True)
    assert env.event_env.state_version==clone.event_env.state_version
    if not clone.terminated:
        d=decision(clone,p);move=canonical(clone,d['action'])
        assert action_index(clone,move)==d['action']


@pytest.mark.parametrize('mode',('B0','B1','B2','B3'))
def test_order_wrapper_keeps_real_valid_schedule(local,mode):
    env=make_env(local,ARMS[0],mode,20269061)
    p=load_policy(RP5/'quality_continue_20262111/best.json',env)
    out=finish(env,p)
    assert out['valid'] and out['Cmax']==out['schedule']['observed_time']
    assert all(d['dt']==0 or d['global_advance'] for d in out['decisions'])
    assert all(x['kind'] in ('START','PASS') for x in out['moves'])


def test_pass_is_not_automatic_global_wait(local):
    env=make_env(local,ARMS[0])
    if env.action_mask()[0]:
        now=env.event_env.now
        env.step(0)
        if env.cursor:
            assert env.event_env.now==now


def test_fixed_active_advantage_matches_source_formula():
    returns=torch.tensor([-2.,-2.,-4.,-4.])
    old=torch.tensor([-3.,-1.,-3.,-5.])
    active=torch.tensor([True,True,False,True])
    raw=returns-old
    expected=(raw[active]-raw[active].mean())/raw[active].std(unbiased=False)
    actual=frozen_active_advantages(returns,old,active)
    assert torch.allclose(actual[active],expected)
    assert actual[~active].eq(0).all()
    assert actual[0]>0 and actual[1]<0


def test_same_state_actor_masks_are_own_version(local):
    a=make_env(local,ARMS[0]);b=make_env(local,ARMS[1])
    pa=load_policy(RP5/'quality_continue_20262111/best.json',a)
    pb=load_warm(RP5/'cross_warmstart_20262111/best.json',b)
    assert fingerprint(a)==fingerprint(b)
    da,db=decision(a,pa),decision(b,pb)
    assert len(a.local_observation()[0])==31
    assert len(b.local_observation()[0])==40
    assert da['mask']==db['mask']
    assert np.isclose(sum(x['prob'] for x in da['legal']),1)
    assert np.isclose(sum(x['prob'] for x in db['legal']),1)


def test_illegal_forced_action_does_not_mutate(local):
    env=make_env(local,ARMS[0])
    before=fingerprint(env,True)
    with pytest.raises(ValueError,match='outside fresh legal mask'):
        action_index(env,dict(station_id=env.agent_id,kind='START',
                              stage_id='not_a_stage',alternative_id='not_an_alternative'))
    assert fingerprint(env,True)==before


def test_real_shared_resource_pairs_exclude_same_stage(local):
    env=make_env(local,ARMS[0])
    for pair in contention(env):
        assert pair['first']['station_id']!=pair['second']['station_id']
        assert pair['first']['stage_id']!=pair['second']['stage_id']
        assert pair['shared_resources']
        assert all(kind!='STATION' for kind,_ in pair['shared_resources'])


def test_terminal_and_incremental_reward_telescope(local):
    env=make_env(local,ARMS[0])
    p=load_policy(RP5/'quality_continue_20262111/best.json',env)
    r=finish(env,p)
    c0=sum(d['reward'] for d in r['decisions'])
    c1=sum(-d['dt']/env.reward_scale for d in r['decisions'])
    assert np.isclose(c0,c1)
    assert np.isclose(c1,-r['Cmax']/env.reward_scale)
    assert sum(d['reward']!=0 for d in r['decisions'])==1


@pytest.mark.parametrize('station_count',(2,3))
@pytest.mark.parametrize('arm',ARMS)
def test_multistation_b0_exact_schedule_and_decisions(station_count,arm):
    from formal_benchmark.aligned_data import local_bank
    from lower.cross_warmstart import WarmStationEnv
    factory=next(x for x in local_bank().values() if len(x.stations)==station_count)
    cls=QualityStationEnv if arm==ARMS[0] else WarmStationEnv
    loader=load_policy if arm==ARMS[0] else load_warm
    original_env=cls(factory)
    model=loader(RP5/f'{arm}_20262112/best.json',original_env)
    original=run_episode(original_env,model,sample=False)
    wrapped=finish(make_env(factory,arm),model)
    assert wrapped['schedule']==original['schedule']
    assert wrapped['Cmax']==original['Cmax']
    keys=('agent_id','time','next_time','action_kind','alternative_id','stage_id','mask','global_advance')
    assert [tuple(d[k] for k in keys) for d in wrapped['decisions']]==[
        tuple(d[k] for k in keys) for d in original['decisions']]


def test_diagnostic_order_changes_only_turn_priority():
    from formal_benchmark.aligned_data import local_bank
    factory=next(x for x in local_bank().values() if len(x.stations)==3)
    baseline=make_env(factory,ARMS[0],'B0')
    reverse=make_env(factory,ARMS[0],'B1')
    assert baseline.station_ids==reverse.station_ids
    assert baseline.turn_order==reverse.turn_order[::-1]
    assert baseline.candidates==reverse.candidates
    assert baseline.instance.digest==reverse.instance.digest
