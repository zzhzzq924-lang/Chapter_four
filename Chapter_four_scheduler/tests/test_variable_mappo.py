"""L2 variable tokens, buffer padding, cross-instance inference and real feedback."""

import itertools
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch

from allocation.coordinator import FactoryCoordinator
from engine import EventEnv
from engine.examples import wait_instance
from model import FactoryAssignment,load_instance,feasible_factories_by_order
from upper.env import AllocationEnv
from upper.io import seed_everything
from upper.ppo import PPO
from upper.policy import AllocationPolicy
from lower.env import LOCAL_FEATURES
from lower.train import run_episode
from lower.variable import *
from lower.variable_io import parameters,save_policy,load_policy,structure
from lower.variable_examples import instances
from lower.variable_train import run_training
from validation.consistency import check_schedule

ROOT=Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT/'configs/l2_small.json').read_text(encoding='utf-8'))


@pytest.fixture
def checkpoint(tmp_path):
    seed_everything(3);p=VariablePolicy(parameters(8));path=tmp_path/'model.json'
    save_policy(path,p,parameters(8),['training-digest-does-not-match-tests'])
    return path


@pytest.mark.parametrize('name',list(instances()[0]|instances()[1]))
def test_one_weight_file_runs_every_size_without_digest_binding(checkpoint,name):
    i=(instances()[0]|instances()[1])[name];e=VariableStationEnv(i);p=load_policy(checkpoint,e)
    r=run_episode(e,p,sample=False)
    assert r['valid'] and r['complete'] and check_schedule(i,e.event_env.get_schedule()).valid
    assert p.critic.head.linears[0].in_features==2*8+C


def test_mixed_size_buffer_padding_nonmutating_and_inherited_real_updates():
    seed_everything(4);a=VariableMAPPO(parameters(8),config()['ppo']);m=VariableMemory()
    for n,i in enumerate(instances()[0].values()):run_episode(VariableStationEnv(i),a.policy_old,memory=m,episode_id=n)
    shapes=[o.shape for o in m.observations];original=[o.clone() for o in m.observations]
    assert len({o.shape[0] for o in original})>1
    padded=m.padded();assert len({o.shape for o in padded.observations})==1
    for o,before,new,mask in zip(m.observations,original,padded.observations,padded.masks):
        assert torch.equal(o,before) and not mask[len(o):].any()
        assert torch.equal(new[:len(o)],o)
    assert [o.shape for o in m.observations]==shapes
    encoder_before={k:v.clone() for k,v in a.policy.critic.encoder.state_dict().items()}
    u=a.update(padded)
    assert VariableMAPPO.update is PPO.update and u['actor_delta']>0 and u['critic_delta']>0
    assert any(not torch.equal(v,a.policy.critic.encoder.state_dict()[k]) for k,v in encoder_before.items())
    assert VariablePolicy.distribution is AllocationPolicy.distribution and VariablePolicy.act is AllocationPolicy.act


def test_masked_pool_ignores_padding_and_is_entity_permutation_invariant():
    seed_everything(1);e=VariableStationEnv(next(iter(instances()[0].values())));p=VariablePolicy(parameters(8))
    local,central,mask=e.observe();obs,legal=pack(local,central,mask)
    x=torch.tensor(obs)[None];m=torch.tensor(legal)[None];action=torch.tensor([int(np.flatnonzero(legal)[0])])
    lp,v,_=p.evaluate(x,m,action)
    added=torch.randn(1,7,PACKED_DIM)*100
    added[:,:,L+E]=0
    extra=torch.cat((x,added),dim=1);extra_mask=torch.nn.functional.pad(m,(0,7),value=False)
    lp2,v2,_=p.evaluate(extra,extra_mask,action)
    assert torch.allclose(lp,lp2,atol=1e-6) and torch.allclose(v,v2,atol=1e-6)
    swapped=x.clone();swapped[:,:,L:L+E+1]=x[:,torch.arange(x.shape[1]-1,-1,-1),L:L+E+1]
    lp3,v3,_=p.evaluate(swapped,m,action)
    assert torch.equal(lp,lp3) and torch.allclose(v,v3,atol=1e-6)


def test_local_actor_no_global_leak_and_padding_probability_zero():
    e=VariableStationEnv(next(iter(instances()[0].values())));p=VariablePolicy(parameters(8))
    local,central,mask=e.observe();obs,legal=pack(local,central,mask);x=torch.tensor(obs)[None]
    m=torch.tensor(legal)[None];action=torch.tensor([int(np.flatnonzero(legal)[0])])
    lp,v,_=p.evaluate(x,m,action);x2=x.clone();x2[:,:,L:L+E]+=3
    lp2,v2,_=p.evaluate(x2,m,action);assert torch.equal(lp,lp2) and not torch.equal(v,v2)
    probs=p.distribution(x[:,:,:L],m).probs
    assert torch.equal(probs[~m],torch.zeros_like(probs[~m]))


@pytest.mark.parametrize('tamper',['feature','semantics','weights'])
def test_invalid_checkpoint_structure_or_weights_rejected(checkpoint,tamper):
    d=json.loads(checkpoint.read_text());
    if tamper=='feature':d['structure']['feature_version']='unknown'
    elif tamper=='semantics':d['structure']['local_features'][0]='START_NOT_PASS'
    else:d['state_dict']['actor.linears.0.weight'][0][0]=float('inf')
    checkpoint.write_text(json.dumps(d))
    with pytest.raises(ValueError):load_policy(checkpoint,VariableStationEnv(next(iter(instances()[0].values()))))


def test_runtime_candidate_mapping_must_match_this_instance(checkpoint):
    e=VariableStationEnv(next(iter(instances()[0].values())))
    e.candidates[e.agent_id]=tuple(reversed(e.candidates[e.agent_id]))
    with pytest.raises(ValueError,match='mapping'):load_policy(checkpoint,e)


def test_checkpoint_load_does_not_consume_upper_rng(checkpoint):
    e=VariableStationEnv(next(iter(instances()[0].values())));before=torch.get_rng_state().clone()
    load_policy(checkpoint,e);assert torch.equal(before,torch.get_rng_state())


@pytest.mark.parametrize('reserve,expected',[(False,16),(True,14)])
def test_variable_wrapper_preserves_fixed_prefix_WAIT_paths(reserve,expected):
    e=VariableStationEnv(wait_instance());plan=[(0,'K1','P')]
    plan += [(4,'K1','A_HR'),(7,'K1','A_R'),(7,'K2','B')] if reserve else [(0,'K2','B'),(7,'K1','A_HR'),(10,'K1','A_R')]
    for _ in range(100):
        if e.terminated:break
        p=next((p for p in plan if p[:2]==(e.event_env.now,e.agent_id)),None)
        e.step(e.action_for_stage(p[2]) if p else 0)
        if p:plan.remove(p)
    assert not plan and e.result()['Cmax']==expected and e.result()['valid']


def fixed_instance():return load_instance(ROOT/'reports/P4_C03_U1/train/fixed_instance.json')


@pytest.mark.parametrize('o3,o4',itertools.product(('F1','F2'),repeat=2))
def test_four_allocations_execute_shared_frozen_model_in_real_env(checkpoint,o3,o4,monkeypatch):
    i=fixed_instance();assignment=FactoryAssignment((('O1','F1'),('O2','F2'),('O3',o3),('O4',o4)))
    calls=[];original=EventEnv.step
    def step(env,action):calls.append(env._factory);return original(env,action)
    monkeypatch.setattr(EventEnv,'step',step)
    c=FactoryCoordinator(i,lower_policy='mappo',lower_checkpoint=checkpoint)
    first=c.execute(assignment);count=len(calls);again=c.execute(assignment)
    assert len(calls)==2*count and set(calls)=={'F1','F2'}
    assert first.Cmax==again.Cmax==max(r['Cmax'] for r in first.factory_runs.values())
    assert first.Cmax==max(r.end for r in first.schedule.records) and check_schedule(i,first.schedule).valid
    assert len({r['lower_checkpoint_sha256'] for r in first.factory_runs.values()})==1


def test_allocation_reward_uses_actual_mappo_feedback_and_frozen_file(checkpoint):
    e=AllocationEnv(fixed_instance(),lower_policy='mappo',lower_checkpoint=checkpoint)
    rewards=[]
    while not e.terminated:
        _,_,r,_,feedback=e.step(int(np.flatnonzero(e.action_mask())[0]));rewards.append(r)
    assert rewards[:-1]==[0,0,0] and rewards[-1]==pytest.approx(-feedback.Cmax/e.reward_scale)
    assert check_schedule(e.instance,feedback.schedule).valid
    checkpoint.write_text(checkpoint.read_text()+' ')
    with pytest.raises(ValueError,match='changed'):e.coordinator.execute(feedback.schedule.assignments)


@pytest.mark.parametrize('kwargs',[dict(lower_policy='unknown'),dict(lower_policy='mappo'),dict(lower_policy='fixed',lower_checkpoint='x')])
def test_bad_strategy_configuration_rejected(kwargs):
    with pytest.raises(ValueError):FactoryCoordinator(fixed_instance(),**kwargs)


def test_cross_order_group_out_of_scope_rejected_for_mappo(checkpoint):
    i=fixed_instance();s1=next(s for s in i.stages if s.order_id=='O1');s2=next(s for s in i.stages if s.order_id=='O2')
    i=replace(i,stages=tuple(replace(s,object_ids=s1.object_ids) if s.id==s2.id else s for s in i.stages))
    with pytest.raises(ValueError,match='order-local'):FactoryCoordinator(i,lower_policy='mappo',lower_checkpoint=checkpoint)


def test_multisize_training_entry_reproducible(tmp_path):
    c=config()|dict(seeds=[9],episodes=3,episodes_per_update=3,hidden_dim=8,eval_samples=0)
    c['ppo']=c['ppo']|dict(K_epochs=1)
    a=run_training(c,tmp_path/'a');b=run_training(c,tmp_path/'b')
    assert a==b and a['results'][0]['completion_rate']==1
    assert (tmp_path/'a/seed_9/final_policy.json').read_bytes()==(tmp_path/'b/seed_9/final_policy.json').read_bytes()


def test_frozen_lower_upper_finetune_entry(checkpoint,tmp_path):
    from evaluation.hierarchical import run_experiment
    c=json.loads((ROOT/'configs/l2_hierarchical.json').read_text(encoding='utf-8'))
    c.update(instance_path=str(ROOT/c['instance_path']),upper_checkpoint=str(ROOT/c['upper_checkpoint']),lower_checkpoint=str(checkpoint),episodes=2,episodes_per_update=2)
    r=run_experiment(c,tmp_path/'hierarchy')
    assert len(r['comparisons'])==4 and r['validity_rate']==1
    assert r['lower_checkpoint_sha256_before']==r['lower_checkpoint_sha256_after']
    assert r['critic_updated'] and (tmp_path/'hierarchy/final_upper_execution.json').exists()
