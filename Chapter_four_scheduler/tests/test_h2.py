from dataclasses import replace
import numpy as np
import pytest
import torch
from evaluation.h2_train import LOWERS, freeze, ROOT, episode
from upper.h2 import FeedbackEnv, FeedbackPolicy, FeedbackMemory, parameters, save, load, FEATURES
from upper.ppo import PPO
from model import load_instance


@pytest.fixture
def instance():
    freeze(); return load_instance(ROOT/'instances/train_0.json')


def test_prefix_excludes_future_orders_and_independent_check(instance):
    env=FeedbackEnv(instance,lower_policy='mappo',lower_checkpoint=LOWERS[51])
    env.step(0)
    p=env.prefix_feedback[-1]
    assert p['assigned_orders']==['O1']
    stage_ids={r['stage_id'] for r in p['schedule']['records']}
    assert stage_ids=={s.id for s in instance.stages if s.order_id=='O1'}
    # Future durations must not change the prefix execution or feedback fields.
    future={s.id for s in instance.stages if s.order_id!='O1'}
    modified=replace(instance,alternatives=tuple(replace(q,duration=q.duration+1) if q.stage_id in future else q for q in instance.alternatives),time_upper_bound=instance.time_upper_bound+len(instance.alternatives))
    other=FeedbackEnv(modified,lower_policy='mappo',lower_checkpoint=LOWERS[51]); other.step(0)
    assert other.partial==env.partial
    assert np.array_equal(other.observation()[:,-7:],env.observation()[:,-7:])


def test_illegal_assignment_no_mutation(instance):
    env=FeedbackEnv(instance,lower_policy='mappo',lower_checkpoint=LOWERS[51]); before=env.observation().copy()
    with pytest.raises(ValueError): env.step(99)
    assert env.index==0 and env.assignments=={} and np.array_equal(before,env.observation())


def test_pool_padding_and_factory_permutation_invariance(instance):
    env=FeedbackEnv(instance,lower_policy='mappo',lower_checkpoint=LOWERS[51]); policy=FeedbackPolicy(parameters())
    obs=torch.tensor(env.observation())[None]; mask=torch.tensor(env.action_mask())[None]; a=torch.tensor([0])
    lp,v,_=policy.evaluate(obs,mask,a)
    padded=torch.cat([obs,torch.zeros(1,3,len(FEATURES))],1); m=torch.cat([mask,torch.zeros(1,3,dtype=torch.bool)],1)
    lp2,v2,_=policy.evaluate(padded,m,a)
    assert torch.allclose(lp,lp2) and torch.allclose(v,v2,atol=1e-6)
    _,v3,_=policy.evaluate(obs.flip(1),mask.flip(1),torch.tensor([obs.shape[1]-1]))
    assert torch.allclose(v,v3,atol=1e-6)
    assert (policy.distribution(padded,m).probs[~m]==0).all()


def test_mixed_factory_memory_padding(instance):
    memory=FeedbackMemory()
    for count in [2,3]:
        obs=np.ones((count,len(FEATURES)),dtype=np.float32); mask=np.ones(count,dtype=bool)
        memory.add(obs,mask,0,0.,-1.,True)
    result=memory.padded()
    assert result.observations[0].shape==result.observations[1].shape
    assert not result.masks[0][-1] and result.observations[0][-1,-1]==0
    assert memory.observations[0].shape[0]==2


def test_checkpoint_cross_instance_and_version(tmp_path):
    path=tmp_path/'h2.json'; policy=FeedbackPolicy(parameters()); save(path,policy); restored=load(path)
    assert all(torch.equal(a,b) for a,b in zip(policy.parameters(),restored.parameters()))
    path.write_text(path.read_text().replace('h2-real-partial-feedback-v1','unknown'))
    with pytest.raises(ValueError): load(path)


@pytest.mark.parametrize('name',['train_0','train_1','test_5'])
def test_full_real_execution_different_factory_counts(name):
    freeze(); instance=load_instance(ROOT/'instances'/(name+'.json'))
    result=episode(instance,53,FeedbackPolicy(parameters()))
    assert result['valid'] and result['Cmax']==max(r['end'] for r in result['schedule']['records'])
    assert len(result['assignments'])==len(instance.orders)
    assert result['reward']==pytest.approx(-result['Cmax']/instance.time_upper_bound)


def test_data_splits_frozen_disjoint():
    splits=freeze(); digests=[load_instance(ROOT/'instances'/(n+'.json')).digest for names in splits.values() for n in names]
    assert len(set(digests))==7
    assert FeedbackPolicy.act is __import__('upper.policy',fromlist=['AllocationPolicy']).AllocationPolicy.act
    assert 'update' not in FeedbackPolicy.__dict__
