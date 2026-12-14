from types import SimpleNamespace as NS
import numpy as np
import torch
from upper.policy import AllocationPolicy
from diagnostics.run_actor_coordination_diagnosis import behavior,Capture,schedule_signature
from diagnostics.actor_coordination_report import critical


def test_same_state_peer_distribution_and_masks():
    policy=AllocationPolicy(dict(feature_dim=2,hidden_dim=4));policy.eval()
    obs=np.ones((3,2),dtype=np.float32);mask=np.array([True,False,True])
    row=behavior(policy,{'same':NS(policy=policy)},obs,mask)
    assert row['probabilities'][1]==0 and abs(sum(row['probabilities'])-1)<1e-6
    assert not row['peers']['same']['changed'] and abs(row['peers']['same']['KL'])<1e-8
    assert row['legal_count']==2


def test_capture_preserves_argmax_and_weights():
    policy=AllocationPolicy(dict(feature_dim=2,hidden_dim=4));policy.eval()
    before={k:v.clone() for k,v in policy.state_dict().items()};capture=Capture(policy)
    obs=np.ones((2,2),dtype=np.float32);mask=np.array([True,True])
    assert capture.act(obs,mask,False)==policy.act(obs,mask,False)
    assert len(capture.rows)==1
    assert all(torch.equal(v,policy.state_dict()[k]) for k,v in before.items())


def test_schedule_identity_ignores_reward_but_not_timing():
    a=dict(Cmax=2,schedule=dict(assignments={},records=[dict(stage_id='a',start=0,end=2)]),reward=0)
    b=dict(a,reward=-2)
    assert schedule_signature(a)==schedule_signature(b)
    b=dict(a,Cmax=3)
    assert schedule_signature(a)!=schedule_signature(b)


def test_realized_path_respects_release_and_explicit_wait():
    instance=NS(stages=[NS(id='a',order_id='o1',predecessors=(),object_ids=()),NS(id='b',order_id='o2',predecessors=('a',),object_ids=())],
        orders=[NS(id='o1',release_time=0),NS(id='o2',release_time=10)],
        alternatives=[NS(id='qa',station_id='k',worker_id='h',robot_id=None,duration=2),NS(id='qb',station_id='k',worker_id='h',robot_id=None,duration=3)])
    result=dict(schedule=dict(records=[dict(stage_id='a',chosen_alternative_id='qa',start=0,end=2),dict(stage_id='b',chosen_alternative_id='qb',start=12,end=15)]))
    path=critical(instance,result)
    assert path==[dict(kind='order_release',time=10),dict(kind='stage',stage='b',explicit_idle=2,duration=3)]
