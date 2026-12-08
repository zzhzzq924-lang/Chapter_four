"""L1 CTDE, conditional masks, PASS/event coordination and real rollout checks."""

import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch

from engine import ActionError
from engine.examples import dag_instance, fixture_instance, shared_fixture, wait_instance
from model import save_instance
from model.examples import example_hrc
from validation.consistency import check_schedule
from third_party.fjsp_gnn_drl.mlp import MLPActor, MLPCritic
from upper.io import seed_everything
from upper.policy import AllocationPolicy
from upper.ppo import PPO
from lower.env import StationEnv, LOCAL_FEATURES
from lower.examples import scripted_wait, training_instance
from lower.io import model_parameters, load_policy, save_policy
from lower.mappo import MAPPO, MultiAgentMemory
from lower.policy import StationPolicy, pack_observation
from lower.train import run_episode, run_training
from lower.evaluate import evaluate

ROOT=Path(__file__).resolve().parents[1]


def params():
    return json.loads((ROOT/'configs/l1_small.json').read_text(encoding='utf-8'))['ppo'] | dict(K_epochs=2)


def drive(env, priorities=()):
    for _ in range(200):
        if env.terminated:
            return env.result()
        mask=env.action_mask()
        actions=np.flatnonzero(mask[1:])+1
        if len(actions):
            priority=lambda a: (priorities.index(env.candidates[env.agent_id][a-1].id) if env.candidates[env.agent_id][a-1].id in priorities else len(priorities),a)
            action=int(min(actions,key=priority))
        else:
            action=0
        env.step(action)
    raise AssertionError('No finite completion')


def test_actual_donor_classes_and_inherited_update_mask_optimizer():
    env=StationEnv(training_instance()); agent=MAPPO(model_parameters(env,8),params())
    assert isinstance(agent.policy.actor,MLPActor) and isinstance(agent.policy.critic,MLPCritic)
    assert MAPPO.update is PPO.update
    assert StationPolicy.act is AllocationPolicy.act
    assert StationPolicy.distribution is AllocationPolicy.distribution
    assert isinstance(agent.optimizer,torch.optim.Adam)
    assert len([n for n,_ in agent.policy.named_modules() if n=='actor'])==1


def test_ctde_actor_never_receives_central_state():
    seed_everything(1);env=StationEnv(training_instance()); p=StationPolicy(model_parameters(env,8))
    local,global_state,mask=env.observe()
    packed=torch.tensor(pack_observation(local,global_state))[None]
    masks=torch.tensor(mask)[None];action=torch.tensor([int(np.flatnonzero(mask)[0])])
    seen=[];p.actor.register_forward_pre_hook(lambda m,args:seen.append(args[0].shape[-1]))
    lp,v,_=p.evaluate(packed,masks,action)
    changed=packed.clone(); changed[:,:,len(LOCAL_FEATURES):]+=1
    lp2,v2,_=p.evaluate(changed,masks,action)
    assert torch.equal(lp,lp2) and not torch.equal(v,v2)
    assert seen==[len(LOCAL_FEATURES),len(LOCAL_FEATURES)]
    # Actual inference invokes no Critic and accepts only LOCAL features.
    p.critic.register_forward_hook(lambda *args:pytest.fail('Critic used during decentralized inference'))
    p.act(local,mask)


def test_padding_and_exact_zero_illegal_probabilities():
    e=StationEnv(example_hrc());p=StationPolicy(model_parameters(e,8))
    assert len({len(qs) for qs in e.candidates.values()})>1
    for _ in e.station_ids:
        obs,_,mask=e.observe()
        dist=p.distribution(torch.tensor(obs)[None],torch.tensor(mask)[None])
        assert torch.equal(dist.probs[0,~torch.tensor(mask)],torch.zeros(int((~mask).sum())))
        assert not mask[1+len(e.candidates[e.agent_id]):].any()
        e.step(int(np.flatnonzero(mask)[0]))


@pytest.mark.parametrize('kind',['WORKER','ROBOT','STATION','OBJECT'])
def test_shared_resources_and_hr_synchronization(kind):
    e=StationEnv(shared_fixture(kind));r=drive(e)
    assert r['valid'] and r['Cmax']==5
    records=r['schedule']['records'];assert records[0]['end']<=records[1]['start']
    if kind in ('WORKER','ROBOT'):
        keys={o['resource']['kind'] for o in r['occupations'] if o['stage_id']=='A'}
        assert keys=={'WORKER','ROBOT','STATION'}
        assert {(o['start'],o['end']) for o in r['occupations'] if o['stage_id']=='A'}=={(0,3)}


def test_duplicate_stage_mask_refresh_after_other_station_start():
    i=fixture_instance([dict(id='S',qs=[dict(mode='H',h='H1',k='K1',p=2),dict(mode='R',r='R2',k='K2',p=3)])])
    e=StationEnv(i);e.step(e.action_for_stage('S'))
    assert e.agent_id=='K2' and not e.action_mask()[1:].any()
    assert len([r for r in e.event_env.get_schedule().records])==1
    assert drive(e)['Cmax']==2


@pytest.mark.parametrize('bad',[-1,1000,True,1.5])
def test_invalid_action_no_partial_environment_or_protocol_mutation(bad):
    e=StationEnv(training_instance());before=(e.event_env.snapshot(),e.cursor,e.round_started,e.decisions.copy())
    with pytest.raises(ActionError):e.step(bad)
    assert before==(e.event_env.snapshot(),e.cursor,e.round_started,e.decisions)


def test_masked_joint_reservation_cannot_leave_partial_booking():
    i=fixture_instance([dict(id='A',qs=[dict(mode='H',h='H',k='K1',p=3)]),dict(id='B',qs=[dict(mode='HR',h='H',r='R',k='K2',p=2)])])
    e=StationEnv(i);e.step(e.action_for_stage('A'));before=e.event_env.snapshot()
    assert not e.action_mask()[1]
    with pytest.raises(ActionError):e.step(1)
    assert e.event_env.snapshot()==before
    assert not any(o.resource.kind=='ROBOT' for o in e.event_env.get_resource_occupations())
    assert drive(e)['valid']


def test_pass_is_not_global_wait_and_active_wait_allowed():
    e=StationEnv(wait_instance());e.step(e.action_for_stage('P'))
    # K2 can start B, but PASS does not advance this nonempty round.
    assert e.action_mask()[1:].any(); e.step(0);assert e.event_env.now==0
    e.step(0);assert e.event_env.now==0
    assert e.action_mask()[1:].any();_,done,info=e.step(0)
    assert not done and info['global_advance'] and info['dt']==4
    assert e.event_env.now==4


def test_no_future_event_last_eligible_agent_cannot_pass():
    i=fixture_instance([dict(id='A',qs=[dict(mode='H',h='H1',k='K1',p=3)]),dict(id='B',qs=[dict(mode='H',h='H2',k='K2',p=2)])])
    e=StationEnv(i);assert e.action_mask()[0];e.step(0)
    assert not e.action_mask()[0] and e.action_mask()[1]
    with pytest.raises(ActionError):e.step(0)
    assert drive(e)['valid']


def test_force_on_earlier_station_when_last_station_not_ready():
    i=fixture_instance([dict(id='A',qs=[dict(mode='H',h='H1',k='K1',p=3)]),dict(id='B',pred=('A',),qs=[dict(mode='H',h='H2',k='K2',p=2)])])
    e=StationEnv(i);assert not e.action_mask()[0]
    assert drive(e)['Cmax']==5


@pytest.mark.parametrize('reserve,expected',[(False,16),(True,14)])
def test_C_wait_paths_same_prefix_both_independently_valid(reserve,expected):
    e,r=scripted_wait(reserve)
    assert r['Cmax']==expected and r['valid']
    assert check_schedule(e.instance,e.event_env.get_schedule()).valid
    p=next(r for r in e.event_env.get_schedule().records if r.stage_id=='P')
    assert (p.start,p.end)==(0,4)
    if reserve:
        assert any(d['action_kind']=='PASS' and d['global_advance'] and d['time']==0 for d in e.decisions)


def test_dag_real_parallel_join_and_true_completion():
    e=StationEnv(dag_instance());r=drive(e)
    records={r['stage_id']:r for r in r['schedule']['records']}
    assert records['A']['start']==records['B']['start']==0
    assert records['C']['start']==5 and r['Cmax']==6
    assert e.event_env.now==6
    completion=[x for x in r['events'] if x['kind']=='TERMINATED'];assert completion[0]['time']==6


def test_hr_stage_release_H4_HR3_R5_and_worker_reuse():
    e=StationEnv(example_hrc())
    plan=[(0,'K1','A1','Q1'),(4,'K1','A2','Q2'),(7,'K1','A3','Q3'),(7,'K2','B1','Q4')]
    for _ in range(100):
        if e.terminated:break
        target=next((p for p in plan if p[:2]==(e.event_env.now,e.agent_id)),None)
        e.step(e.action_for_stage(target[2],target[3]) if target else 0)
        if target:plan.remove(target)
    assert not plan
    r=e.result()
    records={r['stage_id']:(r['start'],r['end']) for r in r['schedule']['records']}
    assert records==dict(A1=(0,4),A2=(4,7),A3=(7,12),B1=(7,9))
    assert not any(o['stage_id']=='A3' and o['resource']['kind']=='WORKER' for o in r['occupations'])
    assert r['Cmax']==12 and r['valid']


def test_multiple_same_time_completions_drained_before_masks():
    i=fixture_instance([dict(id='A',qs=[dict(mode='H',h='H1',k='K1',p=3)]),dict(id='B',qs=[dict(mode='R',r='R1',k='K2',p=3)]),dict(id='C',pred=('A','B'),qs=[dict(mode='HR',h='H1',r='R1',k='K1',p=2)])])
    e=StationEnv(i);r=drive(e)
    assert [(r['time'],r['stage_id']) for r in r['events'] if r['kind']=='COMPLETE' and r['time']==3]==[(3,'A'),(3,'B')]
    assert next(r['start'] for r in r['schedule']['records'] if r['stage_id']=='C')==3


def test_later_release_with_no_start_does_not_false_deadlock():
    i=fixture_instance([dict(id='A',qs=[dict(mode='H',h='H',k='K',p=2)])],release_times={'O':5})
    e=StationEnv(i);assert e.action_mask().tolist()==[True,False]
    _,_,info=e.step(0);assert info['dt']==5
    assert drive(e)['Cmax']==7


def test_multiagent_buffer_team_returns_and_actual_parameter_updates():
    seed_everything(7);e=StationEnv(training_instance());a=MAPPO(model_parameters(e,8),params());m=MultiAgentMemory()
    results=[run_episode(e,a.policy_old,memory=m,episode_id=j) for j in (1,2)]
    assert set(m.agent_ids)==set(e.station_ids) and len(m.agent_ids)==len(m.rewards)
    assert sum(m.is_terminals)==2 and sum(r!=0 for r in m.rewards)==2
    u=a.update(m)
    assert u['actor_delta']>0 and u['critic_delta']>0
    for j,result in enumerate(results,1):
        indexes=[i for i,ep in enumerate(m.episode_ids) if ep==j]
        assert all(u['return_values'][i]==pytest.approx(-result['Cmax']/e.reward_scale) for i in indexes)
        assert sum(m.next_times[i]-m.times[i] for i in indexes)==result['Cmax']
    assert all(torch.equal(p,a.policy_old.state_dict()[k]) for k,p in a.policy.state_dict().items())


def test_mappo_requires_fixed_advantages():
    with pytest.raises(ValueError):MAPPO(model_parameters(StationEnv(training_instance()),8),params()|dict(advantage_mode='legacy'))


def test_separate_inference_and_reproducible_small_training(tmp_path):
    config=json.loads((ROOT/'configs/l1_small.json').read_text(encoding='utf-8')) | dict(seeds=[11],episodes=2,episodes_per_update=2,hidden_dim=8)
    config['ppo']=params()
    a=run_training(config,tmp_path/'a');b=run_training(config,tmp_path/'b')
    assert a==b and a['results'][0]['completion_rate']==1
    for name in ['initial_policy.json','final_policy.json','episodes.json','updates.json']:
        assert (tmp_path/'a/seed_11'/name).read_bytes()==(tmp_path/'b/seed_11'/name).read_bytes()
    result=evaluate(tmp_path/'a/fixed_instance.json',tmp_path/'a/seed_11/final_policy.json',tmp_path/'inference.json',samples=2)
    assert result['complete'] and result['valid'] and len(result['results'])==3
    wrong=StationEnv(replace(training_instance(),id='different'))
    with pytest.raises(ValueError):load_policy(tmp_path/'a/seed_11/final_policy.json',wrong)


def test_independent_checker_rejects_corrupted_output():
    e=StationEnv(dag_instance());drive(e);s=e.event_env.get_schedule()
    assert not check_schedule(e.instance,replace(s,records=s.records[:-1])).valid
    changed=list(s.records);last=changed[-1];changed[-1]=replace(last,start=0,end=last.end-last.start)
    assert not check_schedule(e.instance,replace(s,records=tuple(changed))).valid
