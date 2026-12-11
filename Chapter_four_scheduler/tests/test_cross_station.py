"""RP4 mechanism/compatibility tests, not assertions of trained superiority."""
from dataclasses import replace
import json
import numpy as np
import pytest
import torch
from engine.examples import fixture_instance,wait_instance
from engine import StartAction
from lower.cross_station import (CrossStationEnv,CrossMAPPO,CrossMemory,QL,X,PACKED_DIM,
                                  RISK_FEATURES,COORD_FEATURES,pack)
from lower.cross_station_io import parameters,save_policy,load_policy
from lower.quality import QualityStationEnv,QualityMAPPO
from lower.quality_io import parameters as old_parameters,save_policy as old_save,load_policy as old_load
from lower.train import run_episode
from formal_benchmark.run_aligned_training import LOWER_CONFIG
from formal_benchmark.run_cross_station import logprob_error
from formal_benchmark.cross_data import test_bank as locked_bank
from upper.io import seed_everything

torch.set_num_threads(1)


def targeted():
    return fixture_instance([
        dict(id='A',qs=[dict(mode='R',r='R1',k='K1',p=2)]),
        dict(id='D',qs=[dict(mode='H',h='H2',k='K1',p=3)]),
        dict(id='B',qs=[dict(mode='R',r='R1',k='K2',p=1)]),
        dict(id='C',pred=('B',),qs=[dict(mode='H',h='H1',k='K2',p=20)])])


def mixed():
    return fixture_instance([
        dict(id='A',objects=('G',),qs=[dict(mode='HR',h='H1',r='R1',k='K1',p=2)]),
        dict(id='B',qs=[dict(mode='R',r='R1',k='K2',p=3)]),
        dict(id='C',objects=('G',),qs=[dict(mode='H',h='H2',k='K3',p=4)]),
        dict(id='D',qs=[dict(mode='R',r='R2',k='K3',p=5)])])


def index(env,stage):return next(n for n,q in enumerate(env.candidates[env.agent_id],1) if q.stage_id==stage)


def test_real_legal_other_candidates_and_long_successor_path():
    env=CrossStationEnv(targeted());local,_,mask=env.observe();risk,ctx=env.coordination()
    assert ctx[0]==pytest.approx(.5)  # only B, not NOT_READY C
    assert ctx[2]==pytest.approx(21/env.reward_scale)
    assert risk[index(env,'A'),0]==1 and risk[index(env,'D'),0]==0
    assert local[0,QL+len(RISK_FEATURES):]==pytest.approx(ctx)
    assert mask[index(env,'A')] and mask[index(env,'D')]


def test_start_refreshes_legality_and_cross_context_at_next_station():
    env=CrossStationEnv(targeted());env.step(index(env,'A'))
    assert env.agent_id=='K2' and not env.action_mask()[index(env,'B')]
    # A occupies BOTH R1 and K1: even independent-resource D cannot use K1.
    # READY alone would incorrectly count D here.
    risk,ctx=env.coordination();assert ctx[0]==0
    assert risk[index(env,'B'),0]==0
    assert ctx[3]==0


def test_typed_worker_robot_object_conflicts_and_independent_parallelism():
    env=CrossStationEnv(mixed());risk,ctx=env.coordination()
    assert risk[index(env,'A'),0]==pytest.approx(2/3)
    assert risk[index(env,'A'),2]==1
    env.step(index(env,'A'));assert not env.action_mask()[index(env,'B')]
    env.step(0);assert env.agent_id=='K3'
    assert not env.action_mask()[index(env,'C')] and env.action_mask()[index(env,'D')]
    env.step(index(env,'D'))
    records=env.event_env.snapshot()['records'];assert len(records)==2 and all(r['start']==0 for r in records)


def test_alternative_same_stage_exclusion_separate_from_resource_conflict():
    i=fixture_instance([dict(id='A',qs=[dict(mode='H',h='H1',k='K1',p=2),dict(mode='R',r='R1',k='K2',p=3)])])
    env=CrossStationEnv(i);risk,_=env.coordination()
    assert risk[1,0]==0 and risk[1,3]==1
    env.step(1);assert not env.action_mask()[1]


def test_old31_features_and_masks_critic_are_exactly_preserved():
    i=targeted();old=QualityStationEnv(i);new=CrossStationEnv(i)
    for action in [0,1,0,0]:
        a,ca,ma=old.observe();b,cb,mb=new.observe()
        assert np.array_equal(a,b[:,:QL]) and np.array_equal(ma,mb)
        assert np.array_equal(ca.tokens,cb.tokens) and np.array_equal(ca.context,cb.context)
        old.step(action);new.step(action)


@pytest.mark.parametrize('n',[1,2,3])
def test_variable_station_sizes_valid_complete_episode(n):
    i=fixture_instance([dict(id=f'S{k}',qs=[dict(mode='R',r=f'R{k}',k=f'K{k}',p=k+1)]) for k in range(1,n+1)])
    seed_everything(11);agent=CrossMAPPO(parameters(8),LOWER_CONFIG)
    result=run_episode(CrossStationEnv(i),agent.policy,sample=False)
    assert result['complete'] and result['valid']


def test_act_evaluate_logprob_memory_padding_and_real_gradient_update():
    seed_everything(18);agent=CrossMAPPO(parameters(8),LOWER_CONFIG);memory=CrossMemory()
    for ep,i in enumerate([targeted(),mixed()],1):run_episode(CrossStationEnv(i),agent.policy_old,memory=memory,episode_id=ep)
    assert logprob_error(agent,memory)<2e-5
    padded=memory.padded();assert all(o.shape[-1]==PACKED_DIM for o in padded.observations)
    assert all(not m[len(o):].any() for o,m in zip(memory.observations,padded.masks))
    update=agent.update(padded)
    assert update['actor_delta']>0 and update['critic_delta']>0


def test_scores_use_cross_information_with_local_and_mask_held_fixed():
    seed_everything(23);agent=CrossMAPPO(parameters(8),LOWER_CONFIG);env=CrossStationEnv(targeted())
    local,_,mask=env.observe();ablated=local.copy();ablated[:,QL:]=0
    a=torch.tensor(local)[None];b=torch.tensor(ablated)[None];m=torch.tensor(mask)[None]
    with torch.no_grad():
        p=agent.policy.distribution(a,m).probs;q=agent.policy.distribution(b,m).probs
    assert not torch.allclose(p,q,atol=1e-8,rtol=0)
    assert np.array_equal(local[:,:QL],ablated[:,:QL])


def test_new_checkpoint_reload_repeat_old_checkpoint_stays_compatible(tmp_path):
    seed_everything(8);i=targeted();env=CrossStationEnv(i);agent=CrossMAPPO(parameters(8),LOWER_CONFIG)
    p=tmp_path/'new.json';save_policy(p,agent.policy,parameters(8),[i.digest]);loaded=load_policy(p,env)
    a=run_episode(env,agent.policy,sample=False);b=run_episode(CrossStationEnv(i),loaded,sample=False)
    assert a==b
    old=QualityMAPPO(old_parameters(8),LOWER_CONFIG);op=tmp_path/'old.json'
    old_save(op,old.policy,old_parameters(8),[i.digest]);old_load(op,QualityStationEnv(i))
    with pytest.raises(ValueError):load_policy(op,env)
    data=json.loads(p.read_text());data['structure']['features'][0]='wrong';p.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='structure'):load_policy(p,env)


@pytest.mark.parametrize('reserve,expected',[(True,14),(False,16)])
def test_unchanged_pass_wait_and_stage_release_paths(reserve,expected):
    env=CrossStationEnv(wait_instance());plan=[(0,'K1','P')]
    plan+=([(4,'K1','A_HR'),(7,'K1','A_R'),(7,'K2','B')] if reserve else [(0,'K2','B'),(7,'K1','A_HR'),(10,'K1','A_R')])
    for _ in range(100):
        if env.terminated:break
        item=next((p for p in plan if p[:2]==(env.event_env.now,env.agent_id)),None)
        env.step(env.action_for_stage(item[2]) if item else 0)
        if item:plan.remove(item)
    assert not plan and env.result()['Cmax']==expected


def test_new_test_loader_never_opens_for_training():
    with pytest.raises(PermissionError):locked_bank()


def test_observing_cross_state_has_no_side_effect_or_future_schedule_use():
    env=CrossStationEnv(mixed());before=env.event_env.snapshot()
    a=env.local_observation();b=env.local_observation()
    assert np.array_equal(a,b) and env.event_env.snapshot()==before
    assert np.isfinite(a).all() and (a[:,QL:]>=0).all() and (a[:,QL:]<=1).all()


def test_new_frozen_test_contents_and_original_training_hashes():
    from formal_benchmark.cross_data import prepare,OUT,RP3
    from formal_benchmark.unified import sha256,read
    d=prepare();old=read(RP3/'data_manifest.json')
    assert d['train_manifest_sha']==sha256(RP3/'data_manifest.json')
    assert len(d['tests'])==9 and len(d['local_train'])==58 and len(d['validation'])==6
    assert not ({r['content_digest'] for r in d['tests']} & {r['content_digest'] for r in old['instances']})
    assert len({r['content_digest'] for r in d['tests']})==9
    assert all(set(r['assignments'])=={'round_robin','seeded_uniform','reverse_round_robin'} for r in d['tests'])


def test_formal_gradient_training_and_unchanged_ppo_budget():
    from formal_benchmark.cross_data import OUT,RP3,SEEDS
    from formal_benchmark.unified import read,sha256
    cfg=read(OUT/'protocol.json');old=read(RP3/'protocol.json')
    assert cfg['lower_ppo']==old['lower_ppo']
    assert cfg['lower_event_budget']==6000 and cfg['lower_validate_every']==1000
    for seed in SEEDS:
        p=OUT/f'seed_{seed}';a=read(p/'audit.json');c=read(p/'complete.json')
        assert a['updated'] and 6000<=a['successful_event_steps']<6200
        assert any(u['actor_delta']>0 and u['critic_delta']>0 for u in a['updates'])
        assert max(u['old_logprob_max_error'] for u in a['updates'])<2e-5
        assert c['best_sha']==sha256(p/'best.json')
        assert min(a['checkpoints'],key=lambda r:r['mean_Cmax'])['point']==a['best_point']


def test_incomplete_new_selection_receipts_rejected(tmp_path,monkeypatch):
    import formal_benchmark.cross_evaluate as e
    monkeypatch.setattr(e,'OUT',tmp_path);monkeypatch.setattr(e,'freeze',lambda: {})
    with pytest.raises(FileNotFoundError):e.gate()
    assert not (tmp_path/'selection_complete.json').exists()


def test_resource_probe_exact_replay_and_probability_sensitivity():
    from formal_benchmark.cross_evaluate import resource_probe
    seed_everything(23);agent=CrossMAPPO(parameters(8),LOWER_CONFIG);i=targeted()
    r=run_episode(CrossStationEnv(i),agent.policy,sample=False)
    probe=resource_probe(i,agent.policy,r)
    assert len(probe)==len(r['decisions']) and any(d['probability_L1']>1e-8 for d in probe if d['active'])


@pytest.mark.parametrize('kind',['WORKER','ROBOT','OBJECT'])
def test_each_shared_resource_kind_and_schema_rejects_ID_collision(kind):
    from engine.examples import shared_fixture
    env=CrossStationEnv(shared_fixture(kind));risk,_=env.coordination()
    assert risk[1,0]==1
    # B's schema is stricter than typed keys: entity IDs must be globally unique.
    independent=fixture_instance([
        dict(id='A',qs=[dict(mode='H',h='shared_name',k='K1',p=2)]),
        dict(id='B',qs=[dict(mode='R',r='shared_name',k='K2',p=2)])])
    with pytest.raises(ValueError,match='DUPLICATE_ID'):CrossStationEnv(independent)
