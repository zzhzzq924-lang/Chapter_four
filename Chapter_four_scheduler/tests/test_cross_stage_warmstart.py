import copy,time
import numpy as np
import pytest
import torch
from engine.examples import fixture_instance,shared_fixture
from lower.cross_warmstart import WarmStationEnv,WarmPolicy,inherit,WarmMAPPO,WarmMemory
from lower import cross_warmstart_io as io
from lower.quality import QualityStationEnv
from lower import quality_io as oldio
from lower.train import run_episode
from formal_benchmark.cross_stage_data import OUT,RP3,SEEDS,test_bank as locked,prepare,local_bank
from formal_benchmark.unified import read,sha256
from formal_benchmark.run_cross_stage_warmstart import freeze
from formal_benchmark.run_cross_station import logprob_error

torch.set_num_threads(1)
def fixture():
    return fixture_instance([dict(id='Q',qs=[dict(mode='R',r='R0',k='K1',p=2)]),
      dict(id='S21',qs=[dict(mode='HR',h=f'H{n}',r='R0' if n<5 else 'R1',k='K2',p=2) for n in range(10)]),
      dict(id='S31',qs=[dict(mode='R',r='R2',k='K3',p=3)])])

def test_ten_alternatives_partial_loss_and_real_clone():
    from lower.cross_stage_features import compute
    e=WarmStationEnv(fixture());risk,ctx=compute(e)
    assert risk[1]==pytest.approx([.5,0,0,.25])
    assert ctx[0]==pytest.approx(2/3)
    snapshot=e.event_env.snapshot();clone=copy.deepcopy(e);clone.step(1)
    legal,_=clone._context();assert any(q.id in legal for q in clone.instance.alternatives if q.stage_id=='S21')
    assert snapshot==e.event_env.snapshot()

@pytest.mark.parametrize('kind',['WORKER','ROBOT','OBJECT','STATION'])
def test_all_blocked_resource_types(kind):
    from lower.cross_stage_features import compute
    e=WarmStationEnv(shared_fixture(kind));risk,ctx=compute(e)
    assert np.isfinite(risk).all()
    if kind!='STATION':
        assert risk[1,1]==1
        clone=copy.deepcopy(e);clone.step(1);assert not clone._context()[0]
    else:assert ctx[:3].sum()==0

def test_same_stage_excluded_and_unique_execution():
    from lower.cross_stage_features import compute
    i=fixture_instance([dict(id='S',qs=[dict(mode='R',r='R1',k='K1',p=2),dict(mode='R',r='R1',k='K2',p=3)])])
    e=WarmStationEnv(i);risk,ctx=compute(e);assert not risk.any();e.step(1);assert not e.action_mask()[1]

def test_ready_is_not_legal_and_dynamic_context_refresh():
    from lower.cross_stage_features import compute
    e=WarmStationEnv(fixture());e.step(1);risk,ctx=compute(e)
    assert len(e._context()[0])==6 #5 nonconflicting S21 combinations +S31
    assert ctx[3]==pytest.approx(1/3)
    e.reset();assert compute(e)[0][1,1]==0

def test_pass_and_empty_sets():
    e=WarmStationEnv(fixture());local,_,mask=e.observe();assert local[0,35:].sum()>0
    one=WarmStationEnv(fixture_instance([dict(id='S',qs=[dict(mode='H',h='H',k='K',p=2)])]))
    a=one.local_observation();assert a.shape[1]==40 and not a[:,31:38].any()
    one.step(1);assert np.isfinite(one.local_observation()).all()

@pytest.mark.parametrize('seed',SEEDS)
def test_zero_gate_and_exact_weight_migration(seed):
    d=read(OUT/'zero_equivalence.json');assert d['passed'] and len(d['cases'])==9
    env=QualityStationEnv(fixture());src=oldio.load_policy(RP3/f'proposed_seed_{seed}/lower/best.json',env)
    dst=WarmPolicy(io.parameters());inherit(dst,src)
    assert torch.equal(dst.actor.linears[0].weight[:,:31],src.actor.linears[0].weight)
    assert not torch.count_nonzero(dst.actor.linears[0].weight[:,31:])
    for key,v in src.critic.state_dict().items():assert torch.equal(v,dst.critic.state_dict()[key])

def test_serialization_logprob_and_new_column_gradient(tmp_path):
    i=fixture();src=oldio.load_policy(RP3/f'proposed_seed_{SEEDS[0]}/lower/best.json',QualityStationEnv(i))
    agent=WarmMAPPO(io.parameters(),freeze()['lower_ppo']);inherit(agent.policy,src);agent.policy_old.load_state_dict(agent.policy.state_dict())
    assert len(agent.optimizer.state)==0
    p=tmp_path/'warm.json';io.save_policy(p,agent.policy,io.parameters(),[i.digest]);loaded=io.load_policy(p,WarmStationEnv(i))
    assert run_episode(WarmStationEnv(i),loaded,sample=False)['schedule']==run_episode(WarmStationEnv(i),agent.policy,sample=False)['schedule']
    with pytest.raises(ValueError):io.load_policy(RP3/f'proposed_seed_{SEEDS[0]}/lower/best.json',WarmStationEnv(i))
    memory=WarmMemory()
    for ep in range(4):run_episode(WarmStationEnv(i),agent.policy_old,memory=memory,episode_id=ep)
    assert logprob_error(agent,memory)<2e-5
    agent.update(memory.padded());assert agent.policy.actor.linears[0].weight[:,31:].detach().norm()>0

def test_dataset_gate_hashes_and_cache_cost():
    d=prepare();assert len(d['tests'])==12 and len(d['local_train'])==58
    with pytest.raises(PermissionError):locked()
    e=WarmStationEnv(fixture());t=time.perf_counter()
    for _ in range(20):e.local_observation()
    assert time.perf_counter()-t<10
    assert all(sha256(OUT/r['path'])==r['sha256'] for r in d['tests'])


def test_six_controlled_formal_training_receipts():
    from formal_benchmark.run_cross_stage_warmstart import ARMS
    from upper.ppo import PPO
    assert WarmMAPPO.update is PPO.update
    for seed in SEEDS:
        audits=[read(OUT/f'{arm}_{seed}/audit.json') for arm in ARMS]
        assert audits[0]['source_sha']==audits[1]['source_sha']
        assert audits[0]['checkpoints'][0]['mean_Cmax']==audits[1]['checkpoints'][0]['mean_Cmax']
        for a in audits:
            assert 6000<=a['steps']<6200 and a['optimizer_initial_state_entries']==0
            assert a['initial_hash']!=a['final_hash']
        assert any(u['new_column_grad_max']>0 and u['new_column_norm']>0 for u in audits[1]['updates'])


def test_new_test_content_is_disjoint_from_old_banks():
    from formal_benchmark.cross_data import OUT as OLD
    d=prepare();previous=read(OLD/'data_manifest.json')
    assert not ({r['content_digest'] for r in d['tests']} & {r['content_digest'] for r in previous['tests']})
    assert len({r['content_digest'] for r in d['tests']})==12


def test_complete_blind_evaluation_records_and_hashes():
    a=read(OUT/'evaluation_audit.json')
    assert a['systems']==432 and a['primary_systems']==216
    assert a['SHA_before']==a['SHA_after'] and a['illegal']==a['incomplete']==a['conflicts']==0
