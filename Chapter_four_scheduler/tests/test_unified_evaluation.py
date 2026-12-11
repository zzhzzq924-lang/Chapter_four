"""Frozen-only evaluation: source identity, real inference and common admission."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
import torch
from model import load_instance
from formal_benchmark import unified as u
from formal_benchmark.algorithms.d3qn import Agent,run_upper
from formal_benchmark.common import schedule_from_dict
from formal_benchmark.run_unified_evaluation import controlled_assignment,parameters_hash
from upper.h2 import load as load_upper

torch.set_num_threads(1)


def archived_de():
    path=u.RP1/'de_seed_20261811/f0_test_1_result.json'
    return load_instance(u.RP1/'instances/test_1.json'),u.read(path)['result']


def test_original_validation_selection_ties_and_order():
    assert u.validation_choice([dict(episode=0,mean=9),dict(episode=24,mean=7),dict(episode=48,mean=7)])==dict(episode=24,mean=7)
    assert u.validation_choice([dict(episode=0,mean=9),dict(episode=24,mean=10)])['episode']==0
    with pytest.raises(ValueError):u.validation_choice([dict(episode=24,mean=7)])


def test_historical_proposed_models_are_compatible_and_preselected():
    p=u.read(u.OUT/'protocol.json')
    assert [m['selection']['episode'] for m in p['proposed']]==[24,24,192]
    assert [m['seed'] for m in p['proposed']]==list(u.PPO_SEEDS)
    assert len({m['lower_sha256'] for m in p['proposed']})==1
    for m in p['proposed']:
        policy=load_upper(u.ROOT/m['upper'])
        assert all(torch.isfinite(x).all() for x in policy.parameters())
        assert m['format']=='h2-real-partial-feedback-v1'
        assert m['paired_lower_format']=='l2-rp1-quality-v2'
        assert 'upper_only' in m['upper'] and '/B/' not in m['lower']
        assert np.isclose(np.mean([x['Cmax'] for x in m['preflight']]),m['selection']['mean'])


def test_frozen_SHA_change_rejected(tmp_path,monkeypatch):
    p=tmp_path/'model.json';p.write_text('frozen')
    monkeypatch.setattr(u,'ROOT',tmp_path)
    expected={'model.json':u.sha256(p)};u.verify_files(expected)
    p.write_text('changed')
    with pytest.raises(ValueError,match='Frozen'):u.verify_files(expected)


@pytest.mark.parametrize('damage',['Cmax','duration','duplicate_order','missing_stage'])
def test_same_independent_checker_rejects_damaged_schedules(damage):
    i,r=archived_de();r=deepcopy(r)
    if damage=='Cmax':r['Cmax']+=1
    elif damage=='duration':r['schedule']['records'][0]['end']+=1
    elif damage=='duplicate_order':r['schedule']['assignments']['order_to_factory'].append(r['schedule']['assignments']['order_to_factory'][0])
    else:r['schedule']['records'].pop()
    with pytest.raises(ValueError):u.check_result(i,r)


def test_DE_reuse_audits_504_records_without_native_search(monkeypatch):
    from formal_benchmark.algorithms import de
    def forbidden(*a,**kw):raise AssertionError('RP2 must never run DE search')
    monkeypatch.setattr(de,'search',forbidden);monkeypatch.setattr(de,'differential_evolution',forbidden)
    i,_=archived_de();record=next(x for x in u.read(u.OUT/'protocol.json')['de'] if x['instance']==i.id and x['seed']==20261811)
    raw,audit=u.verify_de_archive(i,record)
    assert raw['result']['Cmax']==41 and audit['log_evaluations']==504
    assert audit['best_decode_identical'] and not audit['search_rerun']


def test_D3QN_loaded_repeat_no_training_and_original_behavior(monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('Training forbidden')
    monkeypatch.setattr(Agent,'update',forbidden);monkeypatch.setattr(Agent,'remember',forbidden)
    i,_=archived_de();folder=u.RP1/'d3qn_seed_20261811'
    upper=Agent.load(folder/'upper_best.pt');lower=Agent.load(folder/'lower_best.pt')
    before=upper.fingerprint(),lower.fingerprint()
    a=run_upper(i,upper,lower);b=run_upper(i,Agent.load(folder/'upper_best.pt'),Agent.load(folder/'lower_best.pt'))
    assert a==b and before==(upper.fingerprint(),lower.fingerprint())
    u.check_result(i,a);assert u.check_prefixes(i,a)==len(i.orders)
    original=next(x['result'] for x in u.jsonl(folder/'evaluation.jsonl.gz') if x['arm']=='best' and x['instance']==i.id)
    assert u.same_archive_value(a,original)


def test_PPO_MAPPO_frozen_repeat_and_no_future_prefix(monkeypatch):
    from upper.ppo import PPO
    from lower.quality import QualityMAPPO
    def forbidden(*a,**kw):raise AssertionError('PPO/MAPPO update forbidden')
    monkeypatch.setattr(PPO,'update',forbidden);monkeypatch.setattr(QualityMAPPO,'update',forbidden)
    i,_=archived_de();model=u.read(u.OUT/'protocol.json')['proposed'][0]
    policy=load_upper(u.ROOT/model['upper']);before=parameters_hash(policy);file_before=u.sha256(u.LOWER)
    a=u.proposed_run(i,policy,u.LOWER);b=u.proposed_run(i,load_upper(u.ROOT/model['upper']),u.LOWER)
    assert a==b and parameters_hash(policy)==before and u.sha256(u.LOWER)==file_before
    u.check_result(i,a);assert u.check_prefixes(i,a)==len(i.orders)


def test_counterfactual_preserves_terminal_D3QN_normalization():
    i,_=archived_de();folder=u.RP1/'d3qn_seed_20261811'
    lower=Agent.load(folder/'lower_best.pt');r=run_upper(i,Agent.load(folder/'upper_best.pt'),lower)
    assignment=schedule_from_dict(r['schedule']).assignments
    result=controlled_assignment(i,assignment,'D3QN',lower)
    assert result['schedule']==r['schedule']
    u.check_result(i,result)


def test_statistics_do_not_duplicate_seeds_and_use_seed_means():
    rows=[]
    for a,n in [('PPO-MAPPO',3),('D3QN',2),('DE',2)]:
        rows.extend(dict(algorithm=a,seed=s,instance=case,Cmax=s+10,valid=True) for s in range(n) for case in ('a','b','c'))
    stats=u.row_statistics(rows)
    assert [x['seed_count'] for x in stats]==[3,2,2]
    assert stats[0]['mean_Cmax']==11 and stats[1]['mean_Cmax']==10.5
    with pytest.raises(ValueError,match='Duplicate'):u.row_statistics(rows+[rows[0]])


def test_prefix_future_order_leak_is_rejected():
    i,r=archived_de()
    fake=dict(prefixes=[dict(assigned_orders=[i.orders[0].id],result=r)])
    with pytest.raises(ValueError,match='Future'):u.check_prefixes(i,fake)


def test_original_instance_bytes_and_sources_remain_unchanged():
    protocol=u.read(u.OUT/'protocol.json');u.verify_files(protocol['protected'])
    for item in protocol['tests']:
        assert u.sha256(u.ROOT/item['path'])==item['file_sha256']
        assert load_instance(u.ROOT/item['path']).digest==item['instance_digest']


def test_archive_container_normalization_preserves_actions_and_values():
    assert u.same_archive_value({'records':({'stage':'A','end':3},)}, {'records':[{'stage':'A','end':3}]})
    assert not u.same_archive_value({'records':({'stage':'A','end':3},)}, {'records':[{'stage':'B','end':3}]})


def test_completed_unified_exports_do_not_inflate_samples():
    import csv
    primary=list(u.jsonl(u.OUT/'runs.jsonl.gz'));timed=list(u.jsonl(u.OUT/'isolated_timing.jsonl.gz'))
    assert len(primary)==21 and len(timed)==15
    keys={(r['algorithm'],r['seed'],r['instance']):r for r in primary}
    assert len(keys)==21
    for r in timed:
        assert u.same_archive_value(r['result'],keys[(r['algorithm'],r['seed'],r['instance'])]['result'])
    for case in u.read(u.OUT/'protocol.json')['tests']:
        assert {r['input_json_sha256'] for r in primary if r['instance']==case['id']}=={case['file_sha256']}
    with (u.OUT/'stage_records.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==434
    assert len({(r['algorithm'],r['seed'],r['instance'],r['stage_id']) for r in rows})==434
    assert all('object_ids' in r for r in rows)
