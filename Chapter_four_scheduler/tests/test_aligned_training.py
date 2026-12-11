"""Common-data, budget, CTDE and test isolation contracts for RP3."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import pytest
from model import load_instance
from engine import EventEnv,StartAction,WaitAction
from engine.examples import dag_instance
from formal_benchmark import aligned_data as data
from formal_benchmark.aligned_data import OUT,SEEDS,freeze_data,content_digest,assignment,dataset
from formal_benchmark.aligned_counts import COUNTS,install,phase
from formal_benchmark.aligned_evaluate import open_test_gate
from formal_benchmark.unified import read,sha256,jsonl,check_result
from formal_benchmark.algorithms.d3qn import Agent


def test_split_sizes_seeds_and_actual_content_deduplication():
    m=freeze_data();counts=Counter(r['split'] for r in m['instances'])
    assert counts=={'train':12,'validation':6,'test':9}
    assert len({r['seed'] for r in m['instances']})==27
    assert len({r['content_digest'] for r in m['instances']})==27
    for r in m['instances']:
        i=load_instance(OUT/r['path'])
        assert content_digest(i)==r['content_digest'] and i.digest==r['instance_digest']
        assert sha256(OUT/r['path'])==r['sha256']


def test_content_dedup_ignores_cosmetic_ID_seed_and_bound():
    i=dag_instance()
    assert content_digest(i)==content_digest(replace(i,id='renamed',generation_config_json='{"seed":999}',time_upper_bound=1000))


def test_test_scheduling_requires_explicit_released_gate():
    # Even after final evaluation the default training loader rejects test data.
    with pytest.raises(PermissionError):dataset('test')


def test_missing_model_receipts_do_not_open_test_gate(tmp_path,monkeypatch):
    import formal_benchmark.aligned_evaluate as evaluator
    monkeypatch.setattr(evaluator,'OUT',tmp_path)
    (tmp_path/'protocol.json').write_text('{}')
    with pytest.raises(FileNotFoundError):evaluator.open_test_gate()
    assert not (tmp_path/'selection_complete.json').exists()


def test_shared_local_bank_parentage_and_assignments():
    m=freeze_data();parents={r['id'] for r in m['instances'] if r['split']=='train'}
    assert len(m['local_train'])==58
    assert {r['parent'] for r in m['local_train']}==parents
    for r in m['local_train']:
        i=load_instance(OUT/r['path'])
        assert len(i.factories)==1 and i.factories[0].id==r['factory']
        assert all(o.id in dict(r['assignment']) for o in i.orders)


def test_event_budget_counts_actual_steps_not_MAPPO_PASS():
    before_init,before_step=EventEnv.__init__,EventEnv.step
    COUNTS.clear();restore=install()
    try:
        with phase('unit'):
            e=EventEnv(dag_instance());starts=[a for a in e.get_legal_actions() if isinstance(a,StartAction)]
            e.step(starts[0]);e.step(WaitAction(e.state_version))
        assert COUNTS['unit']['successful_event_steps']==2
        assert COUNTS['unit']['START']==1 and COUNTS['unit']['WAIT']==1
        assert COUNTS['unit']['event_env_constructs']==1
    finally:restore()
    assert EventEnv.__init__ is before_init and EventEnv.step is before_step


def test_frozen_protocol_no_test_selection_and_no_historical_initialization():
    p=read(OUT/'protocol.json')
    assert p['lower_event_budget']==6000 and p['upper_episodes']==240
    assert p['lower_capacity']==256 and p['upper_capacity']==3
    assert p['seeds']==list(SEEDS) and 'fresh random' in p['initialization']
    assert 'same six validation' in p['selection']
    assert p['data_manifest_sha']==sha256(OUT/'data_manifest.json')


def test_formal_fresh_training_gradients_and_matched_interactions():
    bank=freeze_data()['local_train'];bank_ids={x['id'] for x in bank}
    initial_hashes=set()
    for kind in ('proposed','d3qn'):
        for seed in SEEDS:
            folder=OUT/f'{kind}_seed_{seed}';done=read(folder/'complete.json')
            lower=read(folder/'lower/audit.json');upper=read(folder/'upper/audit.json')
            assert done['protocol_sha']==sha256(OUT/'protocol.json') and not done['pilot']
            assert lower['updated'] and upper['updated']
            assert 6000<=lower['successful_event_steps']<6200
            assert upper['episodes']==240 and set(upper['frequency'].values())=={20}
            assert set(lower['frequency'])==bank_ids
            assert upper['lower_sha_before']==upper['lower_sha_after']
            for a in (lower,upper):
                assert a['counters_train']['event_step_attempts']==a['counters_train']['successful_event_steps']
                initial_hashes.add(a['initial_hash'])
    assert len(initial_hashes)==12


def test_validation_selection_rule_and_equal_evaluation_budget():
    values={}
    for kind in ('proposed','d3qn'):
        for seed in SEEDS:
            for layer in ('lower','upper'):
                folder=OUT/f'{kind}_seed_{seed}'/layer;a=read(folder/'audit.json')
                best=a['checkpoints'][0]
                for row in a['checkpoints'][1:]:
                    if row['mean_Cmax']<best['mean_Cmax']:best=row
                assert best['mean_Cmax']==a['best_validation']
                assert best['point']==a['best_point' if layer=='lower' else 'best_episode']
                values[(kind,seed,layer)]=len(list(jsonl(folder/'validation.jsonl.gz')))
    assert {v for (a,s,l),v in values.items() if l=='lower'}=={42}
    assert {v for (a,s,l),v in values.items() if l=='upper'}=={36}


def test_all_final_test_records_use_exact_new_instances():
    m=freeze_data();bank={r['id']:load_instance(OUT/r['path']) for r in m['instances'] if r['split']=='test'}
    rows=list(jsonl(OUT/'test_runs.jsonl.gz'))
    assert len(rows)==162
    assert len({(r['algorithm'],r['seed'],r['checkpoint'],r['instance']) for r in rows})==162
    for r in rows:assert check_result(bank[r['instance']],r['result'])==r['Cmax']
    assert read(OUT/'selection_complete.json')['all_six_verified']


def test_fixed_assignments_are_shared_diagnostics_not_primary_replacements():
    rows=read(OUT/'fixed_comparison.json');assert len(rows)==216
    groups={}
    for r in rows:groups.setdefault((r['seed'],r['instance'],r['allocation']),set()).add(r['lower_algorithm'])
    assert all(v=={'proposed','d3qn'} for v in groups.values())
    assert len(groups)==108
    for r in read(OUT/'gap_decomposition.json'):
        assert r['gap']==r['allocation_under_MAPPO']+r['lower_at_D3QN_allocation']
        assert r['gap']==r['allocation_under_D3QN']+r['lower_at_MAPPO_allocation']


def test_original_algorithm_sources_unchanged():
    from formal_benchmark.aligned_data import ROOT
    assert all(sha256(ROOT/p)==h for p,h in read(OUT/'source_freeze.json').items())
