import gzip, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/P4_C04_F1_SEVEN'

def test_formal_seven_completed_exactly_378():
    d=json.loads((OUT/'test/COMPLETED.json').read_text(encoding='utf8'))
    assert d['rows']==378 and d['expected']==378 and d['complete'] and d['valid_rate']==1.0

def test_all_algorithms_have_54_valid_records():
    rows=[json.loads(x) for x in gzip.open(OUT/'test/results.jsonl.gz','rt',encoding='utf8') if x.strip()]
    names=['GA','DE','DQN','D3QN','PPO-IPPO','Discrete SAC','PPO-MAPPO']
    assert sorted({r['algorithm'] for r in rows})==sorted(names)
    assert all(sum(r['algorithm']==a for r in rows)==54 for a in names)
    assert all(r['valid'] for r in rows)

def test_dqn_and_d3qn_checkpoints_are_distinct_and_complete():
    for a in ('DQN','D3QN'):
        for s in (20268411,20268412,20268413):
            d=json.loads((OUT/'training'/a/str(s)/'complete.json').read_text(encoding='utf8'))
            assert d['physical_steps']>=6000 and d['upper_episodes']==240
    assert json.loads((OUT/'training/DQN/20268411/complete.json').read_text(encoding='utf8'))['lower_sha'] != json.loads((OUT/'training/D3QN/20268411/complete.json').read_text(encoding='utf8'))['lower_sha']

def test_ippo_is_local_and_sac_has_twin_critics():
    ip=json.loads((OUT/'training/PPO-IPPO/20268411/audit.json').read_text(encoding='utf8'))
    sac=json.loads((OUT/'training/Discrete SAC/20268411/audit.json').read_text(encoding='utf8'))
    assert ip['central_critic'] is False and ip['actor_updated']
    assert sac['twin_critics'] and sac['alpha_updated'] and sac['physical_steps']>=6000

def test_test_bank_manifest_is_revealed_only_after_selection():
    d=json.loads((OUT/'data_manifest.json').read_text(encoding='utf8'))
    assert d['test_scores_revealed'] is True and d.get('selection_complete') is True
