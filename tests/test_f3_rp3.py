import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'P4_C04_F3_RP3_RL_GA'


def test_rp3_protocol_is_frozen_and_uses_v2():
    p = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    assert p['feature_version'] == 'f3-dag-descendant-release-lookahead-v2'
    assert p['physical_budget'] == 6000
    assert p['training_instances'] == 58 and p['validation_instances'] == 6
    assert p['test_instances'] == 12


def test_rp3_three_seeds_reached_physical_budget_and_covered_training_bank():
    for seed in (20268411, 20268412, 20268413):
        d = json.loads((OUT / 'training' / str(seed) / 'complete.json').read_text(encoding='utf-8'))
        assert d['physical_steps'] >= 6000
        assert d['coverage'] == 58
        assert d['updates'] >= 1
        assert d['best_sha'] and d['final_sha']


def test_rp3_test_records_all_complete_and_valid():
    done = json.loads((OUT / 'test' / 'COMPLETED.json').read_text(encoding='utf-8'))
    assert done['rows'] == 72 and done['valid'] == 72
    for method in ('E-RP3-best', 'F-RP3-final'):
        files = [p for p in (OUT / 'test' / method).rglob('*.json') if p.name != 'COMPLETED.json']
        assert len(files) == 36
        assert all(json.loads(p.read_text(encoding='utf-8'))['valid'] for p in files)


def test_rp3_diagnostics_contain_real_counterfactuals():
    d = json.loads((OUT / 'diagnostic_summary.json').read_text(encoding='utf-8'))
    assert d['instances'] == 36
    assert d['counterfactuals'] > 0
    assert (OUT / 'active_wait_diagnostics.csv').exists()
    assert (OUT / 'mode_switch_diagnostics.csv').exists()
