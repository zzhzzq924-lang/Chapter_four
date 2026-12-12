import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'P4_C04_F3_RP4_EXTENDED_TRAINING'


def test_rp4_both_seeds_reached_budget_and_checkpoints():
    targets = [0, 1500, 3000, 4500, 6000, 7500, 9000, 10500, 12000]
    for seed in (20268411, 20268413):
        d = json.loads((OUT / 'training' / str(seed) / 'complete.json').read_text(encoding='utf-8'))
        assert d['physical_steps'] >= 12000
        assert d['updates'] == 60
        assert [x['target'] for x in d['checkpoints']] == targets
        assert d['coverage'] == 58
        assert d['resume_state_available'] is False


def test_rp4_update_diagnostics_and_test_rows_are_complete():
    with (OUT / 'update_metrics.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 120
    for key in ('actor_loss', 'critic_loss', 'policy_entropy', 'gradient_norm', 'optimizer_steps'):
        assert key in rows[0]
        assert all(float(r[key]) == float(r[key]) for r in rows)
    for method in ('RP4-best', 'RP4-final'):
        rows = [p for p in (OUT / 'test' / method).glob('*/*.json') if p.name != 'COMPLETED.json']
        assert len(rows) == 24
        assert all(json.loads(p.read_text(encoding='utf-8'))['valid'] for p in rows)


def test_rp4_summary_contains_required_comparators():
    summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
    methods = {x['method'] for x in summary}
    assert {'B-RP2-initial', 'C-RP2-best', 'E-RP3-best', 'F-RP3-final', 'RP4-best', 'RP4-final', 'D-GA'} <= methods
    assert all(x['legal_rate'] == 1.0 for x in summary)
