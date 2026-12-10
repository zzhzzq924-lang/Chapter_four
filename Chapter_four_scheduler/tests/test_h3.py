import json
from pathlib import Path
import pytest
import torch
from evaluation.h3 import upper_stage, lower_stage, run_system, splits, inst, delta, snapshot
from evaluation.h2_train import ROOT as H2, LOWERS
from upper.h2 import load
from lower.quality_io import sha256


def test_upper_stage_updates_only_upper_and_checks_real_feedback(tmp_path):
    upper=H2/'seed_20261311/best.json'; lower=Path(LOWERS[51]); original=sha256(lower)
    best,last=upper_stage(tmp_path/'A',upper,lower,9,1)
    audit=json.loads((tmp_path/'A/audit.json').read_text())
    assert sha256(lower)==original==audit['frozen_lower_after']
    assert audit['upper_delta']>0 and best.exists() and last.exists()
    result=run_system(load(last),lower,[splits()['validation'][0]])
    assert all(r['valid'] for r in result.values())


def test_lower_stage_uses_upper_allocated_instances_and_freezes_upper(tmp_path):
    upper=H2/'seed_20261311/best.json'; before=sha256(upper)
    best,last=lower_stage(tmp_path/'B',upper,LOWERS[51],19,1)
    audit=json.loads((tmp_path/'B/audit.json').read_text())
    assert sha256(upper)==before==audit['frozen_upper_after']
    assert audit['lower_delta']>0 and best.exists() and last.exists()
    record=json.loads((tmp_path/'B/episodes.jsonl').read_text().splitlines()[0])
    factory=record['subinstance']['factories'][0]['id']
    assert all(record['assignments'][o['id']]==factory for o in record['subinstance']['orders'])
    assert record['valid'] and record['complete']


def test_feedback_probes_have_real_differences_and_matching_prefixes():
    rows=json.loads(Path('reports/P4_C03_H3/prefix_diagnostics.json').read_text())
    assert any(r['different_feedback'] for r in rows)
    for row in rows:
        ids=[{r['stage_id'] for r in state['schedule']['records']} for state in row['states']]
        assert ids[0]==ids[1]==ids[2]
        for state in row['states']:
            assert sum(state['probabilities'])==pytest.approx(1)
            assert max(r['end'] for r in state['schedule']['records'])==max(f['Cmax'] for f in state['partial'].values())


def test_h2_test_splits_excluded_from_training_selection():
    s=splits()
    assert not set(s['test'])&set(s['train']+s['validation'])
    assert all(Path('reports/P4_C03_H2/instances',n+'.json').exists() for n in sum(s.values(),[]))
