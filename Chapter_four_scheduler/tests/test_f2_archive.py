"""Read-only consistency checks against the sealed F2 raw logs and report."""
import csv
import itertools
import statistics

import pytest
import torch

from formal_benchmark.f2_data import (
    ALGORITHMS, OUT, RL, SEEDS, read, resolve, selection, test_bank as holdout_bank,
)
from formal_benchmark.f2_evaluate import case_path
from formal_benchmark.unified import jsonl


def rows(name):
    with (OUT / (name + '.csv')).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize('method', ['GA', 'DE'])
def test_each_search_convergence_trace_and_budget(method):
    for seed, iid in itertools.product(SEEDS, holdout_bank()):
        result, = jsonl(case_path(method, seed, iid))
        history = result['history']
        assert len(history) == 504 and len(result['generations']) == 20
        assert result['confirmations'] == 1
        assert result['logged_nfev'] == 504 + (method == 'GA')
        best = float('inf')
        elapsed = 0.
        for i, item in enumerate(history, 1):
            best = min(best, item['Cmax'])
            assert item['best_Cmax'] == best and item['evaluation'] == i
            assert elapsed <= item['elapsed'] <= result['search_seconds']
            elapsed = item['elapsed']
        assert result['Cmax'] == best


def test_published_panel_equals_all_raw_cases():
    expected = {(seed, iid) for seed in SEEDS for iid in holdout_bank()}
    panel = rows('panel_54x7')
    assert len(panel) == len(expected) == 54
    assert {(int(r['seed']), r['instance']) for r in panel} == expected
    main = {r['algorithm']: r for r in rows('main_seven_comparison')}
    for method in ALGORITHMS:
        values = []
        for r in panel:
            result, = jsonl(case_path(method, int(r['seed']), r['instance']))
            actual = max(x['end'] for x in result['schedule']['records'])
            assert actual == int(r[method])
            values.append(actual)
        assert statistics.mean(values) == float(main[method]['mean'])
        assert statistics.pstdev(values) == pytest.approx(float(main[method]['std']))


def test_layer_selections_and_weight_identity():
    choices = selection()
    weights = rows('best_sha256')
    assert len(weights) == 30
    assert {(r['algorithm'], int(r['seed']), r['layer']) for r in weights} == set(
        itertools.product(RL, SEEDS, ['upper', 'lower']))
    for r in weights:
        pair = choices[r['algorithm'], int(r['seed'])]
        layer = read(resolve(pair['receipt']))[r['layer']]
        assert r['sha256'] == pair[r['layer']]['sha256'] == layer['best']['sha256']
        if layer.get('frozen'):
            assert r['layer'] == 'lower' and r['algorithm'] == 'PPO-MAPPO'
            continue
        initial, best, final = (torch.load(resolve(layer[k]), map_location='cpu',
                                           weights_only=True)['weights']
                                for k in ('initial', 'best', 'final'))
        assert any(not torch.equal(initial[k], final[k]) for k in initial)
        if layer['best_point'] in (0, layer['validation'][-1]['point']):
            reference = initial if layer['best_point'] == 0 else final
            assert all(torch.equal(reference[k], best[k]) for k in reference)
