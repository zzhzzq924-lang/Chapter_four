from pathlib import Path

from formal_benchmark.f2_data import test_bank as sealed_test_bank, BUDGET
from formal_benchmark.f4_adapters import load_frozen_lower, run_system
from formal_benchmark.run_f4_three_comparison import ROOT, RP4
from upper.f3_trial_policy import F3UpperPPO, parameters, FEATURE_VERSION


def test_f4_upper_feature_version_is_new_and_fixed_width():
    assert FEATURE_VERSION == 'f4-real-trial-feedback-v2'
    assert len(parameters()) == 3


def test_f4_trial_cache_and_full_schedule_are_valid():
    seed = 20268411
    lower = load_frozen_lower(RP4 / str(seed) / 'best.pt')
    instance = next(iter(sealed_test_bank().values()))
    upper = F3UpperPPO(parameters(), BUDGET['upper_ppo'])
    result = run_system(upper, lower, instance, lower_sha='test-f4')
    assert result['valid'] and result['schedule']['complete']
    assert result['trial_executions'] > 0 and result['trial_cache_hits'] > 0
    assert all('chosen_alternative_id' in r for r in result['schedule']['records'])

