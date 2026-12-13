import pytest

from formal_benchmark.f8_config import LOWER_TOTAL, quota_plan, validate_quota_counts
from formal_benchmark.f8_data import (IsolationLedger, async_release_variant,
    generate_training_fixture, release_times, resource_competition,
    validate_source_inventory, with_release_times)
from model import save_instance


def test_exact_joint_quota_and_plan_is_side_effect_free():
    plan = quota_plan()
    assert plan["total"] == LOWER_TOTAL == 180
    counts = {(int(stations), band): value
              for stations, row in plan["table"].items()
              for band, value in zip(("1-2", "3-4", "5-6"), row)}
    assert validate_quota_counts(counts)


def test_async_release_recomputes_bound_and_keeps_zero():
    inst = generate_training_fixture(seed=88011, orders=3, stations=2)
    changed = with_release_times(inst, (0, 3, 6))
    assert [o.release_time for o in changed.orders] == [0, 3, 6]
    assert changed.time_upper_bound >= 6
    assert len(set(release_times(3, 9, True, 6))) >= 2
    assert 0 in release_times(3, 9, True, 6)
    assert release_times(3, 9, False, 6) == (0, 0, 0)
    async_release_variant(inst, 17)


def test_competition_uses_legal_alternatives():
    inst = generate_training_fixture(seed=88012, orders=3, stations=2)
    result = resource_competition(inst)
    assert result["stations"] == sorted(result["stations"])
    assert result["has_competition"]
    assert result["shared_workers"] or result["shared_robots"]


def test_isolation_rejects_renamed_duplicate_and_incomplete_inventory():
    inst = generate_training_fixture(seed=88013, orders=2, stations=1)
    ledger = IsolationLedger()
    ledger.admit(inst)
    renamed = inst.__class__(**{**inst.__dict__, "id": "renamed"}) if hasattr(inst, "__dict__") else None
    # Frozen slots instances have no __dict__; use dataclasses.replace instead.
    from dataclasses import replace
    renamed = replace(inst, id="renamed")
    with pytest.raises(ValueError, match="Duplicate semantic"):
        ledger.admit(renamed)
    with pytest.raises(FileNotFoundError):
        validate_source_inventory([], ["required.json"])

