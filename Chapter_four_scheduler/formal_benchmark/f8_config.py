"""F8 code-only configuration.

This module is deliberately side-effect free.  Formal data generation and all
training stages require the explicit authorization gate in ``run_f8...``.
"""
from copy import deepcopy

SEEDS = (20268411, 20268413)
LOWER_LEARNING_RATE = 0.0002
UPPER_LEARNING_RATE = 0.0003
CRITIC_LEARNING_RATE = 0.0003
GAE_LAMBDA = 0.95
GAMMA = 1.0

# Rows are station count, columns are order-count bands [1-2, 3-4, 5-6].
LOWER_QUOTA = {
    1: (18, 27, 0),
    2: (18, 63, 27),
    3: (0, 18, 9),
}
LOWER_TOTAL = 180
ASYNC_RELEASE_MINIMUM = 90
EXPERT_TRAJECTORIES_PER_PARENT = 4
EXPERT_PARENT_COUNT = 60
EXPERT_TRAJECTORY_TOTAL = EXPERT_TRAJECTORIES_PER_PARENT * EXPERT_PARENT_COUNT


def quota_total(table=LOWER_QUOTA):
    return sum(sum(row) for row in table.values())


def quota_plan():
    """Return a deep copy suitable for reports or mutation in a caller."""
    return deepcopy({
        "table": {str(k): list(v) for k, v in LOWER_QUOTA.items()},
        "columns": ["1-2 orders", "3-4 orders", "5-6 orders"],
        "total": LOWER_TOTAL,
        "station_counts": {"1": 45, "2": 108, "3": 27},
        "async_release_minimum": ASYNC_RELEASE_MINIMUM,
        "lower_learning_rate": LOWER_LEARNING_RATE,
        "upper_learning_rate": UPPER_LEARNING_RATE,
        "critic_learning_rate": CRITIC_LEARNING_RATE,
        "gamma": GAMMA,
        "gae_lambda": GAE_LAMBDA,
        "experts_per_parent": EXPERT_TRAJECTORIES_PER_PARENT,
        "expert_parents": EXPERT_PARENT_COUNT,
        "expert_trajectories": EXPERT_TRAJECTORY_TOTAL,
        "formal_run": "not authorized in F8 code-only phase",
    })


def validate_quota_counts(counts):
    """Validate observed ``{(stations, band): count}`` values exactly."""
    expected = {(stations, band): value
                for stations, row in LOWER_QUOTA.items()
                for band, value in zip(("1-2", "3-4", "5-6"), row)}
    actual = {(int(k[0]), str(k[1])): int(v) for k, v in counts.items()}
    if actual != expected:
        missing = {k: v for k, v in expected.items() if actual.get(k) != v}
        extra = {k: v for k, v in actual.items() if k not in expected}
        raise ValueError(f"F8 lower quota mismatch: missing_or_wrong={missing}, extra={extra}")
    if sum(actual.values()) != LOWER_TOTAL:
        raise ValueError("F8 lower quota total must be 180")
    return True


def formal_authorized(argv):
    """The formal gate is intentionally explicit and never implicit."""
    return "--authorize-formal-run" in argv
