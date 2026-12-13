"""F8 training-data design and isolation primitives.

The functions here are planning/building primitives.  They never write the
formal F8 data bank unless a future caller explicitly supplies an output path.
The default F8 command therefore cannot accidentally start data preparation.
"""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import hashlib
import json
from model import (compile_alternatives, generate_instance, validate_instance,
                   validate_dag)
from .f7_data import semantic as f7_semantic
from .f8_config import ASYNC_RELEASE_MINIMUM, LOWER_TOTAL, quota_plan, validate_quota_counts


def semantic(instance):
    """F7 semantic digest, kept in one named F8 boundary for auditability."""
    return f7_semantic(instance)


def release_times(order_count, seed, asynchronous=True, maximum=12):
    """Deterministically produce release times with zero and, when requested,
    at least one later release.  This function has no global RNG side effect.
    """
    if order_count < 1 or maximum < 1:
        raise ValueError("order_count and maximum must be positive")
    import random
    rng = random.Random(seed)
    values = [0] + [rng.randint(0, maximum) for _ in range(order_count - 1)]
    if asynchronous and order_count > 1 and len(set(values)) == 1:
        values[1] = maximum
    return tuple(values)


def with_release_times(instance, times):
    """Replace releases and recompute the safe static horizon.

    The horizon uses each stage's longest legal duration, matching the model's
    conservative bound.  No schedule is run by this helper.
    """
    if len(times) != len(instance.orders) or any(type(x) is not int or x < 0 for x in times):
        raise ValueError("release times must be nonnegative integers, one per order")
    orders = tuple(replace(order, release_time=int(t)) for order, t in zip(instance.orders, times))
    longest = sum(max(q.duration for q in instance.alternatives if q.stage_id == stage.id)
                  for stage in instance.stages)
    updated = replace(instance, orders=orders,
                      time_upper_bound=max(1, max(times, default=0) + longest))
    validate_dag(updated).raise_if_invalid()
    validate_instance(updated).raise_if_invalid()
    return updated


def async_release_variant(instance, seed, maximum=12):
    """Create a validated asynchronous-release copy of an instance."""
    return with_release_times(instance, release_times(len(instance.orders), seed, True, maximum))


def explicit_factory_config(stations, workers=None, robots=None, multiplier=1):
    """Return the per-factory profile required by the B-stage generator."""
    if stations < 1:
        raise ValueError("stations must be positive")
    return dict(workers=workers if workers is not None else stations,
                robots=robots if robots is not None else stations,
                stations=stations, duration_multiplier=multiplier)


def generate_training_fixture(seed=88001, orders=3, stations=2, topology="fork_join"):
    """Small deterministic fixture for unit tests only.

    It uses explicit per-factory resources and never writes a file.  Formal F8
    preparation must use the gated runner and its frozen source inventory.
    """
    if orders < 1 or stations not in (1, 2, 3):
        raise ValueError("fixture supports positive orders and 1-3 stations")
    config = dict(orders=orders, stages_per_order=4, topology=topology,
                  release_time=0, qualification_probability=1.0,
                  conflict_probability=1.0,
                  mode_weights={"H": 1, "R": 1, "H/R": 1, "H&R": 1},
                  factories=[explicit_factory_config(stations)])
    instance = generate_instance(config, seed)
    return async_release_variant(instance, seed + 17, maximum=6)


def resource_competition(instance):
    """Measure competition from compiled legal alternatives, not counts.

    A worker/robot is shared only when legal alternatives on two different
    stations use it for different stages.  Returned sets are deterministic.
    """
    compile_alternatives(instance)
    by_station = {}
    for alt in instance.alternatives:
        by_station.setdefault(alt.station_id, []).append(alt)
    stations = sorted(by_station)
    shared_workers, shared_robots, shared_pairs = set(), set(), set()
    for i, left in enumerate(stations):
        for right in stations[i + 1:]:
            for a in by_station[left]:
                for b in by_station[right]:
                    if a.stage_id == b.stage_id:
                        continue
                    if a.worker_id and a.worker_id == b.worker_id:
                        shared_workers.add(a.worker_id); shared_pairs.add((left, right, "worker", a.worker_id))
                    if a.robot_id and a.robot_id == b.robot_id:
                        shared_robots.add(a.robot_id); shared_pairs.add((left, right, "robot", a.robot_id))
    return dict(stations=stations, shared_workers=tuple(sorted(shared_workers)),
                shared_robots=tuple(sorted(shared_robots)),
                pairs=tuple(sorted(shared_pairs)),
                has_competition=bool(shared_pairs))


def release_statistics(records):
    """Summarize release diversity without inspecting scheduling outcomes."""
    rows = list(records)
    async_count = sum(len(set(row["release_times"])) > 1 and 0 in row["release_times"] for row in rows)
    return dict(total=len(rows), asynchronous=async_count,
                minimum_required=ASYNC_RELEASE_MINIMUM,
                release_values=Counter(t for row in rows for t in row["release_times"]))


class IsolationLedger:
    """Auditable semantic exclusion ledger for future F8 preparation."""
    def __init__(self, forbidden_semantics=(), *, complete=True):
        self.forbidden = set(forbidden_semantics)
        self.accepted = set()
        self.complete = bool(complete)

    def require_complete(self):
        if not self.complete:
            raise ValueError("Historical isolation inventory is incomplete")

    def admit(self, instance, *, source="unknown"):
        self.require_complete()
        digest = semantic(instance)
        if digest in self.forbidden:
            raise ValueError(f"Forbidden historical/validation/test projection: {source}")
        if digest in self.accepted:
            raise ValueError(f"Duplicate semantic training instance: {source}")
        self.accepted.add(digest)
        return digest

    def reject_if_forbidden(self, instance):
        self.require_complete()
        if semantic(instance) in self.forbidden:
            raise ValueError("Instance belongs to the forbidden isolation set")
        return True


def validate_source_inventory(records, required_paths):
    """Fail closed when a historical input manifest is missing a file."""
    paths = {str(row.get("path")) for row in records}
    missing = sorted(set(map(str, required_paths)) - paths)
    if missing:
        raise FileNotFoundError("Incomplete F8 historical input inventory: " + ", ".join(missing))
    return True


def build_quota_plan(observed_counts):
    validate_quota_counts(observed_counts)
    return quota_plan()


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
