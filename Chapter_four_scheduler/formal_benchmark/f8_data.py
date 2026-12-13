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
from itertools import combinations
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
    if not asynchronous:
        return tuple(0 for _ in range(order_count))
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


def hr_cross_station_competition(instance):
    """Return legal cross-station HR/non-HR resource conflicts.

    This deliberately checks alternatives and modes rather than resource
    counts.  A pair is counted only when an HR alternative and an H/R/HR
    alternative for another stage use the same worker or robot on different
    stations.
    """
    compile_alternatives(instance)
    alternatives = tuple(instance.alternatives)
    rows = []
    for left in alternatives:
        for right in alternatives:
            if left.station_id == right.station_id or left.stage_id == right.stage_id:
                continue
            if left.mode != "HR" and right.mode != "HR":
                continue
            if left.mode == "HR":
                hr, other = left, right
            else:
                hr, other = right, left
            shared = []
            if hr.worker_id and hr.worker_id == other.worker_id:
                shared.append(("worker", hr.worker_id))
            if hr.robot_id and hr.robot_id == other.robot_id:
                shared.append(("robot", hr.robot_id))
            for resource, resource_id in shared:
                rows.append((hr.stage_id, other.stage_id, hr.station_id,
                             other.station_id, resource, resource_id))
    return tuple(sorted(set(rows)))


def satisfies_multi_station_requirements(instance, *, require_hr_cross=True):
    """Audit one generated instance against F8 structural requirements."""
    stations = len(instance.stations)
    competition = resource_competition(instance)
    hr_cross = hr_cross_station_competition(instance)
    modes = {q.mode for q in instance.alternatives}
    return dict(stations=stations, modes=tuple(sorted(modes)),
                has_hr=bool({"HR"} & modes),
                has_non_hr=bool(modes - {"HR"}),
                has_shared_resources=competition["has_competition"],
                hr_cross=bool(hr_cross), hr_cross_rows=hr_cross,
                valid=competition["has_competition"] and
                      (not require_hr_cross or bool(hr_cross)))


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


def enumerate_forbidden_projections(parents):
    """Enumerate every non-empty order subset for every parent factory.

    The returned semantic set is intentionally independent of nominal IDs and
    paths.  Invalid or infeasible projections are recorded, never silently
    treated as valid exclusions.
    """
    from model import FactoryAssignment
    from allocation.coordinator import project_factory
    records, semantics, errors = [], set(), []
    for parent in parents:
        orders = tuple(o.id for o in parent.orders)
        for size in range(1, len(orders) + 1):
            for selected in combinations(orders, size):
                for factory in parent.factories:
                    assignment = FactoryAssignment(tuple((oid, factory.id) for oid in selected))
                    try:
                        projected = project_factory(parent, assignment, factory.id)
                        if projected is None:
                            continue
                        validate_instance(projected).raise_if_invalid()
                        digest = semantic(projected)
                        semantics.add(digest)
                        records.append(dict(parent=parent.id, factory=factory.id,
                                            orders=selected, semantic=digest))
                    except Exception as exc:
                        errors.append(dict(parent=parent.id, factory=factory.id,
                                           orders=selected, error=str(exc)))
    return dict(semantics=semantics, records=records, errors=errors)


def build_isolation_ledger(parents, *, inventory_complete=True):
    if not inventory_complete:
        raise ValueError("F8 historical inventory is incomplete")
    audit = enumerate_forbidden_projections(tuple(parents))
    return IsolationLedger(audit["semantics"], complete=True), audit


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


def _band(order_count):
    if order_count <= 2:
        return "1-2"
    if order_count <= 4:
        return "3-4"
    return "5-6"


def _expected_cells():
    plan = quota_plan()["table"]
    return {(int(stations), band): count for stations, row in plan.items()
            for band, count in zip(("1-2", "3-4", "5-6"), row)}


def prepare_formal_training_data(output_dir, *, seed=88000, historical_parents=()):
    """Generate and freeze the F8 180-instance lower training bank.

    This is the future formal stage; the guarded F8 runner never calls it in
    the code-only delivery.  It has a finite candidate budget and fails closed
    when a structural quota cannot be met.
    """
    output_dir = Path(output_dir)
    expected = _expected_cells()
    ledger, isolation = build_isolation_ledger(tuple(historical_parents))
    counts = Counter(); records = []; rejections = []
    async_cells = set(); async_total = 0; ordinal = 0
    for (stations, band), target in expected.items():
        if not target:
            continue
        orders = {"1-2": 1, "3-4": 3, "5-6": 5}[band]
        # The first candidate in every non-empty cell is asynchronous.  The
        # remaining deterministic quota is filled until the global minimum90.
        for cell_index in range(target):
            accepted = None
            for attempt in range(500):
                current_seed = seed + ordinal * 1000 + attempt
                try:
                    candidate = generate_training_fixture(current_seed, orders=orders, stations=stations,
                                                          topology=("chain", "fork_join", "random")[attempt % 3])
                    require_async = (cell_index == 0 or async_total < ASYNC_RELEASE_MINIMUM)
                    if require_async:
                        candidate = async_release_variant(candidate, current_seed + 17, maximum=12)
                    else:
                        candidate = with_release_times(candidate, (0,) * len(candidate.orders))
                    candidate = replace(candidate, id=f"f8_lower_{ordinal:03d}")
                    audit = satisfies_multi_station_requirements(candidate, require_hr_cross=stations > 1)
                    if not audit["valid"]:
                        raise ValueError("structural resource competition requirement not met")
                    digest = ledger.admit(candidate, source=candidate.id)
                    accepted = (candidate, audit, digest, require_async, current_seed)
                    break
                except Exception as exc:
                    rejections.append(dict(cell=[stations, band], ordinal=ordinal,
                                           seed=current_seed, error=str(exc)))
            if accepted is None:
                raise RuntimeError(f"F8 candidate budget exhausted for cell {(stations, band)}")
            candidate, audit, digest, was_async, current_seed = accepted
            file = output_dir / "local_train" / f"{candidate.id}.json"
            from model import save_instance
            save_instance(candidate, file)
            releases = tuple(o.release_time for o in candidate.orders)
            async_total += int(len(set(releases)) > 1 and 0 in releases)
            if was_async:
                async_cells.add((stations, band))
            counts[(stations, band)] += 1; ordinal += 1
            records.append(dict(id=candidate.id, path=file.name, stations=stations,
                                orders=orders, band=band, seed=current_seed,
                                semantic=digest, release_times=releases,
                                asynchronous=len(set(releases)) > 1,
                                competition=audit))
    validate_quota_counts(counts)
    if async_total < ASYNC_RELEASE_MINIMUM:
        raise RuntimeError(f"F8 asynchronous release quota unmet: {async_total}")
    if async_cells != {cell for cell, value in expected.items() if value}:
        raise RuntimeError("Every non-empty quota cell must contain an asynchronous instance")
    manifest = dict(version="f8-lower-180-v1", total=len(records), records=records,
                    quota={f"{k[0]}:{k[1]}": v for k, v in counts.items()},
                    asynchronous=release_statistics(records), rejections=rejections,
                    forbidden_projection_count=len(isolation["semantics"]),
                    forbidden_projection_errors=isolation["errors"])
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "data_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return manifest
