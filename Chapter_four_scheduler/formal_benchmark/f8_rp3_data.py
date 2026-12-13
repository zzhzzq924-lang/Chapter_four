"""Independent factorial F8-RP3 data design; import and planning do no I/O writes.

The original F8 builder and all learning/environment modules remain untouched.
Formal preparation requires a separate explicit authorization, never a CLI default.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import json
import math
import random
import tempfile

from model import generate_instance, load_instance, save_instance
from . import f8_data as old
from .f8_config import validate_quota_counts
from .unified import sha256

VERSION = "f8-rp3-factorial-v1"
CONFIG = Path(__file__).resolve().parents[1] / "configs/f8_rp3_factorial_data.json"
FACTORS = ("stations", "orders", "topology", "qualification", "conflict",
           "workers", "robots", "asynchronous", "stages")


def configuration():
    return json.loads(CONFIG.read_text(encoding="utf8"))


def _balanced(values, count, rng):
    # Independently shuffled balanced marginal, including the remainder levels.
    levels = list(values)
    rng.shuffle(levels)
    result = (levels * math.ceil(count / len(levels)))[:count]
    rng.shuffle(result)
    return result


def coverage(rows):
    """Marginals and every pair; counts describe supplied rows, never schedules."""
    def key(value):
        return json.dumps(value, sort_keys=True)
    singles = {f: dict(sorted(Counter(key(r[f]) for r in rows).items())) for f in FACTORS}
    pairs = {}
    for a, b in combinations(FACTORS, 2):
        counts = Counter(key([r[a], r[b]]) for r in rows)
        levels = [(json.loads(x), json.loads(y)) for x in singles[a] for y in singles[b]]
        missing = [list(x) for x in levels if key(list(x)) not in counts]
        pairs[a + "__" + b] = dict(counts=dict(sorted(counts.items())),
                                      missing=missing, observed=len(counts),
                                      cartesian=len(levels))
    return dict(total=len(rows), factors=singles, pairs=pairs)


def make_plan(seed=None):
    """Plan 180 parameter rows only. Does NOT generate 180 scheduling instances.

    Independent balanced marginals followed by seeded pair-discrepancy swaps.
    Structural station/order quotas and order-stratified release labels are fixed.
    """
    cfg = configuration()
    rng = random.Random(cfg["seed"] if seed is None else seed)
    rows = []
    for stations, counts in cfg["quota"].items():
        for band, count, values in zip(("1-2", "3-4", "5-6"), counts,
                                       ((1, 2), (3, 4), (5, 6))):
            choices = (2,) if int(stations) > 1 and band == "1-2" else values
            for orders in _balanced(choices, count, rng):
                rows.append(dict(stations=int(stations), orders=orders, band=band))
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["stations"], row["orders"]].append(i)
    for (_, orders), indexes in groups.items():
        rng.shuffle(indexes)
        n_async = min(len(indexes) - 1, math.ceil(len(indexes) * cfg["async_fraction_per_order_stratum"])) if orders > 1 else 0
        for j, index in enumerate(indexes):
            rows[index]["asynchronous"] = j < n_async
    columns = ("topology", "qualification", "conflict", "stages", "workers", "robots")
    for column in columns[:4]:
        for row, value in zip(rows, _balanced(cfg[column], len(rows), rng)):
            row[column] = value
    for s in (1, 2, 3):
        indexes = [i for i, r in enumerate(rows) if r["stations"] == s]
        for column in ("workers", "robots"):
            for index, value in zip(indexes, _balanced(range(1, s + 2), len(indexes), rng)):
                rows[index][column] = value
    # Minimize deviation from independent pair counts, without changing marginals.
    score_factors = ("stations", "orders", "asynchronous") + columns
    def score():
        result = 0.
        for a, b in combinations(score_factors, 2):
            ca, cb = Counter(r[a] for r in rows), Counter(r[b] for r in rows)
            counts = Counter((r[a], r[b]) for r in rows)
            for x in ca:
                for y in cb:
                    expected = ca[x] * cb[y] / len(rows)
                    result += (counts[x, y] - expected) ** 2 / expected
        return result
    best = score()
    for _ in range(cfg["balance_swaps"]):
        a, b = rng.sample(range(len(rows)), 2)
        column = rng.choice(columns)
        if column in ("workers", "robots") and rows[a]["stations"] != rows[b]["stations"]:
            continue
        if rows[a][column] == rows[b][column]:
            continue
        rows[a][column], rows[b][column] = rows[b][column], rows[a][column]
        candidate = score()
        if candidate <= best:
            best = candidate
        else:
            rows[a][column], rows[b][column] = rows[b][column], rows[a][column]
    for i, row in enumerate(rows):
        row.update(id=f"f8_rp3_{i:03d}", slot=i, seed=rng.randrange(1, 2**31),
                   version=VERSION)
    validate_plan(rows)
    return rows


def validate_plan(rows):
    counts = Counter((r["stations"], r["band"]) for r in rows)
    for stations in (1, 2, 3):
        for band in ("1-2", "3-4", "5-6"):
            counts.setdefault((stations, band), 0)
    validate_quota_counts(counts)
    if sum(r["asynchronous"] for r in rows) < 90:
        raise ValueError("Asynchronous quota unmet")
    if any(r["asynchronous"] for r in rows if r["orders"] == 1):
        raise ValueError("Singleton cannot have staggered releases")
    for stations, orders in {(r["stations"], r["orders"]) for r in rows if r["orders"] > 1}:
        if {r["asynchronous"] for r in rows if (r["stations"], r["orders"]) == (stations, orders)} != {False, True}:
            raise ValueError("Release coverage missing")
    main = sum(r["qualification"] in (.72, .76, .80, .84) and
               r["conflict"] in (.18, .22, .26, .30) for r in rows)
    if main < math.ceil(.8 * len(rows)):
        raise ValueError("Main parameter interval quota unmet")
    for a, b in combinations(("topology", "qualification", "conflict"), 2):
        if len({(r[a], r[b]) for r in rows}) != len({r[a] for r in rows}) * len({r[b] for r in rows}):
            raise ValueError("Core factorial pair coverage missing")
    return True


def generate_slot(row, ledger, *, attempt_limit=None):
    """Bounded rejection using fixed slot factors; no Cmax-based acceptance."""
    limit = configuration()["attempt_limit"] if attempt_limit is None else attempt_limit
    config = dict(orders=row["orders"], stages_per_order=row["stages"],
                  topology=row["topology"], release_time=0,
                  qualification_probability=row["qualification"],
                  conflict_probability=row["conflict"], duration_range=[2, 12],
                  mode_weights={"H": 1, "R": 1, "H/R": 1, "H&R": 2},
                  factories=[old.explicit_factory_config(row["stations"], row["workers"], row["robots"])])
    rejected = []
    for attempt in range(limit):
        seed = row["seed"] + attempt
        try:
            inst = generate_instance(deepcopy(config), seed)
            inst = replace(old.with_release_times(inst, old.release_times(
                row["orders"], seed + 17, row["asynchronous"])), id=row["id"])
            audit = old.satisfies_multi_station_requirements(inst, require_hr_cross=row["stations"] > 1)
            if not audit["valid"]:
                raise ValueError("Structural competition requirements unmet")
            audit.update(old.feasibility_audit(inst))
            digest = ledger.admit(inst, source=row["id"])
            return inst, dict(factors=deepcopy(row), seed=seed, config=config,
                              semantic=digest, competition=audit, rejections=rejected)
        except (ValueError, RuntimeError) as exc:
            rejected.append(dict(seed=seed, error=str(exc)))
    raise RuntimeError(f"Slot {row['id']} exhausted {limit} attempts: {rejected}")


def verify_record(path, record, ledger):
    if sha256(path) != record["sha256"]:
        raise ValueError("RP3 file SHA mismatch")
    inst = load_instance(path)
    if old.semantic(inst) != record["semantic"]:
        raise ValueError("RP3 semantic mismatch")
    f = record["factors"]
    if (len(inst.stations), len(inst.orders), len(inst.workers), len(inst.robots)) != (
            f["stations"], f["orders"], f["workers"], f["robots"]):
        raise ValueError("RP3 resource shape mismatch")
    actual_async = len({o.release_time for o in inst.orders}) > 1
    generated = inst.generation_config.get("config", {})
    if actual_async != f["asynchronous"] or any(
            generated.get(k) != v for k, v in record["config"].items()):
        raise ValueError("RP3 generated factors mismatch")
    expected = {"orders": f["orders"], "stages_per_order": f["stages"],
                "topology": f["topology"], "qualification_probability": f["qualification"],
                "conflict_probability": f["conflict"]}
    if any(generated.get(k) != v for k, v in expected.items()):
        raise ValueError("RP3 planned factors mismatch")
    if inst.generation_config.get("seed") != record["seed"] or tuple(
            o.release_time for o in inst.orders) != old.release_times(
                f["orders"], record["seed"] + 17, f["asynchronous"]):
        raise ValueError("RP3 seed/release mismatch")
    audit = old.satisfies_multi_station_requirements(inst, require_hr_cross=f["stations"] > 1)
    if not audit["valid"]:
        raise ValueError("RP3 competition mismatch")
    old.feasibility_audit(inst)
    ledger.admit(inst, source=str(path))
    return inst


def _populate_data(root, plan, ledger, isolation, inventory, source_hashes):
    """Write only into the caller's unpublished staging directory."""
    records = []
    for row in plan:
        inst, record = generate_slot(row, ledger)
        path = root / "local_train" / (inst.id + ".json")
        save_instance(inst, path)
        record.update(path=path.relative_to(root).as_posix(), sha256=sha256(path))
        records.append(record)
    result = dict(version=VERSION, dataset_role="rp3-lower-training", config=configuration(), config_sha=sha256(CONFIG),
                  planned_coverage=coverage(plan), actual_parameter_coverage=coverage([r["factors"] for r in records]),
                  records=records, **source_hashes)
    old.write(root / "isolation_audit.json", dict(inventory=inventory,
              forbidden_semantics=sorted(ledger.forbidden),
              **{k:v for k,v in isolation.items() if k != "semantics"}))
    old.write(root / "data_manifest.json", result)
    return result


def _atomic_publish(root, build, validate):
    """Same-filesystem staging, full read-back validation, one directory rename.

    Exceptions clean only our unique temporary directory. Existing datasets are
    never removed. A failed run can retry the identical destination safely.
    """
    root = Path(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise FileExistsError(root)
    with tempfile.TemporaryDirectory(prefix="." + root.name + ".staging-", dir=root.parent) as tmp:
        staging = Path(tmp)
        build(staging)
        result = validate(staging)
        old.write(staging / "published.json", dict(
            version=VERSION, dataset_role="rp3-lower-training", status="complete",
            manifest_sha=sha256(staging / "data_manifest.json"),
            isolation_sha=sha256(staging / "isolation_audit.json")))
        if root.exists():
            raise FileExistsError(root)
        staging.rename(root)
    return result


def _validate_data(root, manifest):
    """Real full-bank acceptance, shared by publication and future training reads."""
    records = manifest["records"]
    validate_plan([r["factors"] for r in records])
    audit = json.loads((root / "isolation_audit.json").read_text(encoding="utf8"))
    if audit.get("errors") or "forbidden_semantics" not in audit or not audit.get("inventory"):
        raise ValueError("Incomplete RP3 isolation inventory")
    ledger = old.IsolationLedger(audit["forbidden_semantics"])
    shared = hr = 0
    paths = set()
    for record in records:
        path = (root / record["path"]).resolve()
        if path.parent != (root / "local_train").resolve() or path.suffix != ".json" or path in paths:
            raise ValueError("Invalid or duplicate RP3 instance path")
        paths.add(path)
        inst = verify_record(path, record, ledger)
        evidence = old.satisfies_multi_station_requirements(inst, require_hr_cross=len(inst.stations)>1)
        shared += int(len(inst.stations)>1 and evidence["has_shared_resources"])
        hr += int(len(inst.stations)>1 and evidence["hr_cross"])
    if shared < 135 or hr < 108:
        raise ValueError("Final competition quota unmet")
    if {p.resolve() for p in (root / "local_train").glob("*.json")} != paths:
        raise ValueError("Unmanifested RP3 training instances")
    actual = coverage([r["factors"] for r in records])
    if manifest["planned_coverage"] != actual or manifest["actual_parameter_coverage"] != actual:
        raise ValueError("RP3 coverage mismatch")
    return manifest


def check_training_source(data_dir, *, expected_manifest_sha):
    """Fail closed: explicit RP3 path AND externally pinned SHA, no F8 fallback.

    Future training must freeze the returned SHA in its own protocol and use this
    function before reading models/instances. This function never starts training.
    """
    root = Path(data_dir).resolve()
    manifest = _check_source_identity(root, expected_manifest_sha)
    return _validate_data(root, manifest)


def _check_source_identity(root, expected_manifest_sha):
    if root.name != configuration()["output_name"]:
        raise ValueError("Expected an explicit RP3 training data directory")
    if not isinstance(expected_manifest_sha, str) or len(expected_manifest_sha) != 64 or any(
            x not in "0123456789abcdef" for x in expected_manifest_sha):
        raise ValueError("A pinned RP3 manifest SHA256 is required")
    receipt = json.loads((root / "published.json").read_text(encoding="utf8"))
    manifest = json.loads((root / "data_manifest.json").read_text(encoding="utf8"))
    if (receipt.get("version"), receipt.get("dataset_role"), receipt.get("status")) != (
            VERSION, "rp3-lower-training", "complete"):
        raise ValueError("RP3 publication incomplete or wrong version")
    if sha256(root / "data_manifest.json") != expected_manifest_sha or receipt.get("manifest_sha") != expected_manifest_sha:
        raise ValueError("RP3 pinned manifest SHA mismatch")
    if receipt.get("isolation_sha") != sha256(root / "isolation_audit.json"):
        raise ValueError("RP3 isolation SHA mismatch")
    if (manifest.get("version"), manifest.get("dataset_role"), manifest.get("config"), manifest.get("config_sha")) != (
            VERSION, "rp3-lower-training", configuration(), sha256(CONFIG)):
        raise ValueError("Wrong RP3 training data version/configuration")
    for field, path in (("f7_manifest_sha", old.F7_OUT / "data_manifest.json"),
                        ("inventory_sha", old.F7_OUT / "split_audit.json")):
        if manifest.get(field) != sha256(path):
            raise ValueError("Historical RP3 data source SHA mismatch")
    return manifest


def prepare_data(output_dir, *, authorized=False):
    """Future formal API: no final directory appears until every check passes."""
    if not authorized:
        raise PermissionError("F8-RP3 formal data generation is not authorized")
    root = Path(output_dir).resolve()
    if root.name != configuration()["output_name"] or root.exists():
        raise ValueError("Use a new independent RP3 output directory")
    manifest7 = old.frozen_f7_manifest()
    forbidden, inventory = old.historical_inventory(manifest7)
    ledger, isolation = old.build_isolation_ledger(forbidden)
    plan = make_plan()
    sources = dict(f7_manifest_sha=sha256(old.F7_OUT / "data_manifest.json"),
                   inventory_sha=sha256(old.F7_OUT / "split_audit.json"))
    def build(staging):
        _populate_data(staging, plan, ledger, isolation, inventory, sources)
    def validate(staging):
        for field, path in (("f7_manifest_sha", old.F7_OUT / "data_manifest.json"),
                            ("inventory_sha", old.F7_OUT / "split_audit.json")):
            if sources[field] != sha256(path):
                raise ValueError("Historical source changed during generation")
        return _validate_data(staging, json.loads((staging / "data_manifest.json").read_text(encoding="utf8")))
    return _atomic_publish(root, build, validate)


if __name__ == "__main__":
    # This review-stage entry deliberately exposes planning only.
    import argparse
    parser = argparse.ArgumentParser(description="F8-RP3 parameter plan only; no scheduling instances")
    parser.add_argument("--plan", action="store_true")
    parser.parse_args()
    print(json.dumps(dict(version=VERSION, formal_instances_generated=0,
                          coverage_kind="parameter plan only", coverage=coverage(make_plan())), indent=2))
