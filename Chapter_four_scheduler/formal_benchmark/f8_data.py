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
                   validate_dag, save_instance)
from .f7_data import semantic as f7_semantic
from .f8_config import ASYNC_RELEASE_MINIMUM, LOWER_TOTAL, quota_plan, validate_quota_counts
from .f7_data import ROOT, OUT as F7_OUT, feasible_schedule, write
from .unified import sha256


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
    instance = compile_alternatives(instance).instance
    by_station = {}
    stage_orders = {s.id: s.order_id for s in instance.stages}
    for alt in instance.alternatives:
        by_station.setdefault(alt.station_id, []).append(alt)
    stations = sorted(by_station)
    shared_workers, shared_robots, shared_pairs = set(), set(), set()
    for i, left in enumerate(stations):
        for right in stations[i + 1:]:
            for a in by_station[left]:
                for b in by_station[right]:
                    if stage_orders[a.stage_id] == stage_orders[b.stage_id]:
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
    instance = compile_alternatives(instance).instance
    stage_orders = {s.id: s.order_id for s in instance.stages}
    alternatives = tuple(instance.alternatives)
    rows = []
    for left in alternatives:
        for right in alternatives:
            if left.station_id == right.station_id or stage_orders[left.stage_id] == stage_orders[right.stage_id]:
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
    station_coverage = len(competition["stations"]) == stations
    mixed_modes = {"H", "R", "HR"} <= modes
    cross_station_ok = stations == 1 or (
        competition["has_competition"] and
        (not require_hr_cross or bool(hr_cross))
    )
    return dict(
        stations=stations,
        modes=tuple(sorted(modes)),
        has_hr="HR" in modes,
        has_non_hr=bool(modes - {"HR"}),
        has_shared_resources=competition["has_competition"],
        hr_cross=bool(hr_cross),
        hr_cross_rows=hr_cross,
        valid=station_coverage and mixed_modes and cross_station_ok,
    )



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
    """Every eligible nonempty subset, including already single-factory inputs."""
    from model import FactoryAssignment, feasible_factories_by_order
    from allocation.coordinator import project_factory
    records, semantics = [], set()
    for parent in parents:
        semantics.add(semantic(parent))
        feasible = feasible_factories_by_order(parent)
        for factory in parent.factories:
            orders = tuple(o.id for o in parent.orders if factory.id in feasible[o.id])
            for size in range(1, min(len(orders), 6) + 1):
                for selected in combinations(orders, size):
                    assignment = FactoryAssignment(tuple((oid, factory.id) for oid in selected))
                    projected = project_factory(parent, assignment, factory.id)
                    if projected is None:
                        raise ValueError("Eligible nonempty projection disappeared")
                    validate_instance(projected).raise_if_invalid()
                    digest = semantic(projected)
                    semantics.add(digest)
                    records.append(dict(parent=parent.id, factory=factory.id,
                                        orders=selected, semantic=digest))
    return dict(semantics=semantics, records=records, errors=[],
                subset_limit=6)  # all possible F8 training sizes; larger subsets cannot match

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
    if not 1<=order_count<=6:raise ValueError('Unsupported F8 order count')
    if order_count <= 2:
        return "1-2"
    if order_count <= 4:
        return "3-4"
    return "5-6"


def _expected_cells():
    plan = quota_plan()["table"]
    return {(int(stations), band): count for stations, row in plan.items()
            for band, count in zip(("1-2", "3-4", "5-6"), row)}


def frozen_f7_manifest():
    """Read only; never let F7 prepare() rebuild a missing historical bank."""
    from model import load_instance
    manifest = json.loads((F7_OUT / "data_manifest.json").read_text(encoding="utf8"))
    if sum(r['split']=='train' for r in manifest['parents'])!=60 or sum(r['split']=='validation' for r in manifest['parents'])!=12:
        raise ValueError('Wrong frozen F7 parent split')
    if len({r['id'] for r in manifest['parents']})!=72 or len(manifest['local_train'])!=180:
        raise ValueError('Incomplete F7 source bank')
    for row in manifest["parents"] + manifest["local_train"] + manifest["validation_local"]:
        path = F7_OUT / row["path"]
        if sha256(path) != row["sha256"] or semantic(load_instance(path)) != row["semantic"]:
            raise ValueError("F7 frozen instance mismatch: " + str(path))
    return manifest

def historical_inventory(manifest):
    """Verify frozen F7 historical inventory, not just a caller-supplied flag.

    Conservative: all historical parents/singletons except explicitly declared
    training banks are forbidden. F7 validation and F2 holdout are mandatory.
    """
    from model import load_instance
    audit = json.loads((F7_OUT / "split_audit.json").read_text(encoding="utf8"))
    if audit.get("scan_errors") or not audit.get("historical_inputs"):
        raise ValueError("Missing or incomplete F7 historical inventory")
    records = audit["historical_inputs"]
    forbidden, seen, inventory = [], set(), []
    for row in records:
        path = ROOT / row["path"]
        if sha256(path) != row["sha256"]:
            raise ValueError("Historical hash mismatch: " + str(path))
        instance = load_instance(path)
        digest = semantic(instance)
        if digest != row["semantic"]:
            raise ValueError("Historical semantic mismatch: " + str(path))
        parts = Path(row["path"]).parts
        train = ("local_train" in parts or ("train" in parts and "acceptance" not in parts))
        inventory.append(dict(path=row["path"], sha256=row["sha256"], semantic=digest,
                              classification="training" if train else "forbidden"))
        if not train and digest not in seen:
            forbidden.append(instance); seen.add(digest)
    for row in manifest["parents"] + manifest["validation_local"]:
        if row.get("split") == "train":
            continue
        instance = load_instance(F7_OUT / row["path"]); digest = semantic(instance)
        if digest not in seen:
            forbidden.append(instance); seen.add(digest)
    holdouts = [r for r in inventory if "P4_C04_F2_FINAL_SEVEN/instances/" in r["path"]]
    if len(holdouts) != 18:
        raise ValueError("F2 holdout inventory must contain all 18 instances")
    return forbidden, inventory

def verify_bank(output_dir):
    from model import load_instance
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / "data_manifest.json").read_text(encoding="utf8"))
    if manifest["total"] != LOWER_TOTAL or len(manifest["records"]) != LOWER_TOTAL:
        raise ValueError("Incomplete F8 training bank")
    if (manifest['inventory_sha'] != sha256(F7_OUT/'split_audit.json') or
        manifest["f7_manifest_sha"] != sha256(F7_OUT / "data_manifest.json")):
        raise ValueError("F7 data changed")
    counts = {k: 0 for k in _expected_cells()}
    seen = set();async_cells=set();async_count=0;hr_count=0
    for row in manifest["records"]:
        p = output_dir / "local_train" / row["path"]
        instance = load_instance(p)
        if sha256(p) != row["sha256"] or semantic(instance) != row["semantic"]:
            raise ValueError("F8 data hash mismatch: " + str(p))
        if row["semantic"] in seen:
            raise ValueError("Duplicate F8 sample")
        seen.add(row["semantic"])
        cell=(len(instance.stations), _band(len(instance.orders)))
        counts[cell] += 1
        audit=satisfies_multi_station_requirements(instance,require_hr_cross=False)
        if not audit['valid']:raise ValueError('F8 structure mismatch')
        hr_count+=int(cell[0]>1 and audit['hr_cross'])
        times=[o.release_time for o in instance.orders]
        if len(set(times))>1 and 0 in times:async_count+=1;async_cells.add(cell)
    validate_quota_counts(counts)
    if async_count<90 or hr_count<108 or async_cells!={k for k,v in counts.items() if v}:raise ValueError('F8 diversity mismatch')
    return manifest

def _fresh_candidate(stations, orders, seed, ordinal, asynchronous):
    # Vary the configuration independently of rejection attempts.
    from model import generate_instance
    topology = ("chain", "fork_join", "random")[ordinal % 3]
    profile = explicit_factory_config(stations, workers=1 + ordinal % stations,
                                      robots=1 + (ordinal // 2) % stations,
                                      multiplier=1 + ordinal % 2)
    config = dict(orders=orders, stages_per_order=4 + ordinal % 3,
                  topology=topology, release_time=0,
                  qualification_probability=(.80,.90,1.)[ordinal % 3],
                  conflict_probability=(.2,.4,.6)[ordinal % 3],
                  duration_range=[2,12], mode_weights={"H":1,"R":1,"H/R":1,"H&R":1+ordinal%3},
                  factories=[profile])
    candidate = generate_instance(config, seed)
    return with_release_times(candidate, release_times(orders, seed+17, asynchronous, 12)), config

def feasibility_audit(instance):
    """One deterministic feasible replay; count exposed competing legal choices,
    not simultaneous illegal resource occupation or proven performance benefit.
    """
    from engine import EventEnv,StartAction
    from validation.consistency import check_schedule
    env=EventEnv(instance)
    alternatives={q.id:q for q in instance.alternatives}
    orders={s.id:s.order_id for s in instance.stages}
    opportunities=0;hr_opportunities=0
    for _ in range(3*len(instance.stages)+len(instance.orders)+5):
        if env.terminated:break
        legal=env.get_legal_actions()
        starts=[a for a in legal if isinstance(a,StartAction)]
        qs=[alternatives[a.alternative_id] for a in starts]
        competing=False;hr=False
        for i,a in enumerate(qs):
            for b in qs[i+1:]:
                if a.station_id==b.station_id or orders[a.stage_id]==orders[b.stage_id]:continue
                shared=(a.worker_id is not None and a.worker_id==b.worker_id) or (a.robot_id is not None and a.robot_id==b.robot_id)
                if shared:
                    competing=True;hr=hr or a.mode=="HR" or b.mode=="HR"
        opportunities+=int(competing);hr_opportunities+=int(hr)
        env.step(starts[0] if starts else legal[-1])
    if not env.terminated:raise RuntimeError("Feasibility replay incomplete")
    check_schedule(instance,env.get_schedule()).require_valid()
    return dict(feasible_replay=True,competing_decision_states=opportunities,
                hr_competing_decision_states=hr_opportunities)

def _build_bank_records(output_dir,pool,ledger,expected,seed,*,min_async,min_hr):
    """Shared finite generator. Tests supply a small explicit quota in tmp_path."""
    output_dir=Path(output_dir)
    counts = {k: 0 for k in expected}; records=[]; rejections=[]
    used_sources=set()
    async_total=0; hr_total=0; async_cells=set(); ordinal=0
    for (stations, band), target in expected.items():
        for cell_index in range(target):
            # A multi-station sample must have different orders to compete.
            if band=="1-2":
                orders=2 if stations>1 or cell_index%2==0 else 1
            elif band=="3-4":
                orders=3+cell_index%2
            else:
                orders=5+cell_index%2
            require_async=cell_index%2==0 and orders>=2
            require_hr=stations>1 and cell_index < (4*target+4)//5
            accepted=None
            # Try frozen training projections of this exact shape first.
            candidates=[(p,r) for p,r in pool if len(p.stations)==stations and len(p.orders)==orders and r['sha256'] not in used_sources]
            for attempt in range(len(candidates)+500):
                current_seed=seed+ordinal*1000+attempt
                try:
                    if attempt < len(candidates):
                        raw, src=candidates[attempt]
                        candidate=with_release_times(raw, release_times(orders,current_seed,require_async))
                        source=dict(kind="F7 training projection",parent=src["parent"],source_sha=src["sha256"],assignment=src["assignment"])
                        config=raw.generation_config
                    else:
                        candidate,config=_fresh_candidate(stations,orders,current_seed,ordinal,require_async)
                        source=dict(kind="new independent training parent",parent=f"f8_lower_{ordinal:03d}")
                    candidate=replace(candidate,id=f"f8_lower_{ordinal:03d}")
                    audit=satisfies_multi_station_requirements(candidate,require_hr_cross=require_hr)
                    if not audit["valid"]:
                        raise ValueError("Structural requirements unmet")
                    # Validate a real feasible schedule; never filter by objective.
                    dynamic=feasibility_audit(candidate)
                    audit.update(dynamic)
                    digest=ledger.admit(candidate,source=candidate.id)
                    accepted=(candidate,audit,digest,current_seed,source,config)
                    break
                except (ValueError,RuntimeError) as exc:
                    rejections.append(dict(cell=[stations,band],ordinal=ordinal,seed=current_seed,error=str(exc)))
            if accepted is None:
                raise RuntimeError(f"F8 candidate budget exhausted: {(stations,band)}")
            candidate,audit,digest,current_seed,source,config=accepted
            if 'source_sha' in source:used_sources.add(source['source_sha'])
            file=output_dir/"local_train"/(candidate.id+".json")
            save_instance(candidate,file)
            releases=tuple(o.release_time for o in candidate.orders)
            asynchronous=len(set(releases))>1 and 0 in releases
            async_total+=int(asynchronous)
            if asynchronous:async_cells.add((stations,band))
            hr_total+=int(stations>1 and audit["hr_cross"])
            counts[(stations,band)]+=1; ordinal+=1
            records.append(dict(id=candidate.id,path=file.name,stations=stations,
                                orders=orders,band=band,seed=current_seed,source=source,config=config,
                                sha256=sha256(file),semantic=digest,release_times=releases,
                                asynchronous=asynchronous,competition=audit))
    if counts!=expected:raise ValueError("Quota mismatch")
    if async_total<min_async or async_cells!={k for k,v in expected.items() if v}:
        raise ValueError("Asynchronous release quota unmet")
    if hr_total<min_hr:raise ValueError("HR cross-station quota unmet")
    return records,counts,rejections,hr_total

def prepare_formal_training_data(output_dir, *, seed=20268900):
    """Freeze 180 real feasible instances. Only called by authorized CLI."""
    from model import load_instance
    output_dir=Path(output_dir)
    if (output_dir/"data_manifest.json").exists():return verify_bank(output_dir)
    manifest7=frozen_f7_manifest()
    forbidden,inventory=historical_inventory(manifest7)
    ledger,isolation=build_isolation_ledger(forbidden)
    expected=_expected_cells()
    pool=[(load_instance(F7_OUT/r["path"]),r) for r in manifest7["local_train"]]
    records,counts,rejections,hr_total=_build_bank_records(output_dir,pool,ledger,expected,seed,
                                                         min_async=ASYNC_RELEASE_MINIMUM,min_hr=108)
    validate_quota_counts(counts)
    result=dict(version="f8-lower-180-v2",total=len(records),records=records,
                quota={f"{k[0]}:{k[1]}":v for k,v in counts.items()},
                asynchronous=release_statistics(records),hr_cross_count=hr_total,rejections=rejections,
                forbidden_projection_count=len(isolation["semantics"]),
                f7_manifest_sha=sha256(F7_OUT/"data_manifest.json"),
                inventory_sha=sha256(F7_OUT/"split_audit.json"))
    write(output_dir/"isolation_audit.json",dict(inventory=inventory,**{k:v for k,v in isolation.items() if k!="semantics"}))
    write(output_dir/"data_manifest.json",result)
    return verify_bank(output_dir)
