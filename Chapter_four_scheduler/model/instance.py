"""Immutable data, JSON interchange, diagnostics, DAG checks and seeded generation.

Original implementation guided by P4-C01 and the reviewed P4-C02-A contracts.
Time occupancy, execution and optimization are intentionally absent.
"""

from dataclasses import asdict, dataclass, fields
import hashlib
import heapq
import json
import math
from pathlib import Path
import random
from typing import Any

from .resources import Factory, Robot, Station, Worker

SCHEMA_VERSION = '1.0'
GENERATOR_VERSION = 'p4-c02-b-1.0'


@dataclass(frozen=True, slots=True)
class Order:
    id: str
    task_ids: tuple[str, ...]
    release_time: int = 0


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    order_id: str
    stage_ids: tuple[str, ...]


def expand_modes(modes):
    """Expand input notation without turning H/R into joint execution."""
    expanded = set()
    for mode in modes:
        if mode == 'H/R':
            expanded.update(('H', 'R'))
        elif mode in ('HR', 'H&R'):
            expanded.add('HR')
        elif mode in ('H', 'R'):
            expanded.add(mode)
        else:
            raise ValueError(f'Unknown execution mode: {mode!r}')
    return tuple(m for m in ('H', 'R', 'HR') if m in expanded)


@dataclass(frozen=True, slots=True)
class Stage:
    id: str
    order_id: str
    task_id: str
    predecessors: tuple[str, ...]
    allowed_modes: tuple[str, ...]
    object_ids: tuple[str, ...]
    required_worker_tags: tuple[str, ...] = ()
    required_robot_tags: tuple[str, ...] = ()
    required_station_tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Alternative:
    id: str
    stage_id: str
    factory_id: str
    station_id: str
    mode: str
    worker_id: str | None
    robot_id: str | None
    duration: int


@dataclass(frozen=True, slots=True)
class FactoryAssignment:
    # Pairs preserve duplicate order declarations so they can be diagnosed.
    order_to_factory: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Issue:
    code: str
    model_ids: tuple[str, ...]
    location: str
    message: str


class ValidationError(ValueError):
    def __init__(self, issues):
        self.issues = tuple(issues)
        super().__init__('; '.join(f'{x.code}@{x.location}: {x.message}' for x in self.issues))


@dataclass(frozen=True, slots=True)
class ValidationResult:
    issues: tuple[Issue, ...] = ()
    topological_order: tuple[str, ...] = ()

    @property
    def valid(self):
        return not self.issues

    def raise_if_invalid(self):
        if self.issues:
            raise ValidationError(self.issues)
        return self


@dataclass(frozen=True, slots=True)
class Instance:
    id: str
    factories: tuple[Factory, ...]
    workers: tuple[Worker, ...]
    robots: tuple[Robot, ...]
    stations: tuple[Station, ...]
    orders: tuple[Order, ...]
    tasks: tuple[Task, ...]
    stages: tuple[Stage, ...]
    alternatives: tuple[Alternative, ...]
    object_ids: tuple[str, ...]
    collaboration_pairs: tuple[tuple[str, str], ...]
    time_upper_bound: int
    time_unit: str = 'tick'
    schema_version: str = SCHEMA_VERSION
    generation_config_json: str = '{}'

    @property
    def generation_config(self):
        return json.loads(self.generation_config_json)

    def to_dict(self):
        result = asdict(self)
        result['generation_config'] = result.pop('generation_config_json')
        result['generation_config'] = json.loads(result['generation_config'])
        return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'

    @property
    def digest(self):
        return hashlib.sha256(self.to_json().encode('utf-8')).hexdigest()

    @classmethod
    def from_dict(cls, data):
        """Strict shape parsing, never coerce numeric/string/bool values to IDs/times."""
        def record(kind, value):
            value = dict(value)
            for f in fields(kind):
                if f.name in value and isinstance(value[f.name], list):
                    value[f.name] = tuple(value[f.name])
            if kind is Stage and 'allowed_modes' in value:
                value['allowed_modes'] = expand_modes(value['allowed_modes'])
            return kind(**value)
        try:
            value = dict(data)
            for key, kind in [('factories', Factory), ('workers', Worker), ('robots', Robot),
                              ('stations', Station), ('orders', Order), ('tasks', Task),
                              ('stages', Stage), ('alternatives', Alternative)]:
                value[key] = tuple(record(kind, v) for v in value[key])
            value['object_ids'] = tuple(value['object_ids'])
            value['collaboration_pairs'] = tuple(tuple(p) for p in value['collaboration_pairs'])
            value['generation_config_json'] = json.dumps(value.pop('generation_config', {}), sort_keys=True, allow_nan=False)
            return cls(**value)
        except (KeyError, TypeError, ValueError) as error:
            raise ValidationError([Issue('INVALID_SCHEMA', (), 'instance', str(error))]) from error


def load_instance(path):
    # Reading preserves invalid values for explicit validation; it does not repair them.
    return Instance.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))


def save_instance(instance, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(instance.to_json(), encoding='utf-8', newline='\n')


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _ids(values):
    return isinstance(values, tuple) and all(isinstance(x, str) and bool(x.strip()) for x in values)


def validate_dag(instance):
    issues = []
    if any(not isinstance(s, Stage) or not isinstance(s.id, str) or not _ids(s.predecessors)
           for s in instance.stages):
        return ValidationResult((Issue('INVALID_SCHEMA', ('M06',), 'stages', 'String IDs and predecessor tuples required'),))
    stages = {s.id: s for s in instance.stages}
    if len(stages) != len(instance.stages):
        issues.append(Issue('DUPLICATE_ID', ('M02', 'M06'), 'stages', 'Stage IDs must be unique'))
    indegree = {s: 0 for s in stages}
    children = {s: [] for s in stages}
    for s in instance.stages:
        if len(set(s.predecessors)) != len(s.predecessors):
            issues.append(Issue('DUPLICATE_PREDECESSOR', ('M06',), s.id, 'Repeated predecessor'))
        for pred in set(s.predecessors):
            if pred not in stages:
                issues.append(Issue('MISSING_PREDECESSOR', ('M06',), s.id, str(pred)))
            elif stages[pred].order_id != s.order_id:
                issues.append(Issue('CROSS_ORDER_PREDECESSOR', ('M06',), s.id, str(pred)))
            else:
                indegree[s.id] += 1
                children[pred].append(s.id)
    queue = [s for s, n in indegree.items() if n == 0]
    heapq.heapify(queue)
    topo = []
    while queue:
        s = heapq.heappop(queue)
        topo.append(s)
        for child in sorted(children[s]):
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(queue, child)
    if len(topo) != len(stages):
        issues.append(Issue('DAG_CYCLE', ('M06',), 'stages', 'Cycle including self-loop detected'))
    return ValidationResult(tuple(issues), tuple(topo))


def validate_instance(instance):
    """Validate static schema and every declared candidate, including coverage.

    Does not validate a schedule or claim M09--M13 execution correctness.
    """
    from .alternatives import alternative_issues, _factory_intersection
    issues = []
    def error(code, loc, msg, *models):
        issues.append(Issue(code, tuple(models), str(loc), msg))
    # Reject malformed typed records before reference/set operations; never let
    # lists/dicts or bool IDs silently become valid identifiers.
    for name, kind in [('factories', Factory), ('workers', Worker), ('robots', Robot),
                       ('stations', Station), ('orders', Order), ('tasks', Task),
                       ('stages', Stage), ('alternatives', Alternative)]:
        items = getattr(instance, name)
        if not isinstance(items, tuple):
            error('INVALID_SCHEMA', name, 'Immutable tuple required')
            continue
        for item in items:
            if not isinstance(item, kind):
                error('INVALID_SCHEMA', name, f'{kind.__name__} required')
                continue
            for f in fields(item):
                v = getattr(item, f.name)
                if f.name == 'id' or f.name.endswith('_id') or f.name == 'mode':
                    if v is None and f.name in ('worker_id', 'robot_id'):
                        continue
                    if not isinstance(v, str) or not v.strip():
                        error('INVALID_ID', f'{name}.{f.name}', 'Nonempty string required')
                elif f.name not in ('duration', 'capacity', 'release_time') and not _ids(v):
                    error('INVALID_ID_LIST', f'{name}.{f.name}', 'Tuple of nonempty string IDs/tags required')
    if not _ids(instance.object_ids) or not isinstance(instance.collaboration_pairs, tuple):
        error('INVALID_SCHEMA', 'groups/pairs', 'Immutable ID tuples required')
    elif any(not _ids(p) or len(p) != 2 for p in instance.collaboration_pairs):
        error('INVALID_COLLABORATION_PAIR', 'collaboration_pairs', 'Pairs of string IDs required', 'M04')
    if issues:
        return ValidationResult(tuple(issues))
    all_ids = set()
    collections = [instance.factories, instance.workers, instance.robots, instance.stations,
                   instance.orders, instance.tasks, instance.stages, instance.alternatives]
    for items in collections:
        for item in items:
            if not isinstance(item.id, str) or not item.id.strip():
                error('INVALID_ID', 'id', 'Nonempty string ID required')
            elif item.id in all_ids:
                error('DUPLICATE_ID', item.id, 'IDs must be globally unique', 'M02', 'M15')
            all_ids.add(item.id)
    def sequence(value, loc):
        if not _ids(value) or len(set(value)) != len(value):
            error('INVALID_ID_LIST', loc, 'Unique string IDs in a tuple required')
    if instance.schema_version != SCHEMA_VERSION:
        error('INVALID_SCHEMA_VERSION', 'schema_version', 'Unsupported version')
    if not isinstance(instance.id, str) or not instance.id.strip() or not isinstance(instance.time_unit, str) or not instance.time_unit.strip():
        error('INVALID_SCHEMA', 'instance', 'Instance ID and time unit required')
    try:
        if not isinstance(instance.generation_config, dict):
            raise ValueError('generation_config must be an object')
    except (ValueError, TypeError):
        error('INVALID_GENERATION_CONFIG', 'generation_config', 'JSON object required')
    sequence(instance.object_ids, 'object_ids')
    if set(instance.object_ids) & all_ids:
        error('DUPLICATE_ID', 'object_ids', 'Conflict group IDs must not collide with entity IDs', 'M14')
    if not _integer(instance.time_upper_bound, 1):
        error('INVALID_TIME_BOUND', 'time_upper_bound', 'Positive integer required', 'M07')
    if not instance.factories or not instance.orders or not instance.stages:
        error('EMPTY_INSTANCE', 'instance', 'Factories, orders and stages must be nonempty')
    factories = {f.id: f for f in instance.factories}
    resources = [(instance.workers, 'worker_ids'), (instance.robots, 'robot_ids'), (instance.stations, 'station_ids')]
    stations = {k.id: k for k in instance.stations}
    for items, attr in resources:
        for f in instance.factories:
            ids = getattr(f, attr)
            sequence(ids, f'{f.id}.{attr}')
            if set(ids) != {r.id for r in items if r.factory_id == f.id}:
                error('RESOURCE_MEMBERSHIP_MISMATCH', f.id, attr, 'M15')
        for r in items:
            if r.factory_id not in factories:
                error('UNKNOWN_FACTORY', r.id, str(r.factory_id), 'M15')
            sequence(r.capability_tags, f'{r.id}.capability_tags')
            if isinstance(r, Station):
                if type(r.capacity) is not int or r.capacity != 1:
                    error('INVALID_CAPACITY', r.id, 'First-version station capacity is exactly 1', 'M11')
            else:
                sequence(r.eligible_station_ids, f'{r.id}.eligible_station_ids')
                for k in r.eligible_station_ids:
                    if k not in stations or stations[k].factory_id != r.factory_id:
                        error('INVALID_REACHABILITY', r.id, str(k), 'M04', 'M15')
    workers = {h.id: h for h in instance.workers}
    robots = {r.id: r for r in instance.robots}
    pairs = set()
    for p in instance.collaboration_pairs:
        if not isinstance(p, tuple) or len(p) != 2 or p[0] not in workers or p[1] not in robots:
            error('INVALID_COLLABORATION_PAIR', 'collaboration_pairs', str(p), 'M04')
        elif workers[p[0]].factory_id != robots[p[1]].factory_id:
            error('CROSS_FACTORY_RESOURCE', 'collaboration_pairs', str(p), 'M15')
        if p in pairs:
            error('DUPLICATE_PAIR', 'collaboration_pairs', str(p), 'M04')
        pairs.add(p)
    orders = {o.id: o for o in instance.orders}
    tasks = {t.id: t for t in instance.tasks}
    stages = {s.id: s for s in instance.stages}
    for o in instance.orders:
        sequence(o.task_ids, f'{o.id}.task_ids')
        if not o.task_ids or set(o.task_ids) != {t.id for t in instance.tasks if t.order_id == o.id}:
            error('ORDER_TASK_MISMATCH', o.id, 'Order must list exactly its tasks', 'M02')
        if not _integer(o.release_time) or (_integer(instance.time_upper_bound, 1) and o.release_time > instance.time_upper_bound):
            error('INVALID_RELEASE_TIME', o.id, 'Integer release must lie in [0,TUB]', 'M07')
    for t in instance.tasks:
        sequence(t.stage_ids, f'{t.id}.stage_ids')
        if t.order_id not in orders or not t.stage_ids or set(t.stage_ids) != {s.id for s in instance.stages if s.task_id == t.id}:
            error('TASK_STAGE_MISMATCH', t.id, 'Task must belong to an order and list exactly its stages', 'M02')
    for s in instance.stages:
        for name in ('predecessors', 'object_ids', 'allowed_modes', 'required_worker_tags', 'required_robot_tags', 'required_station_tags'):
            sequence(getattr(s, name), f'{s.id}.{name}')
        if s.order_id not in orders or s.task_id not in tasks or tasks[s.task_id].order_id != s.order_id:
            error('STAGE_PARENT_MISMATCH', s.id, 'Stage order and task must agree', 'M02')
        if not s.allowed_modes or not set(s.allowed_modes) <= {'H', 'R', 'HR'}:
            error('INVALID_MODE', s.id, 'Use canonical H/R/HR; expand H/R on input', 'M04')
        if not set(s.object_ids) <= set(instance.object_ids):
            error('UNKNOWN_CONFLICT_GROUP', s.id, str(s.object_ids), 'M14')
    # Shape errors are diagnosed before functions use references or set membership.
    if issues:
        return ValidationResult(tuple(issues))
    dag = validate_dag(instance)
    issues.extend(dag.issues)
    valid_alts, combinations = [], set()
    for q in instance.alternatives:
        errors = alternative_issues(instance, q)
        issues.extend(errors)
        if not errors:
            valid_alts.append(q)
            key = (q.stage_id, q.factory_id, q.station_id, q.mode, q.worker_id, q.robot_id)
            if key in combinations:
                error('DUPLICATE_COMBINATION', q.id, 'One deterministic duration per resource combination', 'M02', 'M05')
            combinations.add(key)
    for s in instance.stages:
        if not any(q.stage_id == s.id for q in valid_alts):
            error('EMPTY_ALTERNATIVES', s.id, 'No legal candidate', 'M02', 'M04')
        elif orders[s.order_id].release_time + min(q.duration for q in valid_alts if q.stage_id == s.id) > instance.time_upper_bound:
            error('TIME_BOUND_INFEASIBLE', s.id, 'Even the shortest candidate cannot fit after release', 'M07')
    for order, fs in _factory_intersection(instance, tuple(valid_alts)).items():
        if not fs:
            error('NO_COMMON_FACTORY', order, 'Stages have no common feasible factory', 'M03')
    return ValidationResult(tuple(issues), dag.topological_order)


def generate_instance(config: dict[str, Any], seed: int) -> Instance:
    """Generate a complete, static feasible-domain instance; never repair bad input.

    Config keys are documented in README. Each factory has its own counts and
    duration multiplier. No global random state is touched.
    """
    from .alternatives import eligible_combinations
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    config = json.loads(json.dumps(config, allow_nan=False))  # independent snapshot
    defaults = dict(orders=2, stages_per_order=6, mode_weights={'H': 1, 'R': 1, 'H/R': 1, 'H&R': 1},
                    edge_probability=0.2, qualification_probability=0.7, conflict_probability=0.3,
                    duration_range=[1, 20], release_time=0, time_unit='tick', topology='fork_join')
    unknown = set(config) - set(defaults) - {'factories'}
    if unknown:
        raise ValueError(f'Unknown generator options: {sorted(unknown)}')
    cfg = defaults | config
    profiles = cfg.get('factories')
    if not isinstance(profiles, list) or not profiles:
        raise ValueError('factories must be a nonempty list of per-factory profiles')
    for n in ('orders', 'stages_per_order'):
        if not _integer(cfg[n], 1):
            raise ValueError(f'{n} must be a positive integer')
    if not _integer(cfg['release_time']) or not isinstance(cfg['time_unit'], str) or not cfg['time_unit'].strip():
        raise ValueError('Invalid release_time/time_unit')
    for n in ('edge_probability', 'qualification_probability', 'conflict_probability'):
        if type(cfg[n]) not in (int, float) or not 0 <= cfg[n] <= 1:
            raise ValueError(f'{n} must lie in [0,1]')
    durations = cfg['duration_range']
    if not isinstance(durations, list) or len(durations) != 2 or not all(_integer(x, 1) for x in durations) or durations[0] > durations[1]:
        raise ValueError('duration_range must be [positive_min, positive_max]')
    if cfg['topology'] not in ('fork_join', 'random', 'chain'):
        raise ValueError('Unknown topology')
    weights = cfg['mode_weights']
    modes = ('H', 'R', 'H/R', 'H&R')
    if not isinstance(weights, dict) or set(weights) - set(modes) or not weights or any(type(x) not in (int, float) or not 0 <= x < float('inf') for x in weights.values()) or not math.isfinite(sum(weights.values())) or sum(weights.values()) <= 0:
        raise ValueError('Nonnegative finite mode weights with positive sum required')
    rng = random.Random(seed)
    factories, workers, robots, stations, pairs = [], [], [], [], []
    multipliers = {}
    for fi, supplied in enumerate(profiles):
        if not isinstance(supplied, dict):
            raise ValueError('Each factory profile must be an object')
        profile = dict(workers=1, robots=1, stations=1, duration_multiplier=1) | supplied
        if set(profile) - {'workers', 'robots', 'stations', 'duration_multiplier'}:
            raise ValueError('Unknown factory profile option')
        if not all(_integer(profile[k]) for k in ('workers', 'robots', 'stations')) or not _integer(profile['duration_multiplier'], 1):
            raise ValueError('Resource counts must be nonnegative integers; multiplier positive integer')
        f = f'F{fi+1}'
        hs = tuple(f'{f}.H{i+1}' for i in range(profile['workers']))
        rs = tuple(f'{f}.R{i+1}' for i in range(profile['robots']))
        ks = tuple(f'{f}.K{i+1}' for i in range(profile['stations']))
        factories.append(Factory(f, hs, rs, ks))
        multipliers[f] = profile['duration_multiplier']
        stations.extend(Station(k, f, ('assembly', 'precision') if i == 0 else ('assembly',)) for i, k in enumerate(ks))
        for kind, ids, target in ((Worker, hs, workers), (Robot, rs, robots)):
            for i, rid in enumerate(ids):
                reachable = ks if i == 0 else tuple(k for k in ks if rng.random() < cfg['qualification_probability'])
                target.append(kind(rid, f, ('assembly', 'precision') if i % 2 == 0 else ('assembly',), reachable))
        pairs.extend((h, r) for hi, h in enumerate(hs) for ri, r in enumerate(rs)
                     if (hi == 0 and ri == 0) or rng.random() < cfg['qualification_probability'])
    total = cfg['orders'] * cfg['stages_per_order']
    quota = {m: total * weights.get(m, 0) / sum(weights.values()) for m in modes}
    counts = {m: int(quota[m]) for m in modes}
    for m in sorted(modes, key=lambda m: (-(quota[m] - counts[m]), modes.index(m)))[:total-sum(counts.values())]:
        counts[m] += 1
    sampled_modes = [m for m in modes for _ in range(counts[m])]
    rng.shuffle(sampled_modes)
    orders, tasks, stages, groups = [], [], [], []
    for oi in range(cfg['orders']):
        oid = f'O{oi+1}'
        tids = (f'{oid}.T1', f'{oid}.T2') if cfg['stages_per_order'] >= 4 else (f'{oid}.T1',)
        ids = tuple(f'{oid}.V{i+1}' for i in range(cfg['stages_per_order']))
        orders.append(Order(oid, tids, cfg['release_time']))
        memberships = {t: [] for t in tids}
        group = f'G{oi+1}'
        groups.append(group)
        for si, sid in enumerate(ids):
            if cfg['topology'] == 'chain':
                pred = ids[si-1:si] if si else ()
            elif cfg['topology'] == 'fork_join' and len(ids) >= 5:
                pred = () if si < 2 else ((ids[0],) if si in (2, 3) else (ids[1:4] if si == 4 else (ids[si-1],)))
            elif cfg['topology'] == 'fork_join' and len(ids) == 4:
                pred = () if si < 2 else (ids[:2] if si == 2 else (ids[si-1],))
            else:
                pred = tuple(p for p in ids[:si] if rng.random() < cfg['edge_probability'])
            tid = tids[1] if len(tids) > 1 and si == 1 else tids[0]
            memberships[tid].append(sid)
            requirement = ('assembly', 'precision') if rng.random() < 0.3 else ('assembly',)
            stages.append(Stage(sid, oid, tid, pred, expand_modes((sampled_modes[len(stages)],)),
                                (group,) if rng.random() < cfg['conflict_probability'] else (),
                                requirement, requirement, requirement))
        tasks.extend(Task(t, oid, tuple(memberships[t])) for t in tids)
    metadata = dict(config=cfg, seed=seed, generator_version=GENERATOR_VERSION,
                    random_algorithm='python.random.Random/MT19937', mode_counts=counts,
                    rules='forward edges; fork_join n>=5: roots 1/2, fork 1->3/4, join 2/3/4->5; n=4: roots 1/2 join at 3; anchor H1/R1 reach all stations; precision requirement probability 0.3; no input repair')
    instance = Instance('generated', tuple(factories), tuple(workers), tuple(robots), tuple(stations),
                        tuple(orders), tuple(tasks), tuple(stages), (), tuple(groups), tuple(pairs),
                        1, cfg['time_unit'], generation_config_json=json.dumps(metadata, sort_keys=True))
    alternatives = []
    for s in stages:
        for f, k, mode, h, r in eligible_combinations(instance, s):
            alternatives.append(Alternative(f'Q{len(alternatives)+1}', s.id, f, k, mode, h, r,
                                            rng.randint(*durations) * multipliers[f]))
    from dataclasses import replace
    horizon = cfg['release_time'] + sum(max((q.duration for q in alternatives if q.stage_id == s.id), default=0) for s in stages)
    instance = replace(instance, alternatives=tuple(alternatives), time_upper_bound=max(1, horizon))
    validate_instance(instance).raise_if_invalid()
    return instance
