"""Standard-library-only preflight, input pins, and experiment identity."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
CONFIG = ROOT / 'configs/flexhrca_comparison_v1.json'
DEPENDENCIES = ('torch', 'numpy', 'scipy', 'gymnasium', 'sensai-utils', 'deepdiff',
                'h5py', 'numba', 'overrides', 'pandas', 'pettingzoo', 'tensorboard',
                'tqdm', 'virtualenv')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2,
                       allow_nan=False) + '\n').encode('utf-8')


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def write(path, value, *, immutable=False):
    path = Path(path)
    data = encoded(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable:
        try:
            with path.open('xb') as stream:
                stream.write(data)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f'Frozen artifact differs: {path}')
    else:
        tmp = path.with_suffix(path.suffix + '.part')
        tmp.write_bytes(data)
        tmp.replace(path)


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Path escapes project: ' + str(relative))
    return path


def config():
    cfg = read(CONFIG)
    if cfg['version'] != 'flexhrca-bp20-nine-interfaces-v1':
        raise ValueError('Wrong interface version')
    for relative, expected in cfg['source_pins'].items():
        if sha(inside(REPO, relative)) != expected:
            raise ValueError('Original source/configuration changed: ' + relative)
    return cfg


def bank(cfg):
    # Static Instance validation only: no engine/environment/network imports.
    from model import load_instance, validate_instance
    folder = inside(ROOT, cfg['case_root'])
    manifest = folder / 'adapted_cases_manifest.csv'
    if sha(manifest) != cfg['manifest_sha256']:
        raise ValueError('BP20 manifest changed')
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ids = [f'BP{i:02d}' for i in range(1, 21)]
    if [r['case_id'] for r in rows] != ids:
        raise ValueError('Expected exact ordered BP01--BP20 bank')
    if sorted(p.stem for p in (folder / 'adapted_cases').glob('BP*.json')) != ids:
        raise ValueError('Missing or extra BP case')
    result = []
    for row in rows:
        path = folder / 'adapted_cases' / (row['case_id'] + '.json')
        if sha(path) != row['sha256']:
            raise ValueError('Case hash changed: ' + row['case_id'])
        inst = load_instance(path)
        validate_instance(inst).raise_if_invalid()
        expected = dict(orders=len(inst.orders), stages=len(inst.stages),
                        factories=len(inst.factories), workers=len(inst.workers),
                        robots=len(inst.robots), stations=len(inst.stations),
                        alternatives=len(inst.alternatives))
        if inst.id != row['case_id'] or any(int(row[k]) != v for k, v in expected.items()):
            raise ValueError('Case manifest dimensions disagree')
        counts = Counter(q.factory_id for q in inst.alternatives)
        capacities = {f.id: counts[f.id] + 1 for f in inst.factories}
        result.append(dict(id=inst.id, path=path.relative_to(ROOT).as_posix(),
                           sha256=row['sha256'], **expected, factory_candidates=capacities,
                           required_capacity=max(capacities.values())))
    return result


def jobs(cfg, cases, methods):
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(cfg['methods']):
        raise ValueError('Choose unique supported methods explicitly')
    return [dict(method=a, case=r['id'], seed=s)
            for a in methods for r in cases
            for s in ([None] if a.startswith('CDR') else cfg['seeds'])]


def model_rows(cfg, methods):
    rows = []
    for row in cfg['models']:
        if row['algorithm'] in methods:
            rows.append(dict(row))
    if 'F11-B' in methods:
        rows.extend(dict(r, algorithm='F11-B') for r in cfg['f4models'])
    expected = {(a, s, layer) for a in methods if a in ('F11-B', 'DQN', 'D3QN', 'PPO-IPPO')
                for s in cfg['seeds'] for layer in ('upper', 'lower')}
    actual = {(r['algorithm'], r['seed'], r['layer']) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError('Missing, duplicated, or wrong selected model references')
    return rows, []


def dependencies():
    result = {}
    for name in DEPENDENCIES:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def prepare(methods=None, case_ids=None):
    cfg = config()
    cases = bank(cfg)
    # Retain the original bank-wide Q padding capacity: changing the subset
    # must not change model input/action container semantics.
    needed = max(r['required_capacity'] for r in cases)
    if case_ids is not None:
        if not case_ids or len(case_ids) != len(set(case_ids)) or set(case_ids) - {r['id'] for r in cases}:
            raise ValueError('Choose unique case IDs from the frozen BP01--BP20 bank')
        chosen = set(case_ids)
        cases = [r for r in cases if r['id'] in chosen]
    methods = cfg['methods'] if methods is None else methods
    work = jobs(cfg, cases, methods)
    models, blockers = model_rows(cfg, methods)
    for row in models:
        path = inside(ROOT, row['path'])
        if not path.is_file():
            blockers.append('Missing selected checkpoint: ' + row['path'])
        elif sha(path) != row['sha256']:
            blockers.append('Selected checkpoint hash mismatch: ' + row['path'])
    versions = dependencies()
    blockers.extend('Missing dependency: ' + k for k, v in versions.items() if v is None)
    pins = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    identity = dict(version=cfg['version'], configuration_sha256=sha(CONFIG),
                    source_commit=cfg['source_commit'], interface_sources=pins,
                    cases=cases, methods=methods, jobs=work, models=models,
                    dependencies=versions, python=sys.version.split()[0],
                    q_runtime_capacity=max(cfg['q_min_capacity'], needed))
    return dict(identity=identity, protocol_sha256=digest(identity), ready=not blockers,
                blockers=blockers, expected_records=len(work), static_cases=len(cases),
                formal_scheduling_executed=False, training_executed=False)


def require_ready(report):
    if not report['ready']:
        raise RuntimeError('Preflight blocked:\n' + '\n'.join(report['blockers']))


def run_key(job):
    return f"{job['method'].replace(' ', '_')}/{job['case']}/{job['seed'] if job['seed'] is not None else 'deterministic'}"
