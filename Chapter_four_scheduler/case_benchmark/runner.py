"""Resumable future execution. No algorithm is called on import."""
from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path
import statistics
import time
import traceback

from .protocol import ROOT, config, digest, inside, jobs, prepare, read, require_ready, run_key, sha, write


def checked_record(obj, job, identity, checker):
    case = next(c for c in identity['cases'] if c['id'] == job['case'])
    if (obj['job'] != job or obj['protocol_sha256'] != digest(identity) or
            obj['instance_sha256'] != case['sha256'] or obj.get('status') != 'success'):
        raise ValueError('Result identity mismatch')
    actual = checker(case, obj['result'])
    if actual != obj['Cmax'] or not obj['seconds'] >= 0:
        raise ValueError('Result metric mismatch')
    return obj


def check(case, result):
    from model import load_instance
    from formal_benchmark.unified import check_result, check_prefixes
    inst = load_instance(inside(ROOT, case['path']))
    if sha(inside(ROOT, case['path'])) != case['sha256']:
        raise ValueError('Case changed')
    if 'prefixes' in result:
        check_prefixes(inst, result)
    return check_result(inst, result)


def load_record(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def evaluate(out, methods=None, case_ids=None):
    from .runtime import bootstrap, load_pair, solve
    report = prepare(methods, case_ids)
    require_ready(report)  # All selected methods checked before any scheduling.
    bootstrap()
    import torch
    from model import load_instance
    from upper.io import seed_everything
    identity = report['identity']
    out = Path(out).resolve()
    if out.is_relative_to(ROOT / 'docs/FlexHRCA_case_data'):
        raise ValueError('Output must not overlap source cases')
    write(out / 'protocol.json', identity, immutable=True)
    if (out / 'COMPLETED.json').exists():
        return summarize(out)
    pairs = {}
    # Strictly load every selected model before the first actual case.
    for row in identity['models']:
        key = (row['algorithm'], row['seed'])
        if key not in pairs:
            pairs[key] = load_pair(*key, identity)
    cases = {c['id']: c for c in identity['cases']}
    for job in identity['jobs']:
        path = out / 'cases' / (run_key(job) + '.json.gz')
        if path.exists():
            checked_record(load_record(path), job, identity, check)
            continue
        case = cases[job['case']]
        # Verify pins again on resume and before solving.
        if sha(inside(ROOT, case['path'])) != case['sha256']:
            raise ValueError('Case changed after preflight')
        inst = load_instance(inside(ROOT, case['path']))
        seed_everything(0 if job['seed'] is None else job['seed'])
        start = time.perf_counter()
        try:
            with torch.no_grad():
                result, details = solve(inst, job['method'], job['seed'], identity,
                                        pairs.get((job['method'], job['seed'])))
            seconds = time.perf_counter() - start
            obj = dict(job=job, protocol_sha256=digest(identity), instance_sha256=case['sha256'],
                       status='success', Cmax=result['Cmax'], seconds=seconds,
                       result=result, details=details)
            checked_record(obj, job, identity, check)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.pending')
            with gzip.open(tmp, 'wt', encoding='utf-8') as stream:
                json.dump(obj, stream, ensure_ascii=False, allow_nan=False)
            # Never silently overwrite a result created by another process.
            with path.open('xb') as stream:
                stream.write(tmp.read_bytes())
            tmp.unlink()
            print(job, 'Cmax=', obj['Cmax'], flush=True)
        except Exception:
            write(out / 'errors' / (run_key(job) + '.json'),
                  dict(job=job, protocol_sha256=digest(identity), trace=traceback.format_exc()))
            raise  # No fallback, silent skip, or fake feasibility.
    if prepare(methods, case_ids)['identity'] != identity:
        raise ValueError('Inputs changed during evaluation')
    return summarize(out)


def csv_text(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8-sig')


def summarize(out):
    from .runtime import bootstrap
    bootstrap()
    out = Path(out).resolve()
    identity = read(out / 'protocol.json')
    current = prepare(identity['methods'], [c['id'] for c in identity['cases']])
    require_ready(current)
    if current['identity'] != identity:
        raise ValueError('Cannot summarize results under changed inputs/environment')
    rows, files = [], []
    expected_paths = {out / 'cases' / (run_key(j) + '.json.gz') for j in identity['jobs']}
    if set((out / 'cases').rglob('*.json.gz')) != expected_paths:
        raise ValueError('Missing or extra result records; refusing complete summary')
    for job in identity['jobs']:
        path = out / 'cases' / (run_key(job) + '.json.gz')
        obj = checked_record(load_record(path), job, identity, check)
        rows.append(dict(algorithm=job['method'], case=job['case'], independent_run=job['seed'],
                         Cmax=obj['Cmax'], seconds=obj['seconds'], feasible=True))
        files.append(dict(path=path.relative_to(out).as_posix(), sha256=sha(path)))
    per_case = []
    for method in identity['methods']:
        for case in identity['cases']:
            group = [r for r in rows if r['algorithm'] == method and r['case'] == case['id']]
            per_case.append(dict(algorithm=method, case=case['id'], runs=len(group),
                                 mean_Cmax=statistics.mean(r['Cmax'] for r in group),
                                 min_Cmax=min(r['Cmax'] for r in group),
                                 max_Cmax=max(r['Cmax'] for r in group),
                                 mean_seconds=statistics.mean(r['seconds'] for r in group)))
    summary = []
    for method in identity['methods']:
        group = [r for r in per_case if r['algorithm'] == method]
        summary.append(dict(algorithm=method, cases=len(group),
                            mean_Cmax=statistics.mean(r['mean_Cmax'] for r in group),
                            mean_seconds=statistics.mean(r['mean_seconds'] for r in group)))
    for name, data in [('per_run.csv', rows), ('per_case.csv', per_case), ('comparison.csv', summary)]:
        path = out / name
        content = csv_text(data)
        if path.exists() and path.read_bytes() != content:
            raise ValueError('Frozen summary differs')
        if not path.exists():
            path.write_bytes(content)
        files.append(dict(path=name, sha256=sha(path)))
    complete = dict(protocol_sha256=digest(identity), records=len(rows), legal=len(rows),
                    all_nine_methods=set(identity['methods']) == set(config()['methods']), files=files)
    write(out / 'COMPLETED.json', complete, immutable=True)
    return complete
