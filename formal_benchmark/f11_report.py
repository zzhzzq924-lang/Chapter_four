"""Read-only replay of validation checks; never invokes an actor."""
import csv
import io
import json
from statistics import mean, pstdev

from formal_benchmark.run_f11_enhancement import (
    ROOT, OUT, PROTOCOL, SEVEN, read, publish, dump, restore, test_data,
    check_result, integrity, sha256,
)
from formal_benchmark.f11_schedule_cache import pairs


def write_csv(name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    target = io.StringIO(newline='')
    w = csv.DictWriter(target, fieldnames=keys)
    w.writeheader()
    for row in rows:
        w.writerow({k: json.dumps(v, ensure_ascii=False, separators=(',', ':'))
                    if isinstance(v, (list, tuple, dict)) else v for k, v in row.items()})
    publish(OUT/(name+'.csv'), target.getvalue().encode('utf-8-sig'))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def audit_stage(stage, data, initial, final, cfg):
    is_a = stage == 'A'
    budget = cfg['lookahead' if is_a else 'reallocation']
    max_plans = budget['max_complete_plans' if is_a else 'max_complete_candidates']
    require(data['calls'] == len(data['ledger']) <= budget['max_nonempty_factory_calls'],
            'Factory accounting')
    require(data['plans'] == len(data['candidates']) <= max_plans, 'Plan accounting')
    cost, alloc = initial['Cmax'], pairs(initial)
    if is_a:
        for row in data['trace']:
            require(row['before'] == cost, 'Incumbent drift')
            if row['status'] == 'incomplete':
                continue
            require((row['status']=='improved') == (row['Cmax'] < cost), 'A strict tie rule')
            if row['status']=='improved':
                cost, alloc = row['Cmax'], tuple(map(tuple,row['allocation']))
    else:
        rows = [x for x in data['trace'] if x['status'] != 'incomplete']
        require(len(rows)==data['plans'], 'Correction count')
        for row, plan in zip(rows,data['candidates']):
            require(tuple(map(tuple,row['allocation']))==pairs(plan) and row['Cmax']==plan['Cmax'],
                    'Proposal differs from replay')
        for n in sorted({r['round'] for r in rows}):
            group = [r for r in rows if r['round']==n]
            require(n <= budget['max_rounds'] and all(r['before']==cost for r in group),
                    'Correction round')
            winner = min(group,key=lambda r:r['Cmax'])
            picked = [r for r in group if r['status']=='accepted']
            require(picked==([winner] if winner['Cmax']<cost else []), 'Best improvement')
            if picked:
                cost, alloc = winner['Cmax'], tuple(map(tuple,winner['allocation']))
    require((cost,alloc)==(final['Cmax'],pairs(final)), 'Terminal assignment drift')


def summarize(cfg, rows):
    avg = []
    comparison = []
    for iid in sorted({r['instance'] for r in rows}):
        avg.append(dict(instance=iid, **{v:mean(r['Cmax'] for r in rows if
                    r['instance']==iid and r['variant']==v) for v in cfg['variants']}))
    for variant in cfg['variants']:
        group = [r for r in rows if r['variant']==variant]
        costs = [r['Cmax'] for r in group]
        base = [r['F4'] for r in group]
        comparison.append(dict(variant=variant,n=len(group),mean=mean(costs),std=pstdev(costs),
            minimum=min(costs),maximum=max(costs),valid=len(group),
            improvement_pct=100*(1-sum(costs)/sum(base)),
            wins=sum(c<b for c,b in zip(costs,base)), ties=sum(c==b for c,b in zip(costs,base)),
            losses=sum(c>b for c,b in zip(costs,base)),
            mean_seconds=mean(r['seconds'] for r in group),
            **{f'seed_{s}':mean(r['Cmax'] for r in group if r['seed']==s) for s in cfg['seeds']}))
    return avg, comparison


def collect():
    protocol = read(PROTOCOL)
    cfg = protocol['config']
    rows, feedback, candidates, budget, times, look, moves = [], [], [], [], [], [], []
    jobs = [(f'f9_test_{i:02d}',s) for i in sorted(cfg['order']) for s in cfg['seeds']]
    require(len(set(jobs))==len(jobs)==24,'Missing cases')
    for iid,seed in jobs:
        case = restore(iid,seed)
        inst = test_data(iid)
        tag = dict(instance=iid,seed=seed)
        results, native, stages = case['results'], case['native'], case['stages']
        ref = results['F4']
        require(read(SEVEN/f'cases/PPO-MAPPO/{seed}/{iid}.json')['Cmax']==ref['Cmax'], 'F4')
        def verify(r, path, stage):
            c = check_result(inst,r)
            for f, run in r['factory_runs'].items():
                feedback.append(dict(**tag, path=path,stage=stage,factory=f,
                    factory_Cmax=run['Cmax'],global_Cmax=c,bottleneck=run['Cmax']==c,
                    work=sum(o['end']-o['start'] for o in run['records']),
                    orders=[o for o,g in pairs(r) if g==f]))
            if path.startswith('results/'):
                return
            candidates.append(dict(**tag,path=path,stage=stage,Cmax=c,assignment=pairs(r),valid=True))

        for j,r in enumerate(native['plans']):
            verify(r,f'native/plans/{j}','native')
        for stage, d in stages.items():
            if 'reused' in d:
                require(stage=='AB' and d['reused']=='B' and
                        results['F11-A']['schedule']==ref['schedule'] and
                        results['F11-AB']==results['F11-B'], 'Unsafe reuse')
                continue
            initial = results['F11-A'] if stage=='AB' else ref
            audit_stage(stage,d,initial,results['F11-'+stage],cfg)
            for j,r in enumerate(d['candidates']):
                verify(r,f'stages/{stage}/candidates/{j}',stage)
            trace = look if stage=='A' else moves
            trace.extend(dict(**tag,stage=stage,step=j,**row) for j,row in enumerate(d['trace']))
        for variant in cfg['variants']:
            r = results[variant]
            verify(r,'results/'+variant,variant)
            require(r['Cmax']<=ref['Cmax'], 'F4 floor')
            a = stages['A'] if variant in ('F11-A','F11-AB') else {}
            b_stage = {'F11-B':'B','F11-AB':stages['AB'].get('reused','AB')}.get(variant)
            b = stages.get(b_stage,{})
            key = dict(**tag,variant=variant)
            elapsed = native['seconds']+a.get('seconds',0)+b.get('seconds',0)
            times.append(dict(**key,native_s=native['seconds'],lookahead_s=a.get('seconds',0),
                              correction_s=b.get('seconds',0),total_s=elapsed,
                              shared_case_wall_s=case['wall']))
            counts = {}
            for k,d in [('A',a),('B',b)]:
                for field in ('plans','calls','hits','hit_rate','stop'):
                    counts[k+'_'+field] = d.get(field,'-' if field=='stop' else 0)
            budget.append(dict(**key,native_calls=native['calls'],native_full=len(native['plans']),
                               correction_source=b_stage,**counts))
            rows.append(dict(**key,F4=ref['Cmax'],Cmax=r['Cmax'],valid=True,seconds=elapsed,
                             assignment=pairs(r),**{k:r['metrics'][k] for k in ('W_HR','U_H','U_R')}))
    avg, comparison = summarize(cfg,rows)
    require(len(rows)==96 and len(avg)==12, 'Primary matrix')
    tables = dict(comparison=comparison,per_instance_seed=rows,per_instance_mean=avg,
                  factory_feedback=feedback,candidate_index=candidates,search_budget=budget,
                  timing=times,lookahead_decisions=look,reallocation_trace=moves)
    for name,table in tables.items():
        write_csv(name,table)
    print(json.dumps(comparison,indent=2),flush=True)
    return tables


def finalize():
    seal = OUT/'F11_COMPLETED.json'
    if seal.exists():
        for name, digest in read(seal)['files'].items():
            require(sha256(ROOT/name)==digest,name)
        print('Verified F11 seal')
        return
    tables = collect()
    require(integrity()==read(PROTOCOL),'Input SHA drift')
    from formal_benchmark.f11_analysis import report
    publish(OUT/'F11_中文实验分析报告.md',report(tables).encode())
    files = [p for p in OUT.rglob('*') if p.is_file()]
    files.extend(ROOT/p for p in ['formal_benchmark/f11_report.py',
                 'formal_benchmark/f11_analysis.py','tests/test_f11.py'])
    entries = {p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(files)}
    dump(seal,dict(valid_primary=96,verified_F4_replays=24,
                   new_complete_candidates=sum(r['stage']!='native' for r in tables['candidate_index']),
                   native_complete_trials=sum(r['stage']=='native' for r in tables['candidate_index']),
                   protocol_sha=sha256(PROTOCOL),input_hashes=len(read(PROTOCOL)['sha256']),
                   historical_F5='test_model_selection_csv_and_shared_protocol: Frozen F5 protocol differs',
                   files=entries))
