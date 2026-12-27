"""Offline audit only. Restore the three archives first. No solver or training."""
import csv
import sys
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from flex_remaining.run import (FIRST, PREV, OUT, PRIOR, PIN, METHODS, SEEDS, ROOT, read, sha,
     digest, require, run_key, write, verify_receipt, verify_row, load_record, checked_record, check, bootstrap)


def table(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def audit():
    bootstrap()
    require(HERE==OUT,'Run from original repo layout')
    v=read(HERE/'VERIFIED.json')
    meta=read(HERE/'execution.json')
    require(v['legal']==96 and v['common_records']==240 and v['case_count']==20,'Incomplete')
    require(sha(HERE/'execution.json')==v['execution_sha256']==digest(meta),'execution')
    require(meta['protocol']==PIN and meta['runner_sha256']==sha(ROOT/'flex_remaining/run.py'),'runner')
    require(all(sha(ROOT/'flex_fast'/f)==h for f,h in meta['fast_source'].items()),'adapter')
    require(sha(PREV/'execution.json')==meta['adapter_receipt'],'prior execution')
    for file,h in v['aggregate'].items():
        require(sha(HERE/file)==h,file)
    runs=table(HERE/'BP01_BP20_runs.csv')
    panel={(r['case'],r['algorithm'],r['independent_run']):r for r in runs}
    require(len(panel)==len(runs)==240,'Duplicate results')
    groups={}
    by_method={}
    inventory=[]
    for folder,n in [(FIRST,135),(PREV,36),(HERE,96)]:
        ident=verify_receipt(folder,n,PRIOR.get(folder,v['completion_sha256']))
        if folder==HERE:
            require(PIN==digest(ident),'protocol')
        for model in ident['models']:
            if model['algorithm'] in METHODS:
                require(sha(ROOT/model['path'])==model['sha256'],model['path'])
        for c in ident['cases']:
            require(sha(ROOT/c['path'])==c['sha256'],c['path'])
        for job in ident['jobs']:
            m=job['method']
            if m not in METHODS: continue
            case=job['case']
            key=(case,m,str(job['seed'] or ''))
            row=panel.pop(key)
            path=folder/'cases'/(run_key(job)+'.json.gz')
            if folder==HERE:
                verify_row(path,job,ident,meta)
                progress=read(folder/'progress'/(run_key(job)+'.json'))
                require(progress['status']=='verified' and progress['sha256']==sha(path),'progress')
                r=load_record(path)
            else:
                r=checked_record(load_record(path),job,ident,check)
            require(row['source']==folder.name and row['feasible']=='True' and
                    r['Cmax']==int(row['Cmax']) and r['seconds']==float(row['seconds']),str(key))
            groups.setdefault((case,m),{})[job['seed']]=r['Cmax']
            inventory.append(dict(source=folder.name,path=path.relative_to(folder).as_posix(),
                                  sha256=sha(path),Cmax=r['Cmax'],legal=True))
            if len(inventory)%20==0: print('Checked',len(inventory),flush=True)
    require(not panel and len(inventory)==240 and len(groups)==140,'Panel incomplete')
    cases=table(HERE/'BP01_BP20_per_case.csv')
    require([r['case'] for r in cases]==[f'BP{i:02d}' for i in range(1,21)],'Cases')
    for row in cases:
        for m in METHODS:
            sample=groups[row['case'],m]
            require(set(sample)==({None} if m.startswith('CDR') else set(SEEDS)),m)
            x=statistics.mean(sample.values())
            require(float(row[m])==x,m)
            by_method.setdefault(m,[]).append(x)
    summary=table(HERE/'BP01_BP20_comparison.csv')
    require(len(summary)==7 and {r['algorithm'] for r in summary}==set(METHODS),'Summary')
    for r in summary:
        m=r['algorithm']
        values=by_method[m]
        require([float(r[k]) for k in ('mean_Cmax','std_case_Cmax','min_case_Cmax','max_case_Cmax')]==
                [statistics.mean(values),statistics.pstdev(values),min(values),max(values)],m)
        require(int(r['cases'])==20 and int(r['runs'])==(20 if m.startswith('CDR') else 40),m)
    write(HERE/'panel_audit.json',dict(legal=240,unique_cases=20,new=96,methods=METHODS,
         inventory=inventory,verified_receipt_sha256=sha(HERE/'VERIFIED.json')),immutable=True)
    print('Verified 240/240 including 96 new schedules, all aggregations and seeds')


if __name__=='__main__':
    audit()
