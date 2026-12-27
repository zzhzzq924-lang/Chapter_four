"""Independent 96-run batch. No writes to earlier batches or model files."""
import concurrent.futures as cf
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import csv
import datetime
import gzip
import json
import os
import statistics
import time
import traceback

from case_benchmark.protocol import ROOT, REPO, digest, prepare, read, require_ready, run_key, sha, write
from case_benchmark.runner import check, checked_record, csv_text, load_record, summarize
from case_benchmark.runtime import bootstrap, load_pair, solve
from flex_fast.run import require, now, source_hashes

OUT = ROOT/'reports/P4_C04_FLEXHRCA_SEVEN_BP13_BP20_FAST_V1'
FIRST = ROOT/'reports/P4_C04_FLEXHRCA_NINE_V3_BP01_BP09'
PREV = ROOT/'reports/P4_C04_FLEXHRCA_SEVEN_BP10_BP12_FAST_V1'
PRIOR = {FIRST:'07c26c1c470b047daf62596688c03a880ad36bc06bd455980aa53deb164fe742',
         PREV:'d6d9e4e69165d8bfeb91400715cb98d464e799b57392924fe992356cabe524ae'}
PIN = '787600e89e86ee4ba3873dc10f0817229a45f11a12afe4ad838baa6d3fe48d1a'
METHODS = ['CDR2','CDR3','F11-B','DQN','D3QN','GA','DE']
SEEDS = [20268411,20268413]
CASES = [f'BP{i:02}' for i in range(13,21)]
WORKERS = 3


def verify_receipt(folder, expected, pinned=None):
    if pinned:
        require(sha(folder/'COMPLETED.json') == pinned, 'Changed receipt '+folder.name)
    receipt = read(folder/'COMPLETED.json')
    identity = read(folder/'protocol.json')
    require(digest(identity)==receipt['protocol_sha256'], 'Protocol mismatch')
    require(receipt['legal']==receipt['records']==len(identity['jobs'])==expected, 'Incomplete batch')
    paths = {'cases/'+run_key(j)+'.json.gz' for j in identity['jobs']}
    paths.update(['comparison.csv','per_case.csv','per_run.csv'])
    require(paths=={f['path'] for f in receipt['files']}, 'Unexpected inventory')
    for row in receipt['files']:
        require(sha(folder/row['path'])==row['sha256'], row['path'])
    return identity


def protocol():
    pre = read(OUT/'preflight.json')
    require_ready(pre)
    fresh = prepare(METHODS, CASES)
    require_ready(fresh)
    ident = fresh['identity']
    require(digest(ident)==PIN and ident==pre['identity'] and fresh['expected_records']==96,'Unexpected protocol')
    for d,n in [(FIRST,135),(PREV,36)]:
        prior = verify_receipt(d,n,PRIOR[d])
        require(all(m in prior['models'] for m in ident['models']), 'Weights differ')
        for field in ['interface_sources','configuration_sha256','q_runtime_capacity','dependencies']:
            require(ident[field]==prior[field], 'Mismatch in '+field)
        for c in prior['cases']:
            require(sha(ROOT/c['path'])==c['sha256'],'Historical case changed')
    require(sha(PREV/'execution.json')=='25d6cdc4c85d0af9493801876e972c71d08a556df5b737d705ce1d1268f87d10','Adapter receipt')
    ref = read(PREV/'execution.json')
    require(ref['source_sha256']==source_hashes() and ref['parity_sha256']==sha(PREV/'parity.json')
            and ref['correction_config']==sha(REPO/'configs/f11_enhancement.json'), 'Fast adapter mismatch')
    meta = dict(protocol=PIN, workers=WORKERS, torch_threads=1, previous={d.name:h for d,h in PRIOR.items()},
                fast_source=source_hashes(), adapter_receipt=sha(PREV/'execution.json'),
                runner_sha256=sha(__file__), cases=CASES, methods=METHODS, seeds=SEEDS,
                timing='Concurrent wall seconds per solve, excluding model load, serialization and final recheck.',
                training=False, correction=read(REPO/'configs/f11_enhancement.json')['reallocation'])
    write(OUT/'protocol.json',ident,immutable=True)
    write(OUT/'execution.json',meta,immutable=True)
    return ident, meta


def verify_row(p, job, ident, meta):
    row=checked_record(load_record(p),job,ident,check)
    require(row['execution_sha256']==digest(meta), 'Wrong execution identity')
    d=row['details']
    if job['method']=='F11-B':
        fb=d['feedback']
        require(fb['plans']==len(fb['candidates'])<=32 and fb['calls']<=80
                and row['Cmax']<=d['initial_Cmax'], 'Correction budget')
        require(all(t['round']<=3 for t in fb['trace']), 'Round limit')
    elif job['method'] in ('GA','DE'):
        require(d['nit']==20 and len(d['history'])==d['nfev']==(505 if job['method']=='GA' else 504),
                'Search budget')
    return row['Cmax']


def worker(job):
    bootstrap()
    import torch
    from upper.io import seed_everything
    from model import load_instance
    from flex_fast.actor_env import inference_only
    ident,meta=read(OUT/'protocol.json'),read(OUT/'execution.json')
    require(digest(ident)==PIN and job in ident['jobs'] and meta['runner_sha256']==sha(__file__)
            and source_hashes()==meta['fast_source'],'Task identity')
    key=run_key(job)
    target=OUT/'cases'/(key+'.json.gz')
    status=OUT/'progress'/(key+'.json')
    pid=os.getpid()
    info=dict(job=job,pid=pid,started=now(),status='running')
    write(status,info)
    try:
        method,seed=job['method'],job['seed']
        case=next(c for c in ident['cases'] if c['id']==job['case'])
        require(sha(ROOT/case['path'])==case['sha256'],'Instance mismatch')
        inst=load_instance(ROOT/case['path'])
        pair=load_pair(method,seed,ident) if method in ('DQN','D3QN','F11-B') else None
        seed_everything(seed or 0)
        start=time.perf_counter()
        with torch.no_grad(), (inference_only() if method=='F11-B' else nullcontext()):
            result,details=solve(inst,method,seed,ident,pair)
        seconds=time.perf_counter()-start
        obj=dict(job=job,protocol_sha256=PIN,execution_sha256=digest(meta),instance_sha256=case['sha256'],
                 status='success',seconds=seconds,Cmax=result['Cmax'],result=result,details=details)
        target.parent.mkdir(exist_ok=True,parents=True)
        tmp=target.with_suffix(f'.{pid}.{time.time_ns()}.pending')
        with gzip.open(tmp,'xt',encoding='utf8') as stream:
            json.dump(obj,stream,ensure_ascii=False,allow_nan=False)
        cmax=verify_row(tmp,job,ident,meta)
        os.link(tmp,target)
        tmp.unlink()
        info.update(status='verified',finished=now(),Cmax=cmax,seconds=seconds,sha256=sha(target))
        write(status,info)
        return info
    except Exception:
        info.update(status='failed',finished=now(),trace=traceback.format_exc())
        write(status,info)
        write(OUT/'errors'/(key+f'.{time.time_ns()}.json'),info)
        raise


def publish(name, rows):
    p=OUT/name
    content=csv_text(rows)
    if p.exists():
        require(p.read_bytes()==content, 'Existing summary differs: '+name)
    else:
        with p.open('xb') as f:
            f.write(content)
    return sha(p)


def aggregate():
    rows=[]
    for d, expected in [(FIRST,135),(PREV,36),(OUT,96)]:
        ident=verify_receipt(d,expected,PRIOR.get(d))
        expected_jobs={(j['case'],j['method'],str(j['seed'] or '')) for j in ident['jobs']}
        with (d/'per_run.csv').open(encoding='utf-8-sig',newline='') as f:
            records=list(csv.DictReader(f))
        require(len(records)==expected and {(r['case'],r['algorithm'],r['independent_run']) for r in records}==expected_jobs,
                'Wrong row identities')
        for row in records:
            require(row['feasible']=='True','Infeasible row')
            if row['algorithm'] in METHODS:
                rows.append(dict(**row,source=d.name))
    ids=[f'BP{i:02}' for i in range(1,21)]
    require(len(rows)==240 and len({(r['case'],r['algorithm'],r['independent_run']) for r in rows})==240,
            'Incomplete common-method panel')
    summary=[]
    for c in ids:
        line={'case':c}
        for m in METHODS:
            subset=[r for r in rows if r['algorithm']==m and r['case']==c]
            require(sorted(r['independent_run'] for r in subset)==([''] if m.startswith('CDR') else list(map(str,SEEDS))),
                    'Missing or duplicate seed')
            line[m]=statistics.mean(int(r['Cmax']) for r in subset)
        summary.append(line)
    overall=[]
    for m in METHODS:
        values=[r[m] for r in summary]
        overall.append(dict(algorithm=m,cases=20,mean_Cmax=statistics.mean(values),std_case_Cmax=statistics.pstdev(values),
                            min_case_Cmax=min(values),max_case_Cmax=max(values),
                            runs=sum(r['algorithm']==m for r in rows)))
    return {name:publish(name,table) for name,table in [
       ('BP01_BP20_runs.csv',rows),('BP01_BP20_per_case.csv',summary),
       ('BP01_BP20_comparison.csv',sorted(overall,key=lambda x:x['mean_Cmax']))]}


def main():
    bootstrap()
    ident,meta=protocol()
    pending=[]
    for job in ident['jobs']:
        p=OUT/'cases'/(run_key(job)+'.json.gz')
        if p.exists():
            verify_row(p,job,ident,meta)
        else:
            pending.append(job)
    # Run the short dispatch checks first, then F11-B, then the other
    # original solvers. Keep a bounded queue and never rerun verified jobs.
    print(now(), 'READY',len(pending),'pending, 96 total',flush=True)
    count=96-len(pending)
    if pending:
        with cf.ProcessPoolExecutor(max_workers=WORKERS) as pool:
            active={}
            while active or pending:
                while pending and len(active)<WORKERS:
                    job=pending.pop(0)
                    active[pool.submit(worker,job)]=job
                    print(now(),'RUN',run_key(job),flush=True)
                finished,_=cf.wait(active,return_when=cf.FIRST_COMPLETED)
                for f in finished:
                    job=active.pop(f)
                    row=f.result()
                    count+=1
                    print(now(),'VALID',count,run_key(job),row['Cmax'],row['seconds'],flush=True)
    protocol()
    summarize(OUT)
    tables=aggregate()
    write(OUT/'VERIFIED.json',dict(legal=96,common_records=240,case_count=20,methods=METHODS,aggregate=tables,
          completion_sha256=sha(OUT/'COMPLETED.json'),execution_sha256=digest(meta)),immutable=True)
    print(now(),'VERIFIED 96/96; 240 common records covering BP01-BP20',flush=True)


if __name__=='__main__':
    main()
