"""Resume from the verified 30 records. Only F11-B is permitted to solve."""
import concurrent.futures as cf
import datetime
import gzip
import json
import os
from pathlib import Path
import shutil
import time
import traceback

from case_benchmark.protocol import (ROOT, REPO, read, write, digest, sha, run_key,
                                     prepare, require_ready)
from case_benchmark.runner import load_record, checked_record, check, summarize
from case_benchmark.runtime import bootstrap

OUT = ROOT/'reports/P4_C04_FLEXHRCA_SEVEN_BP10_BP12_FAST_V1'
SRC = OUT/'original_snapshot'
PROTOCOL = '08127f3cb9fa0572a5074a6adf89e8fa7162d2797c02199b51b3ac5a22a3ba77'
BACKUP = '3900527b21f433726538cb741f085a141d5d2923c451c724666d1d0c60529ba9'
WORKERS = 3


def now():
    return datetime.datetime.now().astimezone().isoformat()


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def source_hashes():
    return {p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def init():
    require(sha(SRC/'BACKUP.json') == BACKUP, 'Backup inventory changed')
    bank = read(SRC/'BACKUP.json')
    for name, checksum in bank['files'].items():
        require(sha(SRC/name)==checksum, name)
    identity = read(SRC/'protocol.json')
    require(digest(identity)==PROTOCOL, 'Wrong original protocol')
    current = prepare(identity['methods'], [c['id'] for c in identity['cases']])
    require_ready(current)
    require(current['identity']==identity, 'Inputs changed since original run')
    gate = read(OUT/'parity.json')
    code = source_hashes()
    require(gate['passed'] and gate['actor_sha256']==code['actor_env.py']
            and gate['verifier_sha256']==code['verify.py'] and len(gate['archived_replays'])==2,
            'Missing or stale parity checks')
    require(sum(r['complete'] for r in gate['step_checks'])==3 and
            all(r['all_non_timing_fields_equal'] for r in gate['archived_replays']), 'Parity')
    write(OUT/'protocol.json',identity,immutable=True)
    meta = dict(original_protocol=PROTOCOL, snapshot=BACKUP, source_sha256=code,
                parity_sha256=sha(OUT/'parity.json'), original_records=30,
                accelerated_records=6, parallel_workers=WORKERS, threads_per_torch_worker=1,
                correction_config=sha(REPO/'configs/f11_enhancement.json'),
                timing='First 30 sequential original. F11-B wall time per parallel worker, excludes loading.',
                inference='F4 PPO + RP4 MAPPO + unchanged F11-B correction, batched actor features')
    write(OUT/'execution.json',meta,immutable=True)
    new = []
    for job in identity['jobs']:
        rel='cases/'+run_key(job)+'.json.gz'
        p=OUT/rel
        if job['method']=='F11-B':
            if p.exists():
                r=checked_record(load_record(p),job,identity,check)
                require(r['execution_sha256']==digest(meta), 'Accelerated source mismatch')
            else:
                new.append(job)
            continue
        require(rel in bank['files'], 'Absent original record: '+rel)
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as f:
                f.write((SRC/rel).read_bytes())
        require(sha(p)==bank['files'][rel], 'Historical result changed')
    return identity,meta,new


def worker(job):
    bootstrap()
    import torch
    from model import load_instance
    from upper.io import seed_everything
    from case_benchmark.runtime import solve,load_pair
    from .actor_env import inference_only
    from formal_benchmark import f4_adapters as f4, f11_schedule_cache as search
    identity=read(OUT/'protocol.json')
    meta=read(OUT/'execution.json')
    require(job in identity['jobs'] and job['method']=='F11-B' and digest(identity)==PROTOCOL,
            'Unexpected worker job')
    require(source_hashes()==meta['source_sha256'], 'Modified fast code')
    case=next(x for x in identity['cases'] if x['id']==job['case'])
    require(sha(ROOT/case['path'])==case['sha256'],'Instance changed')
    inst=load_instance(ROOT/case['path'])
    seed=job['seed']
    pair=load_pair('F11-B',seed,identity)
    seed_everything(seed)
    key=run_key(job)
    p=OUT/'cases'/(key+'.json.gz')
    status=OUT/'progress'/(key+'.json')
    stamp=dict(job=job,pid=os.getpid(),start=now(),factories_finished=0)
    write(status,stamp)
    print('RUN',now(),os.getpid(),job,flush=True)
    try:
        start=time.perf_counter()
        # Transparent per-factory progress logging; delegate each call once.
        original=f4.lower_frozen
        require(original is search.lower_frozen,'Unexpected lower adapter')
        def measured(agent, factory):
            result=original(agent, factory)
            stamp.update(updated=now(),factories_finished=stamp['factories_finished']+1,
                         last_factory=factory.factories[0].id,orders=len(factory.orders),
                         elapsed_seconds=time.perf_counter()-start)
            write(status,stamp)
            return result
        f4.lower_frozen=search.lower_frozen=measured
        try:
            with torch.no_grad(), inference_only():
                result,details=solve(inst,'F11-B',seed,identity,pair)
        finally:
            f4.lower_frozen=search.lower_frozen=original
        seconds=time.perf_counter()-start
        feedback=details['feedback']
        require(feedback['plans']<=32 and feedback['calls']<=80 and result['Cmax']<=details['initial_Cmax'],
                'Budget or incumbent violation')
        require(stamp['factories_finished']==details['initial_stats']['calls']+feedback['calls'],
                'Factory execution ledger mismatch')
        row=dict(job=job,protocol_sha256=PROTOCOL,instance_sha256=case['sha256'],
                 execution_sha256=digest(meta),status='success',Cmax=result['Cmax'],
                 seconds=seconds,result=result,details=details)
        checked_record(row,job,identity,check)
        p.parent.mkdir(exist_ok=True,parents=True)
        tmp=p.with_suffix(f'.{os.getpid()}.pending')
        with gzip.open(tmp,'xt',encoding='utf8') as f:
            json.dump(row,f,ensure_ascii=False,allow_nan=False)
        checked_record(load_record(tmp),job,identity,check)
        os.link(tmp,p)  # atomic create, never overwrite an accepted record
        tmp.unlink()
        stamp.update(status='verified',finished=now(),Cmax=row['Cmax'],seconds=seconds,sha256=sha(p))
        write(status,stamp)
        print('VALID',now(),job,row['Cmax'],seconds,flush=True)
    except Exception:
        write(OUT/'errors'/(key+f'.{os.getpid()}.json'),dict(job=job,trace=traceback.format_exc()))
        raise


def main():
    bootstrap()
    identity,meta,pending=init()
    print('Verified 30 frozen inputs. Remaining F11-B:',len(pending),flush=True)
    pending.sort(key=lambda j:(j['seed'],j['case']))
    if pending:
        with cf.ProcessPoolExecutor(max_workers=WORKERS) as pool:
            tasks = [pool.submit(worker,j) for j in pending]
            for task in cf.as_completed(tasks):
                task.result()
    _,_,remaining=init()
    require(not remaining, 'Missing results')
    final=summarize(OUT)
    require(final['records']==final['legal']==36 and len(final['files'])==39,'Wrong record count')
    for row in final['files']:
        require(sha(OUT/row['path'])==row['sha256'],row['path'])
    write(OUT/'VERIFIED.json',dict(legal=36,original=30,new=6,
          completion_sha256=sha(OUT/'COMPLETED.json'),execution_sha256=digest(meta)),immutable=True)
    print('VERIFIED 36/36',now(),flush=True)


if __name__=='__main__':
    main()
