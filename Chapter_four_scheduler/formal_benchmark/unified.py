"""F0-RP2: frozen historical model selection, common checking, archive admission.

No training and no optimizer/search calls. DE is admitted from F0-RP1 records;
one deterministic best-vector decode verifies the archived scheduling semantics.
"""
from dataclasses import replace
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from model import FactoryAssignment,load_instance
from allocation.coordinator import FactoryCoordinator,project_factory
from upper.h2 import FeedbackEnv,load as load_upper,subset,VERSION as UPPER_VERSION
from lower.quality_io import sha256,load_policy
from lower.quality import QualityStationEnv
from formal_benchmark.common import export_feedback,schedule_from_dict,execute_assignment
from formal_benchmark.algorithms.d3qn import Agent,run_upper,run_lower
from formal_benchmark.decoders.random_key_decoder import RandomKeyDecoder
from validation.consistency import check_schedule

ROOT=Path(__file__).resolve().parents[1]
RP1=ROOT/'reports/P4_C04_F0_RP1'
OUT=ROOT/'reports/P4_C04_F0_RP2'
BASE_COMMIT='63120cf593b343f1e2c185b61a2e85f45af5dd1b'
PPO_SEEDS=(20261611,20261612,20261613)
D3QN_SEEDS=(20261811,20261812)
LOWER=ROOT/'reports/P4_C03_L2_RP1/quality/seed_20261251/final_policy.json'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def same_archive_value(current,archived):
    """JSON interchange turns dataclass tuples into arrays; compare values.

    This normalizes containers only, never timings, actions or numerical data.
    """
    return json.loads(json.dumps(current,allow_nan=False))==json.loads(json.dumps(archived,allow_nan=False))


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def jsonl(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:yield json.loads(line)


def append(path,value):
    with gzip.open(path,'at',encoding='utf-8') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')


def relative(path):return Path(path).resolve().relative_to(ROOT).as_posix()


def digest_files(paths):return {relative(p):sha256(p) for p in sorted(set(map(Path,paths)))}


def verify_files(expected):
    changed=[p for p,h in expected.items() if sha256(ROOT/p)!=h]
    if changed:raise ValueError('Frozen inputs changed: '+', '.join(changed))


def validation_choice(rows):
    """Earliest strict improvement; rows must preserve original chronological order."""
    if not rows or rows[0]['episode']!=0:raise ValueError('Missing initial validation')
    if any(a['episode']>=b['episode'] for a,b in zip(rows,rows[1:])):raise ValueError('Unordered validation')
    best=rows[0]
    for row in rows[1:]:
        if not np.isfinite(row['mean']):raise ValueError('Nonfinite historical validation')
        if row['mean']<best['mean']:best=row
    return dict(episode=best['episode'],mean=best['mean'])


def proposed_run(instance,policy,lower):
    """Exact H2 FeedbackEnv -> Coordinator -> QualityMAPPO -> EventEnv path."""
    env=FeedbackEnv(instance,lower_policy='mappo',lower_checkpoint=lower)
    obs,mask=env.reset();decisions=[]
    with torch.no_grad():
        while not env.terminated:
            action,_=policy.act(obs,mask,sample=False)
            next_obs,next_mask,reward,done,_=env.step(action)
            decisions.append(dict(order_id=env.orders[env.index-1].id,factory_id=env.factory_ids[action],
                                  observation=obs.tolist(),mask=mask.tolist(),action=action,reward=reward))
            obs,mask=next_obs,next_mask
    return dict(**export_feedback(env.feedback),allocation_decisions=decisions,
                prefixes=[dict(assigned_orders=p['assigned_orders'],result=dict(Cmax=max(r['Cmax'] for r in p['factories'].values()),
                          schedule=p['schedule'],factory_runs=p['factories'])) for p in env.prefix_feedback])


def check_result(instance,result):
    """Use the SAME existing checker for all three algorithms, local and global."""
    checked=check_schedule(instance,schedule_from_dict(result['schedule'])).require_valid()
    if type(result['Cmax']) is not int or checked.Cmax!=result['Cmax']:
        raise ValueError('Actual global Cmax mismatch')
    assignment=schedule_from_dict(result['schedule']).assignments
    by_stage={r['stage_id']:r for r in result['schedule']['records']}
    maximum=0
    for f in instance.factories:
        run=result['factory_runs'][f.id];projected=project_factory(instance,assignment,f.id)
        if projected is None:
            if not run['idle'] or run['Cmax']!=0 or run['records']:raise ValueError('Nonempty idle factory')
            continue
        expected=[by_stage[s.id] for s in projected.stages]
        if sorted(run['records'],key=lambda r:r['stage_id'])!=sorted(expected,key=lambda r:r['stage_id']):
            raise ValueError('Factory records differ from complete schedule')
        raw=dict(instance_digest=projected.digest,assignments=dict(order_to_factory=[(o.id,f.id) for o in projected.orders]),
                 records=expected,complete=True,observed_time=run['Cmax'])
        local=check_schedule(projected,schedule_from_dict(raw)).require_valid()
        if local.Cmax!=run['Cmax']:raise ValueError('Factory Cmax mismatch')
        maximum=max(maximum,local.Cmax)
    if maximum!=checked.Cmax:raise ValueError('Factory maximum differs from global Cmax')
    return checked.Cmax


def check_prefixes(instance,result):
    for prefix in result.get('prefixes',[]):
        assigned=set(prefix['assigned_orders']);p=subset(instance,assigned)
        # D3QN and H2 store their prefix results under different field names.
        r=prefix.get('result',prefix.get('feedback'))
        covered={x['stage_id'] for x in r['schedule']['records']}
        if covered!={s.id for s in p.stages}:raise ValueError('Future/missing order in prefix')
        check_result(p,r)
    return len(result.get('prefixes',[]))


def select_proposed(seed):
    """Selection evidence contains historical validation only, never F0 results."""
    folder=ROOT/f'reports/P4_C03_H3_RP1/seed_{seed}/upper_only'
    audit=read(folder/'audit.json');refs=read(folder/'model_references.json')
    rows=list(jsonl(folder/'validation.jsonl.gz'))
    for row in rows:
        actual=statistics.mean(r['Cmax'] for r in row['runs'].values())
        if not np.isclose(actual,row['mean']):raise ValueError('Historical validation summary differs from records')
    chosen=validation_choice(rows)
    if chosen['episode']!=audit['best_episode'] or not np.isclose(chosen['mean'],audit['best_validation']):
        raise ValueError('Stored best differs from preregistered validation rule')
    if audit['kind']!='upper' or refs['trained_layer']!='upper':raise ValueError('Alternating/lower checkpoint prohibited')
    if audit['frozen_before']!=sha256(LOWER) or audit['frozen_after']!=sha256(LOWER) or refs['frozen_sha']!=sha256(LOWER):
        raise ValueError('Wrong paired frozen lower')
    upper=folder/'best.json';raw=read(upper)
    # Original format loader checks feature semantics, pooling and parameters.
    policy=load_upper(upper)
    historical=ROOT/'reports/P4_C03_H3_RP1/protocol.json'
    names=read(historical)['splits']['validation'];preflight=[]
    for name in names:
        source=ROOT/('reports/P4_C03_H3_RP1' if name.startswith('rp1_') else 'reports/P4_C03_H2')/'instances'/(name+'.json')
        i=load_instance(source);r=proposed_run(i,policy,LOWER);check_result(i,r)
        preflight.append(dict(instance=name,Cmax=r['Cmax']))
    value=statistics.mean(r['Cmax'] for r in preflight)
    if not np.isclose(value,chosen['mean']):raise ValueError('Selected model no longer reproduces historical validation')
    return dict(seed=seed,source='H3-RP1 upper_only historical validation best',upper=relative(upper),lower=relative(LOWER),
                upper_sha256=sha256(upper),lower_sha256=sha256(LOWER),format=raw['format'],selection=chosen,
                preflight=preflight,upper_continuation_training_s=audit['elapsed_s'],
                training_time_scope='upper_only 240 episodes including historical validation; H2 initialization and MAPPO pretraining timings not archived',
                total_historical_training_s=None,
                evidence=[relative(folder/x) for x in ['audit.json','model_references.json','validation.jsonl.gz']],
                paired_lower_format=read(LOWER)['format'])


def prepare():
    """Freeze all checkpoints and protocol before any F0 performance evaluation."""
    if (OUT/'protocol.json').exists():
        protocol=read(OUT/'protocol.json');verify_files(protocol['protected']);return protocol
    OUT.mkdir(parents=True,exist_ok=True)
    previous=read(RP1/'protocol.json');test=[]
    for row in previous['instances']:
        if row['split']!='test':continue
        path=RP1/row['path'];i=load_instance(path)
        if i.digest!=row['digest']:raise ValueError('F0 frozen JSON instance changed')
        test.append(dict(id=i.id,path=relative(path),instance_digest=i.digest,file_sha256=sha256(path)))
    if [x['id'] for x in test]!=['f0_test_1','f0_test_2','f0_test_3']:raise ValueError('Wrong evaluation bank')
    proposed=[select_proposed(seed) for seed in PPO_SEEDS]
    d3qn=[];de=[]
    for seed in D3QN_SEEDS:
        folder=RP1/f'd3qn_seed_{seed}'
        selected=read(RP1/'model_updates.json')
        upper_a=read(folder/'upper_audit.json');lower_a=read(folder/'lower_audit.json')
        if upper_a['lower_sha_before']!=sha256(folder/'lower_best.pt') or upper_a['lower_sha_after']!=sha256(folder/'lower_best.pt'):
            raise ValueError('D3QN paired lower hash mismatch')
        d3qn.append(dict(seed=seed,upper=relative(folder/'upper_best.pt'),lower=relative(folder/'lower_best.pt'),
                         upper_sha256=sha256(folder/'upper_best.pt'),lower_sha256=sha256(folder/'lower_best.pt'),
                         original_training_s=dict(lower=lower_a['seconds'],upper=upper_a['seconds']),
                         selection=[x for x in selected if x['seed']==seed],evidence=relative(folder/'evaluation.jsonl.gz')))
        for case in test:
            f=RP1/f'de_seed_{seed}'
            de.append(dict(seed=seed,instance=case['id'],result=relative(f/(case['id']+'_result.json')),
                           log=relative(f/(case['id']+'_evaluations.jsonl.gz'))))
    sources=['model/instance.py','model/alternatives.py','model/records.py','engine/event_env.py','engine/calendars.py',
             'allocation/coordinator.py','upper/h2.py','upper/ppo.py','lower/quality.py','lower/train.py','lower/quality_io.py',
             'validation/consistency.py','formal_benchmark/algorithms/d3qn.py','formal_benchmark/algorithms/de.py',
             'formal_benchmark/decoders/d3qn_env.py','formal_benchmark/decoders/random_key_decoder.py']
    protected=[ROOT/p for p in sources]+[LOWER,RP1/'protocol.json',RP1/'model_updates.json']+[ROOT/x['path'] for x in test]
    protected += [ROOT/m[k] for m in proposed+d3qn for k in ['upper','lower']]
    protected += [ROOT/p for m in proposed for p in m['evidence']]
    protected += [ROOT/m[k] for m in de for k in ['result','log']]
    for m in d3qn:
        f=(ROOT/m['upper']).parent;protected += [f/'upper_audit.json',f/'lower_audit.json',ROOT/m['evidence']]
    protocol=dict(version='p4-c04-f0-rp2-unified-1',base_commit=BASE_COMMIT,scope='previously used F0 bank; precheck, not independent final thesis test',
                  tests=test,proposed=proposed,d3qn=d3qn,de=de,
                  checkpoint_rule='pre-existing strict validation minimum, earliest tie; no F0 selection',
                  timing='sequential CPU one torch thread; loaded upper/models excluded; complete feedback inference including environment, validation and existing MAPPO lower-load path included',
                  repeat_policy='one separately timed loaded repeat per learned model/instance; verify identical scheduling, never count as another seed',
                  de_policy='reuse all six archived searches; audit all fitness logs; one best-vector decode, never search',
                  diagnostics='predefined all cross-assignment replays under frozen MAPPO and each D3QN lower; report only, never replace primary scores',
                  protected=digest_files(protected))
    write(OUT/'protocol.json',protocol)
    return protocol


def verify_de_archive(instance,record,*,audit_all=True):
    """Admit existing result only if logs, history, best vector and schedule agree."""
    raw=read(ROOT/record['result']);result=raw['result']
    if raw['seed']!=record['seed'] or raw['nfev']!=504 or raw['nit']!=20:raise ValueError('DE run/budget mismatch')
    if len(raw['history'])!=504 or len(raw['generations'])!=20:raise ValueError('DE history length mismatch')
    best=float('inf');matches=0;count=0
    for count,row in enumerate(jsonl(ROOT/record['log']),1):
        history=raw['history'][count-1]
        if row['evaluation']!=count or any(row[k]!=history[k] for k in ('Cmax','best_Cmax','elapsed')):
            raise ValueError('DE history/log mismatch')
        if audit_all:check_result(instance,row['result'])
        if row['Cmax']!=row['result']['Cmax']:raise ValueError('DE fitness differs from actual Cmax')
        best=min(best,row['Cmax'])
        if row['best_Cmax']!=best:raise ValueError('DE best history inconsistent')
        if row['result']['keys']==result['keys'] and row['result']['schedule']==result['schedule']:matches+=1
    if count!=504 or best!=result['Cmax'] or not matches:raise ValueError('DE archived best not supported by objective log')
    if raw['elapsed']<raw['history'][-1]['elapsed']:raise ValueError('DE total time inconsistent')
    decoded=RandomKeyDecoder(instance).decode(result['keys'])
    if not same_archive_value(decoded,result):raise ValueError('DE best-vector re-decode differs from archived schedule')
    check_result(instance,result)
    return raw,dict(log_evaluations=count,matching_best_evaluations=matches,best_Cmax=best,
                    population=24,generations=20,search_rerun=False,best_decode_identical=True,
                    result_sha256=sha256(ROOT/record['result']),log_sha256=sha256(ROOT/record['log']))


def row_statistics(rows):
    """Each actual seed contributes once; repetitions are excluded by construction."""
    keys=[(r['algorithm'],r['seed'],r['instance']) for r in rows]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate seed result; cannot inflate sample count')
    result=[]
    for algorithm in ('PPO-MAPPO','D3QN','DE'):
        group=[r for r in rows if r['algorithm']==algorithm];seeds=sorted({r['seed'] for r in group})
        ids=sorted({r['instance'] for r in group});per_case=[]
        for case in ids:
            values=[r['Cmax'] for r in group if r['instance']==case and r['valid']]
            per_case.append(dict(instance=case,n=len(values),mean=statistics.mean(values),std_population=statistics.pstdev(values)))
        seed_means=[dict(seed=s,mean=statistics.mean(r['Cmax'] for r in group if r['seed']==s)) for s in seeds]
        result.append(dict(algorithm=algorithm,seed_count=len(seeds),attempts=len(group),valid=sum(r['valid'] for r in group),
                           feasibility=sum(r['valid'] for r in group)/len(group),per_instance=per_case,per_seed=seed_means,
                           mean_Cmax=statistics.mean(x['mean'] for x in seed_means),
                           std_seed_mean_population=statistics.pstdev(x['mean'] for x in seed_means)))
    return result
