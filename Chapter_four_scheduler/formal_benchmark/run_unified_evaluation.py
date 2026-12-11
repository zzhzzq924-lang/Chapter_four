"""Run P4-C04-F0-RP2 without training, re-selection or a new DE search.

python -m formal_benchmark.run_unified_evaluation
"""
import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from model import FactoryAssignment,load_instance
from allocation.coordinator import FactoryCoordinator
from upper.h2 import load as load_upper,subset
from upper.io import seed_everything
from formal_benchmark.algorithms.d3qn import Agent,run_upper,run_lower
from formal_benchmark.common import export_feedback,execute_assignment,schedule_from_dict
from .unified import (ROOT,RP1,OUT,prepare,read,write,append,jsonl,sha256,verify_files,
                      check_result,check_prefixes,proposed_run,verify_de_archive,row_statistics,same_archive_value)


def parameters_hash(policy):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in policy.state_dict().values())).hexdigest()


def controlled_assignment(instance,assignment,kind,checkpoint):
    """Reproduce the SAME terminal-prefix scaling used by both upper adapters.

    D3QN normalizes by projected instance.time_upper_bound, so a raw-instance
    projection would change its state. Use unchanged H2 subset(all orders),
    then restore raw digest ONLY for common independent original-instance check.
    This does not change the frozen JSON, durations, resources or constraints.
    """
    context=subset(instance,{o.id for o in instance.orders})
    if kind=='MAPPO':
        feedback=FactoryCoordinator(context,lower_policy='mappo',lower_checkpoint=checkpoint).execute(assignment)
    elif kind=='D3QN':
        feedback=execute_assignment(context,assignment,lambda i:run_lower(i,checkpoint))
    else:raise ValueError('Unknown diagnostic lower policy')
    result=export_feedback(replace(feedback,schedule=replace(feedback.schedule,instance_digest=instance.digest)))
    check_result(instance,result)
    return result


def diagnostics(protocol,primary,bank):
    """All predeclared cross-assignments, never replace any primary result."""
    from formal_benchmark.unified_report import stage_diagnostics
    decoded=[];cache={};references=[];comparisons=[]
    lower_path=ROOT/protocol['proposed'][0]['lower']
    agents={r['seed']:Agent.load(ROOT/r['lower']) for r in protocol['d3qn']}
    def execute(case,assignment,kind,seed=0):
        key=(case,tuple(assignment.order_to_factory),kind,seed)
        if key in cache:return cache[key]
        start=time.perf_counter()
        result=controlled_assignment(bank[case],assignment,kind,lower_path if kind=='MAPPO' else agents[seed])
        value=dict(id=len(decoded),instance=case,kind=kind,lower_seed=20261251 if kind=='MAPPO' else seed,
                   assignment=assignment.order_to_factory,seconds=time.perf_counter()-start,result=result)
        decoded.append(value);cache[key]=value;append(OUT/'diagnostic_replays.jsonl.gz',value)
        return value
    # Reproduce each policy's own complete allocation first, checking scaling.
    for row in primary:
        if row['algorithm']=='DE':continue
        assignment=schedule_from_dict(row['result']['schedule']).assignments
        match=execute(row['instance'],assignment,'MAPPO' if row['algorithm']=='PPO-MAPPO' else 'D3QN',row['seed'] if row['algorithm']=='D3QN' else 0)
        if match['result']['schedule']!=row['result']['schedule']:raise ValueError('Fixed-allocation replay differs from primary; normalization mismatch')
    for proposed in [r for r in primary if r['algorithm']=='PPO-MAPPO']:
        case=proposed['instance'];a=schedule_from_dict(proposed['result']['schedule']).assignments
        for baseline in [r for r in primary if r['algorithm']!='PPO-MAPPO' and r['instance']==case]:
            b=schedule_from_dict(baseline['result']['schedule']).assignments
            m=execute(case,b,'MAPPO')
            allocation=proposed['Cmax']-m['result']['Cmax']
            lower=m['result']['Cmax']-baseline['Cmax']
            if allocation+lower!=proposed['Cmax']-baseline['Cmax']:raise ValueError('Counterfactual decomposition mismatch')
            record=dict(instance=case,proposed_seed=proposed['seed'],baseline=baseline['algorithm'],baseline_seed=baseline['seed'],
                        gap_proposed_minus_baseline=proposed['Cmax']-baseline['Cmax'],
                        allocation_effect_under_frozen_MAPPO=allocation,
                        lower_effect_at_baseline_assignment=lower,MAPPO_at_baseline_assignment=m['id'],
                        interpretation='Signed reference-dependent exact decomposition; candidate/order/WAIT effects remain coupled')
            if baseline['algorithm']=='D3QN':
                reverse=execute(case,a,'D3QN',baseline['seed'])
                record.update(D3QN_at_proposed_assignment=reverse['id'],
                              lower_effect_at_proposed_assignment=proposed['Cmax']-reverse['result']['Cmax'],
                              allocation_effect_under_D3QN=reverse['result']['Cmax']-baseline['Cmax'])
            comparisons.append(record)
    write(OUT/'gap_decomposition.json',comparisons)
    details=[dict(algorithm=r['algorithm'],seed=r['seed'],instance=r['instance'],
                  **stage_diagnostics(bank[r['instance']],r['result'])) for r in primary]
    write(OUT/'stage_diagnostics.json',details)
    write(OUT/'diagnostic_budget.json',dict(unique_system_replays=len(decoded),seconds=sum(x['seconds'] for x in decoded),
             scope='post-evaluation frozen-policy cross-assignments, no model selection or optimization',
             normalization='exact same final-prefix context; common checker uses original frozen raw JSON'))


def run():
    seed_everything(0);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    protocol=prepare()
    if (OUT/'runs.jsonl.gz').exists():raise FileExistsError('Unified output exists; do not mix reruns')
    bank={r['id']:load_instance(ROOT/r['path']) for r in protocol['tests']}
    primary=[];failures=[];repeats=[];de_audit=[];started=time.perf_counter()
    for algorithm,models in [('PPO-MAPPO',protocol['proposed']),('D3QN',protocol['d3qn'])]:
        for model in models:
            verify_files(protocol['protected']);begin=time.perf_counter()
            if algorithm=='PPO-MAPPO':
                upper=load_upper(ROOT/model['upper']);lower=ROOT/model['lower']
                fingerprint=parameters_hash(upper)
                call=lambda i:proposed_run(i,upper,lower)
            else:
                upper=Agent.load(ROOT/model['upper']);lower=Agent.load(ROOT/model['lower'])
                fingerprint=(upper.fingerprint(),lower.fingerprint())
                call=lambda i:run_upper(i,upper,lower)
            load_s=time.perf_counter()-begin
            for case,i in bank.items():
                try:
                    begin=time.perf_counter();result=call(i);inference_s=time.perf_counter()-begin
                    check_result(i,result);prefix_count=check_prefixes(i,result)
                    # New independently loaded models; identical scheduling is required.
                    begin=time.perf_counter()
                    if algorithm=='PPO-MAPPO':
                        repeat_upper=load_upper(ROOT/model['upper']);repeat_call=lambda:proposed_run(i,repeat_upper,ROOT/model['lower'])
                    else:
                        repeat_upper=Agent.load(ROOT/model['upper']);repeat_lower=Agent.load(ROOT/model['lower'])
                        repeat_call=lambda:run_upper(i,repeat_upper,repeat_lower)
                    reload_s=time.perf_counter()-begin;begin=time.perf_counter();repeat=repeat_call();repeat_s=time.perf_counter()-begin
                    check_result(i,repeat);check_prefixes(i,repeat)
                    if result!=repeat:raise ValueError('Loaded repeat inference differs')
                    current=parameters_hash(upper) if algorithm=='PPO-MAPPO' else (upper.fingerprint(),lower.fingerprint())
                    if current!=fingerprint:raise ValueError('Frozen in-memory model mutated')
                    if algorithm=='D3QN':
                        original=next(r['result'] for r in jsonl(ROOT/model['evidence']) if r['arm']=='best' and r['instance']==case)
                        if not same_archive_value(result,original):raise ValueError('D3QN current output differs from PR12 best checkpoint output')
                    row=dict(algorithm=algorithm,seed=model['seed'],instance=case,Cmax=result['Cmax'],valid=True,
                             inference_s=inference_s,model_load_s=load_s,result=result,
                             input_json_sha256=next(x['file_sha256'] for x in protocol['tests'] if x['id']==case),
                             upper_sha256=sha256(ROOT/model['upper']),lower_sha256=sha256(ROOT/model['lower']))
                    primary.append(row);append(OUT/'runs.jsonl.gz',row)
                    repeat_row=dict(algorithm=algorithm,seed=model['seed'],instance=case,identical=True,
                                    repeat_inference_s=repeat_s,reload_s=reload_s,prefixes_checked=prefix_count,result=repeat)
                    repeats.append({k:v for k,v in repeat_row.items() if k!='result'});append(OUT/'repeat_runs.jsonl.gz',repeat_row)
                except Exception as error:
                    failures.append(dict(algorithm=algorithm,seed=model['seed'],instance=case,error=repr(error)))
                    write(OUT/'execution_failures.json',failures)
                    raise  # Never substitute another policy or silently exclude a run.
            verify_files(protocol['protected'])
    for record in protocol['de']:
        begin=time.perf_counter();raw,audit=verify_de_archive(bank[record['instance']],record)
        de_audit.append(dict(seed=record['seed'],instance=record['instance'],verification_s=time.perf_counter()-begin,**audit))
        row=dict(algorithm='DE',seed=record['seed'],instance=record['instance'],Cmax=raw['result']['Cmax'],valid=True,
                 inference_s=None,search_s=raw['elapsed'],nfev=raw['nfev'],population=24,iterations=raw['nit'],
                 archive_result=record['result'],archive_log=record['log'],result=raw['result'],
                 input_json_sha256=next(x['file_sha256'] for x in protocol['tests'] if x['id']==record['instance']))
        primary.append(row);append(OUT/'runs.jsonl.gz',row)
    write(OUT/'repeat_checks.json',repeats);write(OUT/'de_archive_audit.json',de_audit)
    write(OUT/'execution_failures.json',failures)
    write(OUT/'statistics.json',row_statistics(primary))
    diagnostics(protocol,primary,bank)
    verify_files(protocol['protected'])
    write(OUT/'freeze_audit.json',dict(before=protocol['protected'],after={p:sha256(ROOT/p) for p in protocol['protected']},
                                      all_equal=True,no_training=True,no_DE_search=True))
    write(OUT/'execution_budget.json',dict(wall_s=time.perf_counter()-started,primary_learned_inferences=15,
               separately_loaded_repeats=15,reused_DE_searches=6,archived_DE_evaluations_audited=3024,
               inference_s=sum(r['inference_s'] or 0 for r in primary),
               previous_search_s=sum(r.get('search_s',0) for r in primary),
               note='Historical DE search times are not added to this evaluation wall time; preflight before protocol was frozen is excluded'))
    from formal_benchmark.unified_report import build_report,manifest
    build_report();manifest()
    print(json.dumps(read(OUT/'statistics.json'),ensure_ascii=False,indent=2))


def timing_run():
    """A separate sequential timing pass after regression processes have exited.

    Main scores, original timings and model selection remain untouched. These
    repeats must reproduce each primary full result and never increase seed n.
    """
    seed_everything(0);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    protocol=read(OUT/'protocol.json');verify_files(protocol['protected'])
    path=OUT/'isolated_timing.jsonl.gz'
    if path.exists():raise FileExistsError('Timing pass already archived')
    write(OUT/'timing_protocol.json',dict(threads=1,device='cpu',algorithms_sequential=True,
          phase='after all regression subprocesses complete',samples='one full inference per learned model/instance',
          loading='explicit upper/Agent load separate; existing internal MAPPO reloads remain in inference',
          selection='same immutable primary checkpoint list; no score replacement',protected=protocol['protected']))
    primary={(r['algorithm'],r['seed'],r['instance']):r for r in jsonl(OUT/'runs.jsonl.gz')}
    for algorithm,models in [('PPO-MAPPO',protocol['proposed']),('D3QN',protocol['d3qn'])]:
        for model in models:
            start=time.perf_counter()
            if algorithm=='PPO-MAPPO':
                upper=load_upper(ROOT/model['upper']);call=lambda i:proposed_run(i,upper,ROOT/model['lower'])
            else:
                upper=Agent.load(ROOT/model['upper']);lower=Agent.load(ROOT/model['lower']);call=lambda i:run_upper(i,upper,lower)
            loading=time.perf_counter()-start
            for case in protocol['tests']:
                instance=load_instance(ROOT/case['path']);start=time.perf_counter();result=call(instance);elapsed=time.perf_counter()-start
                check_result(instance,result);check_prefixes(instance,result)
                old=primary[(algorithm,model['seed'],case['id'])]
                if not same_archive_value(result,old['result']):raise ValueError('Timing pass changed scheduling')
                append(path,dict(algorithm=algorithm,seed=model['seed'],instance=case['id'],inference_s=elapsed,
                                 model_load_s=loading,identical_to_primary=True,result=result))
    verify_files(protocol['protected'])
    from formal_benchmark.unified_report import build_report,manifest
    build_report();manifest()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--timing-only',action='store_true');args=p.parse_args()
    if args.prepare_only:
        seed_everything(0);torch.set_num_threads(1);print(json.dumps(prepare(),ensure_ascii=False,indent=2))
    elif args.timing_only:timing_run()
    else:run()
