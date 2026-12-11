"""Open the independent test bank only after all six validation selections."""
from collections import Counter
import statistics
import time
from model import load_instance
from upper.h2 import load as load_upper
from formal_benchmark.algorithms.d3qn import Agent,run_upper
from formal_benchmark.unified import read,write,append,jsonl,sha256,check_result,check_prefixes,proposed_run,same_archive_value
from formal_benchmark.run_unified_evaluation import controlled_assignment
from formal_benchmark.common import schedule_from_dict
from formal_benchmark.unified_report import stage_diagnostics
from .aligned_data import ROOT,OUT,SEEDS,dataset,assignment,freeze_data
from .aligned_counts import phase,COUNTS


def evaluation_plan():
    value=dict(primary='best upper + validation-best lower; initial pair and final upper+best lower diagnostic only',
               lower_diagnostics=['round_robin','seeded_uniform','actual_proposed','actual_d3qn'],
               historical='all three RP2 proposed and both RP2 D3QN pretrained pairs on same new test bank; no per-instance selection',
               interpretation='old-to-aligned gap change on fixed data is not a pure training-domain causal effect; budgets/initializations also differ',
               seed_pairing=list(SEEDS),no_DE=True,no_test_checkpoint_selection=True)
    path=OUT/'evaluation_plan.json'
    if path.exists() and read(path)!=value:raise ValueError('Evaluation plan changed')
    write(path,value);return value


def open_test_gate():
    protocol=read(OUT/'protocol.json');rows=[]
    for kind in ('proposed','d3qn'):
        suffix='.json' if kind=='proposed' else '.pt'
        for seed in SEEDS:
            folder=OUT/f'{kind}_seed_{seed}';complete=read(folder/'complete.json')
            if complete['pilot'] or complete['protocol_sha']!=sha256(OUT/'protocol.json'):raise ValueError('Invalid formal training receipt')
            for layer in ('lower','upper'):
                audit=read(folder/layer/'audit.json')
                if not audit['updated']:raise ValueError('Real fresh gradient training required')
                updates=audit['updates']
                if kind=='proposed':
                    if not any(u['actor_delta']>0 for u in updates) or not any(u['critic_delta']>0 for u in updates):
                        raise ValueError('Both shared Actor and centralized Critic must really update')
                elif not any(u['gradient_norm']>0 and u['parameter_delta_l1']>0 for u in updates):
                    raise ValueError('Real upstream D3QN gradient updates required')
                if sha256(folder/layer/('best'+suffix))!=complete[layer+'_best_sha']:raise ValueError('Selected checkpoint changed')
                scores=audit['checkpoints'];chosen=scores[0]
                for x in scores[1:]:
                    if x['mean_Cmax']<chosen['mean_Cmax']:chosen=x
                expected=audit['best_point'] if layer=='lower' else audit['best_episode']
                if chosen['point']!=expected or chosen['mean_Cmax']!=audit['best_validation']:raise ValueError('Validation selection mismatch')
            upper=read(folder/'upper/audit.json')
            if upper['lower_sha_before']!=upper['lower_sha_after']:raise ValueError('Frozen lower changed')
            rows.append(dict(algorithm=kind,seed=seed,complete_sha=sha256(folder/'complete.json'),lower_sha=complete['lower_best_sha'],upper_sha=complete['upper_best_sha']))
    write(OUT/'selection_complete.json',dict(all_six_verified=True,models=rows,protocol_sha=sha256(OUT/'protocol.json'),
                                           rule='written before first test scheduling'))
    return rows


def load_pair(kind,seed,which='best'):
    folder=OUT/f'{kind}_seed_{seed}'
    lower_which='initial' if which=='initial' else 'best'
    if kind=='proposed':return load_upper(folder/'upper'/(which+'.json')),folder/'lower'/(lower_which+'.json')
    return Agent.load(folder/'upper'/(which+'.pt')),Agent.load(folder/'lower'/(lower_which+'.pt'))


def execute(kind,instance,upper,lower):
    result=proposed_run(instance,upper,lower) if kind=='proposed' else run_upper(instance,upper,lower)
    check_result(instance,result);check_prefixes(instance,result);return result


def evaluate():
    import torch
    torch.set_num_threads(1);evaluation_plan()
    if (OUT/'test_runs.jsonl.gz').exists():raise FileExistsError('Independent evaluation already archived')
    open_test_gate();bank=dataset('test',evaluation=True);primary={};start=time.perf_counter()
    best_hashes={}
    for kind in ('proposed','d3qn'):
        suffix='.json' if kind=='proposed' else '.pt'
        for seed in SEEDS:
            for layer in ('lower','upper'):
                for which in ('initial','best','final'):
                    p=OUT/f'{kind}_seed_{seed}'/layer/(which+suffix);best_hashes[str(p.relative_to(ROOT))]=sha256(p)
            for which in ('initial','best','final'):
                upper,lower=load_pair(kind,seed,which)
                for name,i in bank.items():
                    before=time.perf_counter()
                    with phase('test_'+kind):result=execute(kind,i,upper,lower)
                    row=dict(algorithm=kind,seed=seed,checkpoint=which,instance=name,Cmax=result['Cmax'],seconds=time.perf_counter()-before,
                             instance_digest=i.digest,result=result)
                    append(OUT/'test_runs.jsonl.gz',row)
                    if which=='best':primary[(kind,seed,name)]=row
                print('test',kind,seed,which,flush=True)
    # Common fixed assignments, paired seeds; deduplicate executions only.
    cache={};rows=[];gaps=[]
    def fixed(kind,seed,name,a,lower):
        key=(kind,seed,name,tuple(a.order_to_factory))
        if key not in cache:
            before=time.perf_counter()
            with phase('fixed_'+kind):r=controlled_assignment(bank[name],a,'MAPPO' if kind=='proposed' else 'D3QN',lower)
            value=dict(id=len(cache),algorithm=kind,seed=seed,instance=name,seconds=time.perf_counter()-before,result=r)
            cache[key]=value;append(OUT/'fixed_executions.jsonl.gz',value)
        return cache[key]
    for seed in SEEDS:
        pp,pl=load_pair('proposed',seed);dp,dl=load_pair('d3qn',seed)
        for name,i in bank.items():
            p=primary[('proposed',seed,name)];d=primary[('d3qn',seed,name)]
            allocations=dict(round_robin=assignment(i,'round_robin'),seeded_uniform=assignment(i,'seeded_uniform',20264000+list(bank).index(name)),
                             actual_proposed=schedule_from_dict(p['result']['schedule']).assignments,
                             actual_d3qn=schedule_from_dict(d['result']['schedule']).assignments)
            values={}
            for label,a in allocations.items():
                for kind,lower in [('proposed',pl),('d3qn',dl)]:
                    r=fixed(kind,seed,name,a,lower);values[(kind,label)]=r
                    rows.append(dict(seed=seed,instance=name,allocation=label,lower_algorithm=kind,execution_id=r['id'],Cmax=r['result']['Cmax'],
                                     factory_Cmax={f:v['Cmax'] for f,v in r['result']['factory_runs'].items()}))
            if not same_archive_value(values[('proposed','actual_proposed')]['result']['schedule'],p['result']['schedule']):raise ValueError('MAPPO replay normalization mismatch')
            if not same_archive_value(values[('d3qn','actual_d3qn')]['result']['schedule'],d['result']['schedule']):raise ValueError('D3QN replay normalization mismatch')
            mixed=values[('proposed','actual_d3qn')]['result']['Cmax'];reverse=values[('d3qn','actual_proposed')]['result']['Cmax']
            gaps.append(dict(seed=seed,instance=name,gap=p['Cmax']-d['Cmax'],
                             allocation_under_MAPPO=p['Cmax']-mixed,lower_at_D3QN_allocation=mixed-d['Cmax'],
                             allocation_under_D3QN=reverse-d['Cmax'],lower_at_MAPPO_allocation=p['Cmax']-reverse))
    write(OUT/'fixed_comparison.json',rows);write(OUT/'gap_decomposition.json',gaps)
    # Historical models on the SAME new bank: diagnostic only, never selection.
    previous=read(ROOT/'reports/P4_C04_F0_RP2/protocol.json')
    for kind,models in [('proposed',previous['proposed']),('d3qn',previous['d3qn'])]:
        for model in models:
            upper=load_upper(ROOT/model['upper']) if kind=='proposed' else Agent.load(ROOT/model['upper'])
            lower=ROOT/model['lower'] if kind=='proposed' else Agent.load(ROOT/model['lower'])
            for name,i in bank.items():
                before=time.perf_counter()
                with phase('historical_'+kind):result=execute(kind,i,upper,lower)
                append(OUT/'historical_same_bank.jsonl.gz',dict(algorithm=kind,seed=model['seed'],instance=name,Cmax=result['Cmax'],
                       seconds=time.perf_counter()-before,result=result,scope='post-selection diagnostic; not aligned training scores'))
    if not all(sha256(ROOT/p)==h for p,h in best_hashes.items()):raise ValueError('Evaluation changed models')
    sources=read(OUT/'source_freeze.json')
    if not all(sha256(ROOT/p)==h for p,h in sources.items()):raise ValueError('Original algorithm source changed')
    write(OUT/'evaluation_audit.json',dict(test_scores=162,primary_scores=54,diagnostic_labels=len(rows),unique_fixed_executions=len(cache),
             historical_diagnostic_runs=45,seconds=time.perf_counter()-start,checkpoint_SHA_before=best_hashes,
             checkpoint_SHA_after={p:sha256(ROOT/p) for p in best_hashes},sources_unchanged=True,
             counters={k:dict(v) for k,v in COUNTS.items()},no_test_selection=True,no_DE_search=True))
    from .aligned_report import build_report
    build_report()


if __name__=='__main__':evaluate()
