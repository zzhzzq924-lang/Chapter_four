"""RP4 paired lower-only tests, immutable gate and feature-use probes."""
from dataclasses import replace
import time
import numpy as np
import torch
from model import load_instance,FactoryAssignment,feasible_factories_by_order
from engine import StartAction
from allocation.coordinator import project_factory
from lower.cross_station import CrossStationEnv,QL,RISK_FEATURES,COORD_FEATURES
from lower.cross_station_io import load_policy
from lower.quality import QualityStationEnv
from lower.quality_io import load_policy as load_old
from lower.train import run_episode
from lower.examples import scripted_wait
from formal_benchmark.algorithms.d3qn import Agent
from formal_benchmark.run_aligned_training import fixed_system as d3qn_system
from formal_benchmark.unified import read,write,append,sha256,check_result,same_archive_value
from .cross_data import ROOT,OUT,RP3,SEEDS,LABELS,prepare,test_bank
from .run_cross_station import freeze,fixed_system
from .aligned_counts import phase,COUNTS


def gate():
    cfg=freeze();selected=[]
    for seed in SEEDS:
        folder=OUT/f'seed_{seed}';complete=read(folder/'complete.json');audit=read(folder/'audit.json')
        if complete['pilot'] or complete['protocol_sha']!=sha256(OUT/'protocol.json'):raise ValueError('Formal training required')
        if not audit['updated'] or not any(u['actor_delta']>0 and u['critic_delta']>0 for u in audit['updates']):raise ValueError('Missing real gradient updates')
        if audit['successful_event_steps']<cfg['lower_event_budget']:raise ValueError('Incomplete physical budget')
        for name in ('initial','best','final'):
            if sha256(folder/(name+'.json'))!=complete[name+'_sha']:raise ValueError('Model receipt changed')
        expected=min(audit['checkpoints'],key=lambda p:p['mean_Cmax'])
        if expected['point']!=audit['best_point'] or expected['mean_Cmax']!=audit['best_validation']:raise ValueError('Validation-only selection mismatch')
        selected.append(dict(seed=seed,point=audit['best_point'],Cmax=audit['best_validation'],sha=complete['best_sha']))
    write(OUT/'selection_complete.json',dict(selected=selected,protocol_sha=sha256(OUT/'protocol.json'),
                                          tests_not_used_for_selection=True))
    return selected


def resource_probe(instance,policy,result):
    """Replay the exact selected trajectory. Zero channels ONLY for paired score
    diagnostics, never execute ablated actions or replace any schedule."""
    env=CrossStationEnv(instance);details=[]
    for decision in result['decisions']:
        local,_,mask=env.observe();zero=local.copy();zero[:,QL:]=0
        with torch.no_grad():
            original=policy.distribution(torch.tensor(local)[None],torch.tensor(mask)[None]).probs[0]
            ablated=policy.distribution(torch.tensor(zero)[None],torch.tensor(mask)[None]).probs[0]
        active=mask.sum()>1
        details.append(dict(time=env.event_env.now,station=env.agent_id,active=bool(active),
            legal=int(mask.sum()),legal_starts=int(mask[1:].sum()),other_context=local[0,QL+len(RISK_FEATURES):].tolist(),
            probability_L1=float((original-ablated).abs().sum()),
            original_argmax=int(original.argmax()),zero_argmax=int(ablated.argmax()),
            chosen=decision['action'],chosen_cross=local[decision['action'],QL:].tolist(),
            max_legal_block_fraction=float(local[np.flatnonzero(mask),QL].max()),
            probabilities=original.tolist(),zero_probabilities=ablated.tolist(),mask=mask.tolist()))
        if int(original.argmax())!=decision['action']:raise ValueError('Probe differs from original greedy action')
        env.step(decision['action'])
    if not same_archive_value(env.result()['schedule'],result['schedule']):raise ValueError('Probe replay differs from selected schedule')
    return details


def contention(instance):
    """Predefined STATIC cross-station resource-overlap density, not a score.

    Count distinct-stage candidate pairs at different stations, per factory;
    alternatives may be numerous, so this is candidate-weighted, not causal.
    """
    from engine.calendars import required_resources
    stages={s.id:s for s in instance.stages};total=conflict=0
    for f in instance.factories:
        qs=[q for q in instance.alternatives if q.factory_id==f.id]
        keys={q.id:set(required_resources(stages[q.stage_id],q)) for q in qs}
        for at,q in enumerate(qs):
            for p in qs[at+1:]:
                if q.station_id!=p.station_id and q.stage_id!=p.stage_id:
                    total+=1;conflict+=bool(keys[q.id]&keys[p.id])
    return dict(cross_station_pairs=total,conflicting_pairs=conflict,density=conflict/max(1,total))


def evaluate():
    torch.set_num_threads(1);gate();data=prepare();bank=test_bank(evaluation=True)
    if (OUT/'test_runs.jsonl.gz').exists():raise FileExistsError('RP4 evaluation already exists; do not append reruns')
    hashes={};rows=[];start=time.perf_counter();probe_rows=[];repeat_checks=[]
    write(OUT/'test_profiles.json',{name:dict(orders=len(i.orders),stages=len(i.stages),factories=len(i.factories),
            stations=len(i.stations),release_times=sorted({o.release_time for o in i.orders}),**contention(i)) for name,i in bank.items()})
    # Same raw JSON context for every arm; no upper policy in this experiment.
    arms=('old_best','cross_initial','cross_best','cross_final','d3qn_best')
    for seed in SEEDS:
        policy_cache={};load_times={}
        for name,i in bank.items():
            record=next(r for r in data['tests'] if r['id']==name)
            for label in LABELS:
                a=FactoryAssignment(tuple(tuple(v) for v in record['assignments'][label]))
                one=next(project_factory(i,a,f.id) for f in i.factories if project_factory(i,a,f.id) is not None)
                for arm in arms:
                    path=(RP3/f'd3qn_seed_{seed}/lower/best.pt' if arm=='d3qn_best' else
                          RP3/f'proposed_seed_{seed}/lower/best.json' if arm=='old_best' else
                          OUT/f'seed_{seed}/{arm.split("_")[1]}.json')
                    hashes[str(path.relative_to(ROOT))]=sha256(path)
                    if arm not in policy_cache:
                        t=time.perf_counter()
                        policy_cache[arm]=(Agent.load(path) if arm=='d3qn_best' else
                                           load_old(path,QualityStationEnv(one)) if arm=='old_best' else load_policy(path,CrossStationEnv(one)))
                        load_times[arm]=time.perf_counter()-t
                    policy=policy_cache[arm];t=time.perf_counter()
                    with phase(arm):
                        result=(d3qn_system('d3qn',i,policy,a) if arm=='d3qn_best' else fixed_system(i,policy,a,cross=arm!='old_best'))
                    seconds=time.perf_counter()-t;check_result(i,result)
                    row=dict(seed=seed,instance=name,allocation=label,arm=arm,checkpoint_sha=hashes[str(path.relative_to(ROOT))],
                             instance_sha=record['sha256'],seconds=seconds,load_seconds=load_times[arm],Cmax=result['Cmax'],result=result)
                    append(OUT/'test_runs.jsonl.gz',row);rows.append({k:v for k,v in row.items() if k!='result'})
                    if arm=='cross_best':
                        # Full chosen trajectory and per-action feature ablation,
                        # no score table and no extra training/model selection.
                        for f in i.factories:
                            p=project_factory(i,a,f.id)
                            if p is None:continue
                            local=result['factory_runs'][f.id]
                            with phase('feature_probe'):
                                probes=resource_probe(p,policy,dict(decisions=local['decisions'],schedule=dict(
                                    instance_digest=p.digest,assignments=dict(order_to_factory=[(o.id,f.id) for o in p.orders]),
                                    records=local['records'],complete=True,observed_time=local['Cmax'])))
                            append(OUT/'feature_probes.jsonl.gz',dict(seed=seed,instance=name,allocation=label,factory=f.id,decisions=probes))
                    if label==LABELS[0] and name==next(iter(bank)) and arm in ('old_best','cross_best','d3qn_best'):
                        reloaded=(Agent.load(path) if arm=='d3qn_best' else load_old(path,QualityStationEnv(one)) if arm=='old_best' else load_policy(path,CrossStationEnv(one)))
                        with phase('reload_repeat'):
                            again=d3qn_system('d3qn',i,reloaded,a) if arm=='d3qn_best' else fixed_system(i,reloaded,a,cross=arm!='old_best')
                        if again['schedule']!=result['schedule']:raise ValueError('Reload repeat schedule changed')
                        repeat_checks.append(dict(seed=seed,arm=arm,identical=True))
            print('evaluated',seed,name,flush=True)
    # Preserve both original scripted paths. Autonomous 13 from another prefix
    # must not be called learned14; here report fresh policies as autonomous only.
    from engine.examples import wait_instance
    waits=[]
    for seed in SEEDS:
        for arm in ('old_best','cross_best'):
            i=wait_instance();env=QualityStationEnv(i) if arm=='old_best' else CrossStationEnv(i)
            path=RP3/f'proposed_seed_{seed}/lower/best.json' if arm=='old_best' else OUT/f'seed_{seed}/best.json'
            policy=load_old(path,env) if arm=='old_best' else load_policy(path,env)
            autonomous=run_episode(env,policy,sample=False)
            append(OUT/'wait_runs.jsonl.gz',dict(seed=seed,arm=arm,result=autonomous,prefix='none; autonomous full schedule'))
            waits.append(dict(seed=seed,arm=arm,Cmax=autonomous['Cmax']))
    for reserve in (True,False):
        env,result=scripted_wait(reserve)
        append(OUT/'wait_runs.jsonl.gz',dict(scripted=True,reserve=reserve,result=result,prefix='P=[0,4) fixed original acceptance'))
    prepare()
    if any(sha256(ROOT/p)!=h for p,h in hashes.items()):raise ValueError('Frozen model changed during evaluation')
    write(OUT/'test_summary_rows.json',rows)
    write(OUT/'evaluation_audit.json',dict(complete=True,systems=len(rows),primary=243,seconds=time.perf_counter()-start,
            illegal=0,incomplete=0,resource_conflicts=0,hashes_before=hashes,hashes_after={p:sha256(ROOT/p) for p in hashes},
            sources_unchanged=True,no_test_selection=True,no_upper_training=True,no_DE=True,repeats=repeat_checks,
            counters={k:dict(v) for k,v in COUNTS.items()},waits=waits))
    evaluate_wait_prefixes()
    from .cross_report import build_report
    build_report()


def evaluate_wait_prefixes():
    """Diagnostic only: same P=[0,4) prefix, then genuinely greedy policy.
    Distinct from the no-prefix autonomous13 and scripted14/16 acceptance.
    """
    from engine.examples import wait_instance
    path=OUT/'wait_fixed_prefix_runs.jsonl.gz'
    if path.exists():raise FileExistsError('Fixed-prefix diagnostic already archived')
    before={};summary=[];t=time.perf_counter()
    for seed in SEEDS:
        for arm in ('old_best','cross_best'):
            env=QualityStationEnv(wait_instance()) if arm=='old_best' else CrossStationEnv(wait_instance())
            p=RP3/f'proposed_seed_{seed}/lower/best.json' if arm=='old_best' else OUT/f'seed_{seed}/best.json'
            before[str(p.relative_to(ROOT))]=sha256(p)
            policy=load_old(p,env) if arm=='old_best' else load_policy(p,env)
            env.step(env.action_for_stage('P'))
            committed=env.event_env.snapshot()
            r=run_episode(env,policy,sample=False,reset=False)
            # A PASS on a legal START is only called active waiting if the whole
            # original station round really advances time, as in stage_diagnostics.
            record=dict(seed=seed,arm=arm,prefix='P=[0,4), current time0, next stationK2',
                        committed_prefix=committed,Cmax=r['Cmax'],result=r)
            append(path,record);summary.append({k:v for k,v in record.items() if k not in ('result','committed_prefix')})
    if any(sha256(ROOT/p)!=h for p,h in before.items()):raise ValueError('WAIT probe changed model')
    write(OUT/'wait_prefix_audit.json',dict(summary=summary,sha_before=before,sha_after={p:sha256(ROOT/p) for p in before},
                seconds=time.perf_counter()-t,scope='extra diagnostic only, not primary score or selection'))
