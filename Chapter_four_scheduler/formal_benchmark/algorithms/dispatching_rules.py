"""F6 deterministic CDR rules on the unchanged EventEnv and typed resources."""
from dataclasses import asdict
import re
from allocation.coordinator import FactoryCoordinator, project_factory
from engine import EventEnv, StartAction, WaitAction
from engine.calendars import required_resources
from formal_benchmark.common import execute_assignment, export_feedback
from model import FactoryAssignment, feasible_factories_by_order
from validation.consistency import check_schedule

VERSION='f6-cdr-v1'
DEFINITIONS={
    'CDR1':dict(allocation='MLF',stage='FIFO',alternative='SPT'),
    'CDR2':dict(allocation='MLF',stage='MOR',alternative='ECT'),
    'CDR3':dict(allocation='ECF',stage='MWKR',alternative='ECT'),
}

def id_key(value):
    """Natural ID order: F2 precedes F10, with exact text as last tie-break."""
    return tuple((0,int(x)) if x.isdigit() else (1,x) for x in re.split(r'(\d+)',value))+( (2,value), )

def ready_time(stage, orders, records):
    return max([orders[stage.order_id].release_time]+[records[p]['end'] for p in stage.predecessors])

def order_remaining(instance, statuses, records, now):
    """Count each stage once (not each DAG path), include running remainder."""
    minimum={s.id:min(q.duration for q in instance.alternatives if q.stage_id==s.id) for s in instance.stages}
    out={o.id:dict(count=0,work=0) for o in instance.orders}
    for s in instance.stages:
        state=statuses[s.id]
        if state=='COMPLETED': continue
        out[s.order_id]['count']+=1
        out[s.order_id]['work']+=max(0,records[s.id]['end']-now) if state=='RUNNING' else minimum[s.id]
    return out

def stage_priority(stage, stage_rule, orders, records, remaining):
    ready=ready_time(stage,orders,records)
    tail=(ready,id_key(stage.order_id),id_key(stage.id))
    if stage_rule=='FIFO': return tail
    if stage_rule=='MOR': return (-remaining[stage.order_id]['count'],)+tail
    if stage_rule=='MWKR': return (-remaining[stage.order_id]['work'],)+tail
    raise ValueError('Unknown stage rule')

def ect_estimates(instance, stage, now, ready, occupations, legal_ids):
    """All qualified alternatives, using currently reserved common resources.

    EventEnv only reserves STARTs at now (no future reservations). Thus max
    active end over the exact required resource union is its earliest common
    available time. End==now is free, consistent with half-open calendars.
    """
    available={}
    for occupation in occupations:
        if occupation.end>now:
            available[occupation.resource]=max(available.get(occupation.resource,now),occupation.end)
    out=[]
    for q in instance.alternatives:
        if q.stage_id!=stage.id: continue
        keys=required_resources(stage,q)
        start=max([now,ready]+[available.get(k,now) for k in keys])
        if start+q.duration>instance.time_upper_bound: continue
        out.append(dict(alternative_id=q.id,mode=q.mode,start=start,end=start+q.duration,
                        duration=q.duration,immediate=q.id in legal_ids,
                        resources=[asdict(k) for k in keys]))
    return sorted(out,key=lambda x:(x['end'],not x['immediate'],id_key(x['alternative_id'])))

def choose_action(env, stage_rule, resource_rule):
    inst=env._instance  # read-only reference to the EventEnv's validated input
    legal=env.get_legal_actions();starts=[a for a in legal if isinstance(a,StartAction)]
    waits=[a for a in legal if isinstance(a,WaitAction)]
    if not starts:
        if not waits: raise RuntimeError('Unfinished rule schedule has no legal action')
        return waits[0],dict(reason='no_legal_START',active_wait=False)
    snap=env.snapshot();records={r['stage_id']:r for r in snap['records']}
    stages={s.id:s for s in inst.stages};orders={o.id:o for o in inst.orders}
    remaining=order_remaining(inst,snap['statuses'],records,env.now)
    ready_ids={a.stage_id for a in starts}
    ranked=sorted(ready_ids,key=lambda sid:stage_priority(stages[sid],stage_rule,orders,records,remaining))
    sid=ranked[0];choices=[a for a in starts if a.stage_id==sid]
    alts={q.id:q for q in inst.alternatives}
    detail=dict(stage_id=sid,ranked_stages=ranked,order_remaining=remaining,
                ready_time=ready_time(stages[sid],orders,records),active_wait=False)
    if resource_rule=='SPT':
        pick=min(choices,key=lambda a:(alts[a.alternative_id].duration,id_key(a.alternative_id)))
        return pick,dict(detail,reason='SPT')
    if resource_rule!='ECT': raise ValueError('Unknown resource rule')
    estimates=ect_estimates(inst,stages[sid],env.now,detail['ready_time'],
                            env.get_resource_occupations(),{a.alternative_id for a in choices})
    best=estimates[0];immediate=min(x['end'] for x in estimates if x['immediate'])
    detail.update(ect_estimates=estimates,selected_alternative=best['alternative_id'],immediate_best_end=immediate)
    if best['immediate']:
        return next(a for a in choices if a.alternative_id==best['alternative_id']),dict(detail,reason='ECT_START')
    if best['end']>=immediate or not waits: raise RuntimeError('ECT WAIT must strictly improve current completion and have a future event')
    detail.update(active_wait=True,reason='ECT_WAIT_strictly_better')
    return waits[0],detail

def run_local(instance, stage_rule, resource_rule):
    env=EventEnv(instance);decisions=[]
    for _ in range(3*len(instance.stages)+len(instance.orders)+4):
        if env.terminated: break
        before=env.now;action,detail=choose_action(env,stage_rule,resource_rule)
        env.step(action)
        decisions.append(dict(time=before,next_time=env.now,kind='START' if isinstance(action,StartAction) else 'WAIT',
                              alternative_id=getattr(action,'alternative_id',None),**detail))
    if not env.terminated: raise RuntimeError('CDR did not complete')
    check_schedule(instance,env.get_schedule()).require_valid()
    return dict(_env=env,decisions=decisions,lower_policy=f'{stage_rule}+{resource_rule}')

def mlf_assignment(instance, feasible):
    loads={f.id:0 for f in instance.factories};assigned={};log=[]
    for order in instance.orders:
        rows=[]
        for fid in sorted(feasible[order.id],key=id_key):
            work=sum(min(q.duration for q in instance.alternatives if q.stage_id==s.id and q.factory_id==fid)
                     for s in instance.stages if s.order_id==order.id)
            rows.append(dict(factory=fid,current_load=loads[fid],order_work=work,after_load=loads[fid]+work))
        best=min(rows,key=lambda r:(r['after_load'],id_key(r['factory'])))
        fid=best['factory'];assigned[order.id]=fid;loads[fid]=best['after_load']
        log.append(dict(order=order.id,factory=fid,candidates=rows,assigned_prefix=dict(assigned)))
    return FactoryAssignment(tuple(assigned.items())),log

def run_rule(instance, name):
    if name not in DEFINITIONS: raise ValueError('Unknown CDR')
    rules=DEFINITIONS[name];compiled=FactoryCoordinator(instance).compiled
    feasible=feasible_factories_by_order(compiled);cache={};trial_log=[];local_runs=0;hits=0
    def cached(projected):
        nonlocal local_runs,hits
        key=projected.digest
        if key in cache: hits+=1
        else:
            cache[key]=run_local(projected,rules['stage'],rules['alternative']);local_runs+=1
        return dict(cache[key])  # common.execute_assignment pops _env from the copy
    if rules['allocation']=='MLF':
        assignment,allocation_log=mlf_assignment(instance,feasible)
    else:
        assigned={};current={f.id:0 for f in instance.factories};allocation_log=[]
        for order in instance.orders:
            candidates=[]
            for fid in sorted(feasible[order.id],key=id_key):
                proposed=dict(assigned);proposed[order.id]=fid
                projected=project_factory(instance,FactoryAssignment(tuple(proposed.items())),fid)
                result=cached(projected);cmax=result['_env'].now
                global_after=max([cmax]+[v for f,v in current.items() if f!=fid])
                row=dict(factory=fid,factory_Cmax=cmax,system_Cmax=global_after,
                         projected_orders=[o.id for o in projected.orders],projected_digest=projected.digest)
                candidates.append(row)
                trial_log.append(dict(order=order.id,**row,schedule=result['_env'].get_schedule().to_dict()))
            best=min(candidates,key=lambda r:(r['system_Cmax'],r['factory_Cmax'],id_key(r['factory'])))
            assigned[order.id]=best['factory'];current[best['factory']]=best['factory_Cmax']
            allocation_log.append(dict(order=order.id,factory=best['factory'],candidates=candidates,assigned_prefix=dict(assigned)))
        assignment=FactoryAssignment(tuple(assigned.items()))
    result=export_feedback(execute_assignment(instance,assignment,cached))
    result.update(algorithm=name,rule_version=VERSION,allocation_decisions=allocation_log,trial_log=trial_log,
                  trial_executions=local_runs,local_cache_hits=hits)
    return result

def run_cdr1(instance): return run_rule(instance,'CDR1')
def run_cdr2(instance): return run_rule(instance,'CDR2')
def run_cdr3(instance): return run_rule(instance,'CDR3')
