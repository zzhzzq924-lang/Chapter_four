"""F9 controlled joint selection; existing F8 PPO/MAPPO and real EventEnv only."""
from pathlib import Path
from dataclasses import replace
from collections import Counter
import argparse,copy,csv,gzip,json,time,traceback,random
import numpy as np
import torch
from model import generate_instance,save_instance,load_instance
from allocation.coordinator import project_factory
from .f7_data import ROOT,write,semantic,allocation,feasible_schedule,config
from .f1_data import _recipe
from . import f7_runtime as rt
from upper.f7_gae import F7Memory
from upper.io import seed_everything
from .unified import sha256,check_result
from diagnostics.run_actor_coordination_diagnosis import models
from .algorithms.dispatching_rules import run_cdr3

OUT=ROOT/'reports/P4_C04_F9_JOINT_ALTERNATING'
CFG=ROOT/'configs/f9_joint.json'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def gz(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(p,'wt',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
def table(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def group(k):return ('simple','medium','complex')[k%3]
def projections(inst):
    from itertools import combinations
    from model import feasible_factories_by_order,FactoryAssignment
    feasible=feasible_factories_by_order(inst);out={semantic(inst)}
    for f in inst.factories:
        eligible=[o.id for o in inst.orders if f.id in feasible[o.id]]
        for n in range(1,len(eligible)+1):
            for selected in combinations(eligible,n):
                local=project_factory(inst,FactoryAssignment(tuple((o,f.id) for o in selected)),f.id)
                out.add(semantic(local))
    return out
def gate(candidate,accepted,initial,tolerance):
    return candidate['mean']<accepted['mean']-1e-9 and all(candidate['groups'][g]<=min(accepted['groups'][g],initial['groups'][g])*(1+tolerance)+1e-9 for g in candidate['groups'])

def prepare():
    c=read(CFG);OUT.mkdir(exist_ok=True)
    if not (OUT/'structural_audit.json').exists():raise ValueError('Existing structural audit required')
    if (OUT/'protocol.json').exists():
        p=read(OUT/'protocol.json')
        if p['config']!=c or p['config_sha']!=sha256(CFG):raise ValueError('Protocol changed')
        for r in p['data']:
            if sha256(OUT/r['path'])!=r['sha256']:raise ValueError('Data changed')
        return p
    # Read frozen exclusion identities, never historical test outcomes.
    forbidden=set(read(ROOT/'reports/P4_C04_F8_RP3_FACTORIAL_DATA/isolation_audit.json')['forbidden_semantics'])
    for rows in read(OUT/'structural_audit.json')['sources'].values():forbidden.update(r['semantic'] for r in rows)
    seen=set(forbidden);rows=[];rejections=[]
    for split,count,offset in [('train',c['train_parents'],0),('validation',c['validation_parents'],100000),('test',c['test_parents'],200000)]:
        for n in range(count):
            recipe=_recipe(n);recipe['orders']=(4,6,8)[n%3];recipe['stages_per_order']=3+n%4
            for attempt in range(500):
                seed=c['data_seed']+offset+n*500+attempt
                try:
                    inst=generate_instance(recipe,seed)
                    inst=replace(inst,id=f'f9_{split}_{n:02d}',orders=tuple(replace(o,release_time=(i%3)*3 if n%2 else 0) for i,o in enumerate(inst.orders)))
                    h=semantic(inst)
                    if h in seen:raise ValueError('Semantic duplicate')
                    # Enumerate all nonempty eligible single-factory subsets up to training size.
                    projected=projections(inst)
                    if projected&seen:raise ValueError('Projection semantic overlap')
                    if split!='test':
                        for f in inst.factories:
                            local=project_factory(inst,allocation(inst,'round_robin'),f.id)
                            if local:feasible_schedule(local)
                    # Test structure frozen here; do not execute test schedules before selection.
                    seen.update(projected);seen.add(h);path=OUT/f'data/{split}/{inst.id}.json';save_instance(inst,path)
                    rows.append(dict(id=inst.id,path=path.relative_to(OUT).as_posix(),sha256=sha256(path),semantic=h,
                        split=split,group=group(n),seed=seed,attempts=attempt+1,config=recipe))
                    break
                except Exception as e:
                    rejections.append(dict(split=split,index=n,attempt=attempt,seed=seed,reason=str(e)))
            else:
                write(OUT/'data_failure.json',dict(rejections=rejections));raise RuntimeError('500 data attempts exhausted')
    p=dict(config=c,config_sha=sha256(CFG),data=rows,rejections=rejections,test_locked=True,
           exclusions='historical frozen parent/projection semantic metadata plus all new split eligible projections')
    write(OUT/'protocol.json',p);return p

def bank(p,split):return [(r,load_instance(OUT/r['path'])) for r in p['data'] if r['split']==split]
def system(u,l,inst,**kw):return rt.upper_rollout(u,l,inst,rt.tensor_hash(l.policy),**kw)
def validate(u,l,p,d):
    values=[]
    with rt.preserve_rng(),torch.inference_mode():
        for r,inst in bank(p,'validation'):
            result=system(u,l,inst);check_result(inst,result);values.append(dict(instance=inst.id,group=r['group'],Cmax=result['Cmax']))
            gz(d/f'{inst.id}.json.gz',result)
    return dict(mean=float(np.mean([r['Cmax'] for r in values])),groups={g:float(np.mean([r['Cmax'] for r in values if r['group']==g])) for g in ('simple','medium','complex')},instances=values)
def initialized(seed):
    agents=[]
    for layer in ('upper','lower'):
        a=rt.make_agent(layer);source=rt.source_upper(seed) if layer=='upper' else rt.source_lower(seed)
        raw=torch.load(source,map_location='cpu',weights_only=True)
        a.policy.load_state_dict(raw['weights'],strict=True);a.policy_old.load_state_dict(raw['weights'],strict=True)
        if layer=='lower':a.optimizer=torch.optim.Adam(a.policy.parameters(),lr=read(CFG)['lower_lr'],betas=tuple(config('lower')['betas']))
        agents.append(a)
    return agents

def train(seed,p):
    c=p['config'];d=OUT/f'training/{seed}';d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists():return read(d/'complete.json')
    seed_everything(seed);u,l=initialized(seed);initial=validate(u,l,p,d/'initial_validation');accepted=initial
    for layer,a in [('upper',u),('lower',l)]:rt.save_agent(a,d/f'initial_{layer}.pt',layer)
    log=[];episodes=[];start=time.perf_counter();rounds=[]
    for round_no in range(1,c['max_rounds']+1):
        round_start=accepted['mean']
        # Real current-upper allocations create the exact local training resource/DAG states.
        locals_=[];local_seen=set()
        with torch.inference_mode():
            for _,inst in bank(p,'train'):
                result=system(u,l,inst);assignment=__import__('formal_benchmark.common',fromlist=['schedule_from_dict']).schedule_from_dict(result['schedule']).assignments
                gz(d/f'round_{round_no}/projection_sources/{inst.id}.json.gz',result)
                for f in inst.factories:
                    local=project_factory(inst,assignment,f.id)
                    if local and semantic(local) not in local_seen:
                        local_seen.add(semantic(local));locals_.append(local)
                        save_instance(local,d/f'round_{round_no}/local_train/{len(locals_):03d}.json')
        if not locals_:raise RuntimeError('Empty actual allocation local training bank')
        for phase,agent,budget,interval,cadence in [('A',l,c['lower_physical'],c['lower_validation'],c['lower_update']),('B',u,c['upper_episodes'],c['upper_validation'],c['upper_update'])]:
            layer='lower' if phase=='A' else 'upper';frozen=u if phase=='A' else l;frozen_sha=rt.tensor_hash(frozen.policy)
            accepted_weights=copy.deepcopy(agent.policy.state_dict());accepted_optimizer=copy.deepcopy(agent.optimizer.state_dict())
            memory=F7Memory();point=0;episode=0;next_update=cadence;next_val=interval
            while point<budget:
                if phase=='A':
                    inst=locals_[episode%len(locals_)];result=rt.local_rollout(agent,inst,True,memory,episode)
                    point+=result['counts']['physical'];Cmax=result['_env'].now
                    schedule=result['_env'].get_schedule();from validation.consistency import check_schedule
                    check_schedule(inst,schedule).require_valid()
                    raw=dict(schedule=schedule.to_dict(),decisions=result['decisions'],reward_audit=result['reward_audit'])
                else:
                    inst=bank(p,'train')[episode%c['train_parents']][1];raw=system(agent,l,inst,training=True,memory=memory,episode_id=episode);point+=1;Cmax=raw['Cmax']
                gz(d/f'round_{round_no}/{phase}/episodes/{episode:05d}.json.gz',raw)
                episodes.append(dict(seed=seed,round=round_no,phase=phase,episode=episode,point=point,Cmax=Cmax))
                episode+=1
                due=point>=next_val or point>=budget
                update=None
                if point>=next_update or due:
                    update=agent.update(memory);memory=F7Memory();next_update=(point//cadence+1)*cadence
                    write(d/f'round_{round_no}/{phase}/updates/{point:06d}.json',update)
                    torch.save(dict(policy=agent.policy.state_dict(),policy_old=agent.policy_old.state_dict(),optimizer=agent.optimizer.state_dict(),rng=rt.rng_state(),point=point,episode=episode),d/f'round_{round_no}/{phase}/resume.pt')
                if due:
                    path=d/f'round_{round_no}/{phase}/candidate_{point:06d}.pt';rt.save_agent(agent,path,layer)
                    score=validate(u,l,p,d/f'round_{round_no}/{phase}/validation/{point:06d}')
                    ok=gate(score,accepted,initial,c['group_regression_tolerance'])
                    log.append(dict(round=round_no,phase=phase,point=point,score=score,accepted=ok,
                        reason='strict joint improvement and group protection passed' if ok else 'mean not improved or protected group exceeded 2% tolerance',
                        candidate_sha=sha256(path),upper_sha=rt.tensor_hash(u.policy),lower_sha=rt.tensor_hash(l.policy)))
                    if ok:accepted=score;accepted_weights=copy.deepcopy(agent.policy.state_dict());accepted_optimizer=copy.deepcopy(agent.optimizer.state_dict())
                    else:
                        agent.policy.load_state_dict(accepted_weights);agent.policy_old.load_state_dict(accepted_weights);agent.optimizer.load_state_dict(accepted_optimizer)
                    write(d/'selection.json',log);next_val=(point//interval+1)*interval
                if rt.tensor_hash(frozen.policy)!=frozen_sha:raise ValueError('Frozen layer changed')
            rt.save_agent(agent,d/f'round_{round_no}/{phase}/accepted.pt',layer)
            print(f'F9 {seed} round={round_no} phase={phase} budget={point} accepted_Cmax={accepted["mean"]}',flush=True)
        gain=(round_start-accepted['mean'])/round_start;rounds.append(dict(round=round_no,gain=gain,Cmax=accepted['mean']))
        if gain<c['second_round_minimum_improvement']:break
    for layer,a in [('upper',u),('lower',l)]:rt.save_agent(a,d/f'best_{layer}.pt',layer)
    table(d/'episodes.csv',episodes)
    result=dict(seed=seed,initial=initial,accepted=accepted,rounds=rounds,selection=log,seconds=time.perf_counter()-start,
                upper_sha=sha256(d/'best_upper.pt'),lower_sha=sha256(d/'best_lower.pt'),test_used=False)
    write(d/'complete.json',result);return result

def evaluate(p):
    c=p['config'];rows=[]
    for seed in c['seeds']:
        receipt=read(OUT/f'training/{seed}/complete.json')
        upper,lower,inventory=models(seed)
        upper['F9']=rt.load_agent(OUT/f'training/{seed}/best_upper.pt','upper');lower['F9']=rt.load_agent(OUT/f'training/{seed}/best_lower.pt','lower')
        if receipt['upper_sha']!=sha256(OUT/f'training/{seed}/best_upper.pt') or receipt['lower_sha']!=sha256(OUT/f'training/{seed}/best_lower.pt'):raise ValueError('Final selection changed')
        for r,inst in bank(p,'test'):
            for name in ('GA','DE','CDR3','F4','F8','RP3','F9'):
                if name=='CDR3' and seed!=c['seeds'][0]:continue
                path=OUT/f'test/{seed}/{name}/{inst.id}.json.gz';start=time.perf_counter()
                if path.exists():
                    with gzip.open(path,'rt',encoding='utf8') as f:obj=json.load(f)
                else:
                    if name in ('GA','DE'):
                        mod=__import__('formal_benchmark.algorithms.'+name.lower(),fromlist=['search']);obj=mod.search(inst,seed,population=24,generations=20);result=obj['result']
                    elif name=='CDR3':result=run_cdr3(inst);obj=dict(result=result)
                    else:
                        with torch.inference_mode():result=system(upper[name],lower[name],inst)
                        obj=dict(result=result)
                    obj.update(seed=seed,algorithm=name,instance=inst.id,instance_sha=r['sha256'],seconds=time.perf_counter()-start);gz(path,obj)
                check_result(inst,obj['result']);rows.append(dict(seed=seed,algorithm=name,instance=inst.id,group=r['group'],Cmax=obj['result']['Cmax'],seconds=obj['seconds'],legal=True))
                table(OUT/'test_results.csv',rows)
        for e in inventory:
            if sha256(ROOT/e['path'])!=e['sha256']:raise ValueError('Historical model changed')
    summary=[dict(algorithm=name,n=len(v:=[r for r in rows if r['algorithm']==name]),mean=float(np.mean([r['Cmax'] for r in v])),std=float(np.std([r['Cmax'] for r in v])),legal=len(v)) for name in ('GA','DE','CDR3','F4','F8','RP3','F9')]
    write(OUT/'summary.json',summary);table(OUT/'comparison.csv',summary)

def main():
    a=argparse.ArgumentParser();a.add_argument('--all',action='store_true');a.add_argument('--prepare',action='store_true');args=a.parse_args()
    p=prepare()
    if args.all:
        baseline=[]
        for seed in p['config']['seeds']:
            u,l,_=models(seed)
            for name in ('F4','F8','RP3'):
                baseline.append(dict(seed=seed,algorithm=name,**validate(u[name],l[name],p,OUT/f'validation_baselines/{seed}/{name}')))
        write(OUT/'validation_baselines.json',baseline)
        rules=[]
        for r,inst in bank(p,'validation'):
            result=run_cdr3(inst);check_result(inst,result);gz(OUT/f'validation_baselines/CDR3/{inst.id}.json.gz',result)
            rules.append(dict(instance=inst.id,Cmax=result['Cmax']))
        write(OUT/'validation_cdr3.json',rules)
        for seed in p['config']['seeds']:train(seed,p)
        write(OUT/'test_unlock.json',dict(protocol_sha=sha256(OUT/'protocol.json'),selections={str(s):sha256(OUT/f'training/{s}/complete.json') for s in p['config']['seeds']}))
        evaluate(p)
if __name__=='__main__':
    try:main()
    except BaseException:
        OUT.mkdir(exist_ok=True);write(OUT/'failure.json',dict(traceback=traceback.format_exc()));raise
