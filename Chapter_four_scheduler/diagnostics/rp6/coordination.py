"""Diagnostic order intervention and shared-resource first-mover experiments."""
from __future__ import annotations
from collections import defaultdict
import csv
import time

from formal_benchmark.unified import jsonl, write, append, sha256
from diagnostics.rp6.protocol import OUT, RP3, ARMS, SEEDS, freeze, get_case, get_policy
from diagnostics.rp6.replay import make_env, replay, finish, canonical, fingerprint, action_index
from diagnostics.rp6.action import resource_set


def order_probe(*,smoke=False):
    manifest=freeze(); dest=OUT/'smoke' if smoke else OUT
    target=dest/'station_order_comparison.csv'
    if target.exists():raise FileExistsError(target)
    rows=[]; detailed=[]
    cases=manifest['cases'][:1] if smoke else manifest['cases']
    for case in cases:
        _,_,locals=get_case(case)
        first=next(iter(locals.values()))
        policies={(arm,seed):get_policy(arm,seed,first,manifest)
                  for arm in ARMS for seed in (SEEDS[:1] if smoke else SEEDS)}
        for seed in (SEEDS[:1] if smoke else SEEDS):
            for fid,local in locals.items():
                for arm in ARMS:
                    pol=policies[arm,seed]
                    for mode in ('B0','B1','B2','B3'):
                        env=make_env(local,arm,mode,manifest['order_random_seed']+seed)
                        r=finish(env,pol)
                        dt=sum(d['dt'] for d in r['decisions'] if d['action_kind']=='PASS' and
                               any(d['mask'][1:]))
                        robots=[o for o in r['occupations'] if o['resource']['kind']=='ROBOT']
                        util=sum(o['end']-o['start'] for o in robots)/max(1,r['Cmax']*len(local.robots))
                        row=dict(split=case['split'],instance=case['instance'],assignment=case['assignment'],
                                 factory=fid,seed=seed,arm=arm,order=mode,Cmax=r['Cmax'],
                                 valid=r['valid'],active_wait_time=dt,
                                 PASS=sum(d['action_kind']=='PASS' for d in r['decisions']),
                                 robot_utilization=util,
                                 first_station=r['order_history'][0][0],
                                 wall_seconds=r['wall_seconds'],
                                 micro_steps=r['micro_steps'],physical_steps=r['physical_steps'])
                        rows.append(row)
                        detailed.append(row|dict(order_history=r['order_history'],schedule=r['schedule'],
                                                 decisions=r['decisions'],events=r['events'],
                                                 occupations=r['occupations']))
    with target.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for x in detailed:append(dest/'station_order_runs.jsonl.gz',x)
    write(dest/'station_order_audit.json',dict(systems=len(rows),all_valid=all(r['valid'] for r in rows),
                                               modes=sorted({r['order'] for r in rows})))
    return rows


def _priority_branch(local,row,pair,which,policy):
    env=replay(local,'quality_continue',row['prefix'])
    if fingerprint(env)!=row['fingerprint']:raise AssertionError('Priority replay drift')
    target=pair[which]
    forced=[];limit=len(env.turn_order)
    for _ in range(limit):
        if env.agent_id==target['station_id']:
            break
        if not env.action_mask()[0]:
            raise ValueError('Earlier PASS forbidden by safety mask')
        move=canonical(env,0);env.step(0);forced.append(move)
    else:raise ValueError('Target station not in current round suffix')
    action=target|dict(kind='START')
    n=action_index(env,action)
    before={x.alternative_id for x in env.event_env.get_legal_actions()
            if hasattr(x,'alternative_id')}
    move=canonical(env,n);env.step(n);forced.append(move)
    after={x.alternative_id for x in env.event_env.get_legal_actions()
           if hasattr(x,'alternative_id')}
    result=finish(env,policy)
    return dict(forced=forced,blocked_alternatives=sorted(before-after),result=result)


def conflict_probe(*,smoke=False):
    m=freeze();dest=OUT/'smoke' if smoke else OUT
    target=dest/'resource_conflict_cases.jsonl.gz'
    if target.exists():raise FileExistsError(target)
    rows=[r for r in jsonl(dest/'selected_states.jsonl.gz') if r['kind']=='conflict']
    if smoke:rows=rows[:2]
    outcomes=[];errors=[]
    for row in rows:
        case=next(c for c in m['cases'] if c['instance']==row['instance'] and c['assignment']==row['assignment'])
        local=get_case(case)[2][row['factory']]
        policy=get_policy(ARMS[0],row['seed'],local,m)
        env=replay(local,ARMS[0],row['prefix'])
        order={k:n for n,k in enumerate(env.turn_order[env.cursor:])}
        pairs=[p for p in row['contention'] if p['first']['station_id'] in order and
               p['second']['station_id'] in order]
        if not pairs:
            errors.append(dict(state_id=row['state_id'],reason='No same-round future pair'))
            continue
        pair=sorted(pairs,key=lambda p:(min(order[p['first']['station_id']],order[p['second']['station_id']]),
                                         p['first']['alternative_id'],p['second']['alternative_id']))[0]
        first='first' if order[pair['first']['station_id']]<order[pair['second']['station_id']] else 'second'
        second='second' if first=='first' else 'first'
        try:
            a=_priority_branch(local,row,pair,first,policy)
            b=_priority_branch(local,row,pair,second,policy)
        except ValueError as e:
            errors.append(dict(state_id=row['state_id'],reason=str(e),pair=pair))
            continue
        record=dict(state_id=row['state_id'],case={k:row[k] for k in
                    ('split','instance','assignment','factory','seed','prefix_steps')},
                    fingerprint=row['fingerprint'],pair=pair,original_first=first,
                    original=a,alternate=b,
                    L_coord=a['result']['Cmax']-min(a['result']['Cmax'],b['result']['Cmax']))
        append(target,record);outcomes.append(record)
    write(dest/'conflict_audit.json',dict(available_states=len(rows),valid_pairs=len(outcomes),
                                         skipped=errors,
                                         positive_loss=sum(r['L_coord']>0 for r in outcomes)))
    return outcomes


def d3qn_probe(*,smoke=False):
    from formal_benchmark.algorithms.d3qn import Agent
    from formal_benchmark.decoders.d3qn_env import LowerEnv,LOWER_FEATURES
    from engine import StartAction,WaitAction
    m=freeze();dest=OUT/'smoke' if smoke else OUT
    target=dest/'d3qn_probe.jsonl.gz'
    if target.exists():raise FileExistsError(target)
    rows=list(jsonl(dest/'selected_states.jsonl.gz'))
    if smoke:rows=rows[:2]
    agents={};completed=0;blocked=[]
    for row in rows:
        try:
            path=RP3/f'd3qn_seed_{row["seed"]}/lower/best.pt'
            if not path.exists():raise FileNotFoundError(str(path))
            if row['seed'] not in agents:agents[row['seed']]=Agent.load(path)
            agent=agents[row['seed']]
            if agent.config['feature_dim']!=len(LOWER_FEATURES):raise ValueError('D3QN feature mismatch')
            case=next(c for c in m['cases'] if c['instance']==row['instance'] and c['assignment']==row['assignment'])
            local=get_case(case)[2][row['factory']]
            station=replay(local,ARMS[0],row['prefix'])
            env=LowerEnv(local,agent.config['capacity'])
            env.event_env.reset(local)
            env.event_env.reset(local)  # match diagnostic station reset version
            for d in station.decisions:
                if d['action_kind']=='START':
                    env.event_env.step(StartAction(d['stage_id'],d['alternative_id'],env.event_env.state_version))
                if d['global_advance']:
                    env.event_env.step(WaitAction(env.event_env.state_version))
            physical=lambda e: {k:v for k,v in e.snapshot().items() if k!='events'}
            if physical(env.event_env)!=physical(station.event_env):
                raise AssertionError('D3QN same-physical-state replay mismatch')
            observation=env.observation();n=agent.act(observation,0.)
            d3qn_action=(dict(kind='WAIT') if n==0 else
                         dict(kind='START',stage_id=env.qs[n-1].stage_id,
                              alternative_id=env.qs[n-1].id,station_id=env.qs[n-1].station_id))
            all_starts={env.qs[j-1].id for j in range(1,len(env.qs)+1) if observation['mask'][j]}
            station_starts={q.id for j,q in enumerate(station.candidates[station.agent_id],1)
                            if station.action_mask()[j]}
            append(target,dict(state_id=row['state_id'],d3qn_checkpoint_sha=sha256(path),
                               same_physical_state=True,d3qn_action=d3qn_action,
                               mappo_first_action=next(x for x in row['a']['legal']
                                                       if x['index']==row['a']['action']),
                               d3qn_legal_start_count=len(all_starts),
                               first_station_start_count=len(station_starts),
                               out_of_first_station=sorted(all_starts-station_starts),
                               d3qn_scale=env.scale,mappo_scale=station.reward_scale))
            completed+=1
        except (ValueError,FileNotFoundError,AssertionError,IndexError) as e:
            blocked.append(dict(state_id=row['state_id'],reason=str(e)))
    write(dest/'d3qn_audit.json',dict(states=len(rows),compatible=completed,blocked=blocked,
                                      statement='Action coverage only; Q-values and PPO probabilities are not commensurate'))
    return completed


def d3qn_action_counterfactual(*,smoke=False):
    """Conditionally execute a D3QN START with legal earlier PASS, then frozen A suffix."""
    m=freeze();dest=OUT/'smoke' if smoke else OUT
    target=dest/'d3qn_action_counterfactual.jsonl.gz'
    if target.exists():raise FileExistsError(target)
    probes=list(jsonl(dest/'d3qn_probe.jsonl.gz'))
    selected={x['state_id']:x for x in jsonl(dest/'selected_states.jsonl.gz')}
    cf={}
    for r in jsonl(dest/'action_counterfactual.jsonl.gz'):
        if r['a_choice']:cf[r['state_id']]=r
    complete=0;blocked=[]
    for p in probes:
        state=p['state_id'];d=p['d3qn_action']
        if d['kind']!='START':
            blocked.append(dict(state_id=state,reason='D3QN chose global WAIT; MAPPO PASS is not equivalent'))
            continue
        row=selected[state]
        case=next(c for c in m['cases'] if c['instance']==row['instance'] and c['assignment']==row['assignment'])
        local=get_case(case)[2][row['factory']]
        env=replay(local,ARMS[0],row['prefix'])
        suffix=env.turn_order[env.cursor:]
        if d['station_id'] not in suffix:
            blocked.append(dict(state_id=state,reason='Selected station already passed in current round'))
            continue
        prior=[]
        try:
            while env.agent_id!=d['station_id']:
                if not env.action_mask()[0]:
                    raise ValueError('Earlier PASS blocked by station safety mask')
                prior.append(canonical(env,0));env.step(0)
            index=action_index(env,d)
            prior.append(canonical(env,index));env.step(index)
            result=finish(env,get_policy(ARMS[0],row['seed'],local,m))
        except ValueError as e:
            blocked.append(dict(state_id=state,reason=str(e)))
            continue
        append(target,dict(state_id=state,d3qn_action=d,forced_prefix=prior,
                           A_original_Cmax=cf[state]['result']['Cmax'],
                           D3QN_action_common_A_suffix_Cmax=result['Cmax'],
                           delta=result['Cmax']-cf[state]['result']['Cmax'],
                           result=result))
        complete+=1
    write(dest/'d3qn_action_cf_audit.json',dict(states=len(probes),comparable=complete,
        blocked=blocked,scope='conditional action only; no D3QN policy suffix, no raw Q/probability comparison'))
    return complete
