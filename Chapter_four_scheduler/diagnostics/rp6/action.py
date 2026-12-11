"""Same-prefix greedy disagreement and real EventEnv action counterfactuals."""
from __future__ import annotations
from collections import defaultdict
import itertools
import json
import numpy as np
import torch

from engine.calendars import required_resources
from formal_benchmark.unified import append, read, write, jsonl
from diagnostics.rp6.protocol import OUT, ARMS, SEEDS, freeze, get_case, get_policy
from diagnostics.rp6.replay import (make_env, replay, finish, decision, canonical,
                                     fingerprint, environment_state, action_index)


def resource_set(env, action):
    q = next(q for q in env.candidates[action['station_id']]
             if q.id == action['alternative_id'])
    s = env.stages[q.stage_id]
    return {(k.kind,k.id) for k in required_resources(s,q) if k.kind != 'STATION'}


def contention(env):
    starts = []
    legal = env.event_env.get_legal_actions()
    for a in legal:
        if not hasattr(a,'alternative_id'):
            continue
        q = env.event_env._alternatives[a.alternative_id]
        starts.append(dict(station_id=q.station_id,stage_id=q.stage_id,
                           alternative_id=q.id))
    pairs = []
    for a,b in itertools.combinations(starts,2):
        if a['station_id'] == b['station_id'] or a['stage_id'] == b['stage_id']:
            continue
        overlap = sorted(resource_set(env,a) & resource_set(env,b))
        if overlap:
            pairs.append(dict(first=a,second=b,shared_resources=overlap))
    return pairs


def _policy_cache(manifest, instance):
    return {(arm,seed):get_policy(arm,seed,instance,manifest)
            for arm in ARMS for seed in SEEDS}


def _divergence(local, pa, pb):
    a,b = make_env(local,ARMS[0]),make_env(local,ARMS[1])
    prefix = []
    while not a.terminated:
        if fingerprint(a) != fingerprint(b):
            raise AssertionError('A/B common physical state differs')
        da,db = decision(a,pa),decision(b,pb)
        ca,cb = canonical(a,da['action']),canonical(b,db['action'])
        if ca != cb:
            if sum(da['mask']) <= 1 or sum(db['mask']) <= 1:
                raise AssertionError('Forced-choice divergence')
            state = environment_state(a)
            sample = dict(found=True,prefix=list(prefix),prefix_steps=len(prefix),
                          fingerprint=fingerprint(a),state=state,
                          a=da,b=db,a_action=ca,b_action=cb,
                          contention=contention(a))
            aa=finish(a,pa); bb=finish(b,pb)
            sample['a_result']=aa;sample['b_result']=bb
            return sample
        a.step(da['action']);b.step(db['action']);prefix.append(ca)
    aa=finish(a,pa);bb=finish(b,pb)
    return dict(found=False,prefix_steps=len(prefix),fingerprint=fingerprint(a),
                a_result=aa,b_result=bb)


def _scan_states(local,pa,pb,meta):
    env=make_env(local,ARMS[0]); prefix=[]; pool=[]; counts=defaultdict(int)
    while not env.terminated:
        da=decision(env,pa); active=sum(da['mask'])>1
        if active:
            pairs=contention(env);kind='conflict' if pairs else 'control'
            counts[kind]+=1
            cap=2 if kind=='conflict' else 1
            if sum(x['kind']==kind for x in pool)<cap:
                twin=replay(local,ARMS[1],prefix)
                if fingerprint(env)!=fingerprint(twin):
                    raise AssertionError('Feature-version replay physical mismatch')
                db=decision(twin,pb)
                pool.append(meta|dict(kind=kind,prefix=list(prefix),prefix_steps=len(prefix),
                                      fingerprint=fingerprint(env),state=environment_state(env),
                                      a=da,b=db,contention=pairs))
        action=da['action'];prefix.append(canonical(env,action));env.step(action)
    env.result()
    return pool,dict(counts)


def _balanced(pool,kind,limit):
    by=defaultdict(list)
    for row in pool:
        if row['kind']==kind:by[row['instance']].append(row)
    ids=sorted(by)
    out=[]
    for k in itertools.count():
        take=False
        for ident in ids:
            if k<len(by[ident]):
                out.append(by[ident][k]);take=True
                if len(out)==limit:return out
        if not take:return out


def audit(*,smoke=False):
    m=freeze()
    dest=OUT/'smoke' if smoke else OUT
    target=dest/'first_divergence.jsonl.gz'
    if target.exists():raise FileExistsError(target)
    dest.mkdir(parents=True,exist_ok=True)
    selected_cases=m['cases'][:1] if smoke else m['cases']
    pool=[];counts=defaultdict(int);pair_count=0
    torch.set_num_threads(1)
    for ci,c in enumerate(selected_cases):
        _,_,local=get_case(c)
        first=next(iter(local.values()))
        policies=_policy_cache(m,first)
        for seed in (SEEDS[:1] if smoke else SEEDS):
            for fid,projected in local.items():
                pa,pb=policies[ARMS[0],seed],policies[ARMS[1],seed]
                meta=dict(split=c['split'],instance=c['instance'],assignment=c['assignment'],
                          factory=fid,seed=seed,projected_digest=projected.digest)
                d=_divergence(projected,pa,pb)
                append(target,meta|d)
                if d['found']: pair_count+=1
                p,n=_scan_states(projected,pa,pb,meta)
                pool.extend(p)
                for k,v in n.items():counts[k]+=v
        print('action audit',ci+1,'/',len(selected_cases),c['instance'],c['assignment'],flush=True)
    chosen=(_balanced(pool,'conflict',2 if smoke else 100)+
            _balanced(pool,'control',2 if smoke else 50))
    # Selection uses only state/instance/order, never rollout score.
    chosen.sort(key=lambda x:(x['split'],x['instance'],x['assignment'],x['seed'],x['factory'],x['prefix_steps']))
    for n,r in enumerate(chosen):
        r['state_id']=f'rp6_{n:04d}'
        append(dest/'selected_states.jsonl.gz',r)
    write(dest/'action_audit.json',dict(local_pairs=sum(len(get_case(c)[2]) for c in selected_cases)*
                                        (1 if smoke else len(SEEDS)),
                                        first_divergences=pair_count,
                                        eligible=dict(counts),pool=len(pool),
                                        selected_conflict=sum(x['kind']=='conflict' for x in chosen),
                                        selected_control=sum(x['kind']=='control' for x in chosen)))
    return chosen


def _candidate_indices(row,env):
    legal=np.flatnonzero(env.action_mask()).tolist()
    if len(legal)<=8:return legal
    chosen={row['a']['action'],row['b']['action']}
    if 0 in legal:chosen.add(0)
    start=sorted((n for n in legal if n>0),
                 key=lambda n:(env.candidates[env.agent_id][n-1].duration,n))
    if start:chosen.add(start[0])
    for n in legal:
        if len(chosen)>=8:break
        chosen.add(n)
    return sorted(chosen)


def counterfactual(*,smoke=False):
    m=freeze();dest=OUT/'smoke' if smoke else OUT
    target=dest/'action_counterfactual.jsonl.gz'
    if target.exists():raise FileExistsError(target)
    rows=list(jsonl(dest/'selected_states.jsonl.gz'))
    failures=[];count=0
    for ri,row in enumerate(rows):
        case=next(c for c in m['cases'] if c['instance']==row['instance'] and c['assignment']==row['assignment'])
        local=get_case(case)[2][row['factory']]
        pa=get_policy(ARMS[0],row['seed'],local,m)
        pb=get_policy(ARMS[1],row['seed'],local,m)
        env=replay(local,ARMS[0],row['prefix'])
        if fingerprint(env)!=row['fingerprint']:raise AssertionError('Counterfactual prefix drift')
        indices=_candidate_indices(row,env)
        for n in indices:
            forced=canonical(env,n)
            clone=replay(local,ARMS[0],row['prefix'])
            if fingerprint(clone)!=row['fingerprint']:raise AssertionError('Clone mismatch')
            if action_index(clone,forced)!=n:raise AssertionError('Illegal forced action')
            before={a.alternative_id for a in clone.event_env.get_legal_actions()
                    if hasattr(a,'alternative_id')}
            clone.step(n)
            after={a.alternative_id for a in clone.event_env.get_legal_actions()
                   if hasattr(a,'alternative_id')}
            result=finish(clone,pa)
            append(target,row['state_id'] and dict(state_id=row['state_id'],kind=row['kind'],
                       split=row['split'],instance=row['instance'],assignment=row['assignment'],
                       factory=row['factory'],seed=row['seed'],action=forced,
                       a_choice=n==row['a']['action'],b_choice=n==row['b']['action'],
                       a_prob=next((x['prob'] for x in row['a']['legal'] if x['index']==n),None),
                       b_prob=next((x['prob'] for x in row['b']['legal'] if x['index']==n),None),
                       legal_count=len(np.flatnonzero(env.action_mask())),sampled_count=len(indices),
                       blocked_alternatives=sorted(before-after),
                       prefix=row['prefix'],result=result))
            count+=1
        # Own-policy continuation is a sensitivity check, not a comparable common suffix.
        for arm,pol in ((ARMS[0],pa),(ARMS[1],pb)):
            n=row['a']['action'] if arm==ARMS[0] else row['b']['action']
            own=replay(local,arm,row['prefix'])
            forced=canonical(own,n);own.step(n)
            result=finish(own,pol)
            append(dest/'own_suffix.jsonl.gz',dict(state_id=row['state_id'],arm=arm,
                                                   action=forced,result=result))
        if (ri+1)%10==0:
            print('counterfactual',ri+1,'/',len(rows),'rollouts',count,flush=True)
    write(dest/'counterfactual_audit.json',dict(states=len(rows),rollouts=count,
                                                 failures=failures,cap=m['total_rollout_cap']))
    return count
