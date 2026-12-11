"""Frozen-policy reward, Critic and advantage diagnostics. No optimizer calls."""
from __future__ import annotations
from collections import defaultdict
import csv
import math
import statistics
import time

import numpy as np
import torch

from diagnostics.rp6.protocol import OUT, RP5, ARMS, SEEDS, freeze, get_case, get_policy
from diagnostics.rp6.replay import make_env, replay, finish, decision, canonical, action_index
from diagnostics.rp6.action import _candidate_indices
from formal_benchmark.unified import ROOT, jsonl, append, write
from lower.quality import QualityMemory
from lower.cross_warmstart import WarmMemory
from lower.train import run_episode
from upper.ppo import frozen_active_advantages


def _state_source(row,manifest):
    case=next(c for c in manifest['cases'] if c['instance']==row['instance'] and
              c['assignment']==row['assignment'])
    return get_case(case)[2][row['factory']]


def mc_critic(*,smoke=False):
    m=freeze();dest=OUT/'smoke' if smoke else OUT
    target=dest/'critic_mc.jsonl.gz'
    if target.exists():raise FileExistsError(target)
    states=list(jsonl(dest/'selected_states.jsonl.gz'))
    groups={k:[r for r in states if r['kind']==k] for k in ('conflict','control')}
    if smoke:
        chosen=groups['conflict'][:1]+groups['control'][:1]
    else:
        chosen=[]
        for kind in ('conflict','control'):
            train=[r for r in groups[kind] if r['split']=='train']
            val=[r for r in groups[kind] if r['split']=='validation']
            chosen+=train[:3]+val[:2]
    seeds=m['mc']['suffix_seeds'][:2 if smoke else None]
    n=0
    for row in chosen:
        local=_state_source(row,m)
        for arm in ARMS:
            policy=get_policy(arm,row['seed'],local,m)
            env=replay(local,arm,row['prefix'])
            source=decision(env,policy)
            returns=[]
            for ss in seeds:
                clone=replay(local,arm,row['prefix'])
                result=finish(clone,policy,sample=True,random_seed=ss)
                returns.append(-result['Cmax']/clone.reward_scale)
                append(target,dict(state_id=row['state_id'],kind=row['kind'],arm=arm,
                                   suffix_seed=ss,Cmax=result['Cmax'],return_value=returns[-1],
                                   old_V=source['value'],result=result))
                n+=1
    write(dest/'critic_mc_audit.json',dict(states=len(chosen),arms=len(ARMS),suffix_seeds=len(seeds),
                                           rollouts=n,method='same-prefix paired seeded stochastic frozen-Actor suffix'))
    return n


def sampled_advantages(*,smoke=False):
    """Real sampled episodes, one complete episode is one diagnostic PPO buffer."""
    m=freeze();dest=OUT/'smoke' if smoke else OUT
    target=dest/'sampled_advantages.jsonl.gz'
    if target.exists():raise FileExistsError(target)
    cases=m['cases'][:1] if smoke else m['cases'][::3]  # fixed every third assignment
    count=0;epis=0
    for ci,case in enumerate(cases):
        _,_,locals=get_case(case)
        for seed in (SEEDS[:1] if smoke else SEEDS):
            for fid,local in locals.items():
                for arm in ARMS:
                    policy=get_policy(arm,seed,local,m)
                    env=make_env(local,arm)
                    mem=QualityMemory() if arm==ARMS[0] else WarmMemory()
                    torch.manual_seed(20269100+ci*10000+seed%1000+len(fid)+ARMS.index(arm))
                    result=run_episode(env,policy,sample=True,memory=mem,episode_id=epis+1,reset=False)
                    padded=mem.padded()
                    rewards=[];value=0.
                    for reward,terminal in zip(reversed(mem.rewards),reversed(mem.is_terminals)):
                        if terminal:value=0.
                        value=reward+value  # gamma=1, exactly upper/ppo.py
                        rewards.insert(0,value)
                    with torch.no_grad():
                        obs=torch.stack(padded.observations)
                        masks=torch.stack(padded.masks)
                        acts=torch.tensor(padded.action_indexes,dtype=torch.long)
                        old_values=policy.evaluate(obs,masks,acts)[1]
                    active=masks.sum(dim=1)>1
                    normalized=frozen_active_advantages(torch.tensor(rewards,dtype=torch.float32),
                                                         old_values,active)
                    if not np.isclose(sum(mem.rewards),-result['Cmax']/env.reward_scale):
                        raise AssertionError('Sampled reward mismatch')
                    prefix=[]
                    for t,info in enumerate(result['decisions']):
                        move=canonical(replay(local,arm,prefix),info['action'])
                        if active[t]:
                            append(target,dict(split=case['split'],instance=case['instance'],
                                               assignment=case['assignment'],factory=fid,
                                               arm=arm,seed=seed,episode=epis+1,position=t,
                                               prefix=list(prefix),action=move,
                                               mask=info['mask'],old_logprob=info['old_logprob'],
                                               Cmax=result['Cmax'],scale=env.reward_scale,
                                               return_value=rewards[t],old_V=float(old_values[t]),
                                               raw_advantage=float(rewards[t]-old_values[t]),
                                               fixed_active_normalized=float(normalized[t]),
                                               terminal_distance=len(result['decisions'])-1-t,
                                               physical_time_to_end=result['Cmax']-info['time']))
                            count+=1
                        prefix.append(move)
                    epis+=1
    write(dest/'sampled_advantage_audit.json',dict(sampled_episodes=epis,active_decisions=count,
                                                    method='new frozen-policy sampled rollout, not historical RP5 training buffer'))
    return count


def cf_advantages(*,smoke=False):
    m=freeze();dest=OUT/'smoke' if smoke else OUT
    target=dest/'credit_counterfactual.jsonl.gz'
    if target.exists():raise FileExistsError(target)
    samples=list(jsonl(dest/'sampled_advantages.jsonl.gz'))
    # Fixed first active state for the first two instances of each split/arm/seed.
    # No return or Cmax selection; bounded to the predeclared rollout cap.
    selected=[];used=set()
    ids={split:sorted({x['instance'] for x in samples if x['split']==split})[:2]
         for split in ('train','validation')}
    for row in samples:
        if row['instance'] not in ids[row['split']]:
            continue
        key=(row['instance'],row['arm'],row['seed'])
        if key not in used:
            selected.append(row);used.add(key)
    if smoke:selected=selected[:2]
    for row in selected:
        local=_state_source(row,m);arm=row['arm'];policy=get_policy(arm,row['seed'],local,m)
        env=replay(local,arm,row['prefix'])
        # Actor-specific legal set. Same A continuation is an intervention, not on-policy Q.
        dec=decision(env,policy)
        indices=_candidate_indices(dict(a=dec,b=dec),env)
        q=[]
        for n in indices:
            move=canonical(env,n)
            common=replay(local,ARMS[0],row['prefix'])
            common.step(action_index(common,move))
            result=finish(common,get_policy(ARMS[0],row['seed'],local,m))
            q.append(dict(index=n,action=move,Cmax=result['Cmax'],
                          Q_CF=-result['Cmax']/common.reward_scale,
                          probability=next(x['prob'] for x in dec['legal'] if x['index']==n),
                          schedule=result['schedule']))
        total=sum(x['probability'] for x in q)
        V=sum(x['probability']*x['Q_CF'] for x in q)/total
        actual=next((x for x in q if x['action']==row['action']),None)
        append(target,dict(row=row,legal_count=sum(dec['mask']),enumerated=len(q),
                           probability_mass=total,Q=q,V_CF=V,
                           actual_A_CF=(actual['Q_CF']-V if actual else None),
                           actual_in_enumeration=actual is not None,
                           raw_sign=(row['raw_advantage']>0)-(row['raw_advantage']<0),
                           fixed_sign=(row['fixed_active_normalized']>0)-
                                      (row['fixed_active_normalized']<0)))
    write(dest/'credit_audit.json',dict(selected=len(selected),source='new sampled real EventEnv episodes',
                                        cap8=True,not_historical_training_advantage=True))
    return len(selected)


def reward_recalculation(*,smoke=False):
    m=freeze();dest=OUT/'smoke' if smoke else OUT
    target=dest/'reward_credit_audit.json'
    if target.exists():raise FileExistsError(target)
    order=[r for r in jsonl(dest/'station_order_runs.jsonl.gz') if r['order']=='B0']
    sparse=[]
    for r in order:
        local=_state_source(r,m)
        scale=make_env(local,r['arm']).reward_scale
        d=r['decisions']
        c0=[x['reward'] for x in d]
        c1=[-x['dt']/scale for x in d]
        if not (np.isclose(sum(c0),-r['Cmax']/scale) and np.isclose(sum(c1),sum(c0))):
            raise AssertionError('Terminal and delta-time total mismatch')
        sparse.append(dict(split=r['split'],instance=r['instance'],assignment=r['assignment'],
                           factory=r['factory'],seed=r['seed'],arm=r['arm'],Cmax=r['Cmax'],
                           scale=scale,micro_steps=len(d),
                           physical_steps=sum(x['global_advance'] for x in d),
                           nonzero_C0=sum(x!=0 for x in c0),
                           nonzero_C1=sum(x!=0 for x in c1),
                           PASS=sum(x['action_kind']=='PASS' for x in d),
                           active_PASS=sum(x['action_kind']=='PASS' and any(x['mask'][1:]) for x in d),
                           active_WAIT_time=sum(x['dt'] for x in d if x['action_kind']=='PASS' and
                                                any(x['mask'][1:])),
                           terminal_return=sum(c0),incremental_return=sum(c1)))
    mc=list(jsonl(dest/'critic_mc.jsonl.gz'))
    grouped=defaultdict(list)
    for x in mc:grouped[(x['state_id'],x['arm'])].append(x)
    selected_state={r['state_id']:r for r in jsonl(dest/'selected_states.jsonl.gz')}
    critics=[]
    for (state,arm),rows in grouped.items():
        mean=float(np.mean([x['return_value'] for x in rows]))
        selected=selected_state[state]
        statuses=selected['state']['event']['statuses']
        progress=sum(v=='COMPLETED' for v in statuses.values())/max(1,len(statuses))
        phase='early' if progress<1/3 else ('mid' if progress<2/3 else 'late')
        critics.append(dict(state_id=state,arm=arm,kind=rows[0]['kind'],
                            instance=selected['instance'],phase=phase,progress=progress,
                            mc_mean=mean,mc_sd=float(np.std([x['return_value'] for x in rows])),
                            old_V=rows[0]['old_V'],error=rows[0]['old_V']-mean,
                            n=len(rows)))
    cf=list(jsonl(dest/'credit_counterfactual.jsonl.gz'))
    matched=[x for x in cf if x['actual_in_enumeration'] and x['probability_mass']>0.999]
    direction=sum((x['actual_A_CF']>0)==(x['row']['raw_advantage']>0) for x in matched)
    false_pos=sum(x['actual_A_CF']<0 and x['row']['raw_advantage']>0 for x in matched)
    false_neg_pass=sum(x['row']['action']['kind']=='PASS' and x['actual_A_CF']>0 and
                       x['row']['raw_advantage']<0 for x in matched)
    sign_changes=sum(x['row']['raw_advantage']*x['row']['fixed_active_normalized']<0 for x in cf)
    corr=(float(np.corrcoef([x['actual_A_CF'] for x in matched],
                             [x['row']['raw_advantage'] for x in matched])[0,1])
          if len(matched)>2 and np.std([x['actual_A_CF'] for x in matched])>1e-12
          and np.std([x['row']['raw_advantage'] for x in matched])>1e-12 else None)
    strata={}
    for arm in ARMS:
        vals=[x for x in critics if x['arm']==arm]
        y=np.array([x['mc_mean'] for x in vals]);pred=np.array([x['old_V'] for x in vals])
        variance=float(np.var(y)) if len(y) else 0
        strata[arm]=dict(n=len(vals),MAE=float(np.mean(abs(y-pred))) if len(y) else None,
                         RMSE=float(np.sqrt(np.mean((y-pred)**2))) if len(y) else None,
                         explained_variance=(1-float(np.var(y-pred))/variance if variance>1e-12 else None))
        for kind in ('conflict','control'):
            for phase in ('early','mid','late'):
                subset=[x for x in vals if x['kind']==kind and x['phase']==phase]
                strata[f'{arm}_{kind}_{phase}']=dict(n=len(subset),
                    MAE=float(np.mean([abs(x['error']) for x in subset])) if subset else None)
    # Resample instance clusters, not individual suffix seeds, for a descriptive interval.
    clusters=sorted({x['instance'] for x in critics})
    rng=np.random.default_rng(20269062);boot=[]
    if len(clusters)>1:
        for _ in range(1000):
            selected=rng.choice(clusters,len(clusters),replace=True)
            errors=[abs(x['error']) for group in selected for x in critics if x['instance']==group]
            boot.append(float(np.mean(errors)))
    phases={}
    for phase in ('early','mid','late'):
        offsets=[];c0=[];c1=[]
        for r in order:
            local=_state_source(r,m);scale=make_env(local,r['arm']).reward_scale
            length=len(r['decisions'])
            for t,d in enumerate(r['decisions']):
                bucket='early' if t<length/3 else ('mid' if t<2*length/3 else 'late')
                if bucket==phase:
                    c0.append(-r['Cmax']/scale)
                    c1.append(-(r['Cmax']-d['time'])/scale)
                    offsets.append(d['time']/scale)
        phases[phase]=dict(n=len(c0),C0_mean=float(np.mean(c0)),C0_sd=float(np.std(c0)),
                           C1_mean=float(np.mean(c1)),C1_sd=float(np.std(c1)),
                           action_independent_offset_mean=float(np.mean(offsets)))
    summary=dict(trajectories=len(sparse),C0_nonzero_ratio=sum(x['nonzero_C0'] for x in sparse)/
                 max(1,sum(x['micro_steps'] for x in sparse)),
                 C1_nonzero_ratio=sum(x['nonzero_C1'] for x in sparse)/
                 max(1,sum(x['micro_steps'] for x in sparse)),
                 mean_micro_steps=float(np.mean([x['micro_steps'] for x in sparse])),
                 critic_states=critics,
                 critic_MAE=float(np.mean([abs(x['error']) for x in critics])),
                 critic_RMSE=float(np.sqrt(np.mean([x['error']**2 for x in critics]))),
                 critic_strata=strata,
                 critic_cluster_MAE_95pct=([float(z) for z in np.quantile(boot,[.025,.975])] if boot else None),
                 cf_rows=len(cf),matched_full_mass=len(matched),
                 direction_agreement=(direction/len(matched) if matched else None),
                 cf_raw_advantage_pearson=corr,
                 false_positive=false_pos,false_negative_beneficial_PASS=false_neg_pass,
                 raw_to_fixed_sign_changes=sign_changes,
                 offline_return_phase_distribution=phases,
                 C2_potential='not executed: no predeclared Phi with verified endpoint semantics',
                 warning='single diagnostic sampled episodes, not original RP5 PPO training buffers')
    historical=[]
    for arm in ARMS:
        for seed in SEEDS:
            path=RP5/f'{arm}_{seed}/updates.jsonl.gz'
            updates=list(jsonl(path))
            fixed=[v for u in updates for v in u['fixed_advantages']]
            historical.append(dict(arm=arm,seed=seed,updates=len(updates),
                active_samples=sum(u['active_samples'] for u in updates),
                all_samples=sum(len(u['fixed_advantages']) for u in updates),
                fixed_advantage_mean=float(np.mean(fixed)),fixed_advantage_sd=float(np.std(fixed)),
                return_mean_first=updates[0]['return_mean'],
                return_mean_last=updates[-1]['return_mean'],
                original_source_sha=m['protected'][path.relative_to(ROOT).as_posix()],
                state_matching='not possible from saved updates alone: observation and old V per action absent'))
    write(dest/'historical_update_audit.json',historical)
    write(target,dict(summary=summary,trajectories=sparse,
                      explanation='gamma=1 complete C0 and C1 telescope to -Cmax/Tref; state tau offsets are action-independent; no retraining benefit claim'))
    with (dest/'reward_credit_audit.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sparse[0]));w.writeheader();w.writerows(sparse)
    return summary
