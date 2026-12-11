"""RP9 controlled terminal-vs-event-time reward experiment."""
from __future__ import annotations
import argparse, gzip, json, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch

from allocation.coordinator import project_factory
from formal_benchmark.unified import read, write, append, sha256
from lower import quality_io
from lower.quality import QualityMAPPO, QualityMemory, QualityStationEnv
from lower.rp9_time_delta_reward_env import TimeDeltaRewardEnv
from lower.train import run_episode
from upper.io import seed_everything
from validation.consistency import check_schedule
from formal_benchmark.rp9_data import ALLOCATIONS, ARMS, OUT, RP3, RP7, SEEDS, assignments, prepare, source_bank, test_bank, validation_bank

def source_policy(seed, inst):
    p=RP7/'training'/f'B0_{seed}'/'best.json'
    return quality_io.load_policy(p, QualityStationEnv(inst))

def env_for(inst, arm): return QualityStationEnv(inst) if arm=='R0' else TimeDeltaRewardEnv(inst)

def global_run(instance, assignment, policy, arm):
    rows=[]; records=[]; cmax=[]
    for factory in instance.factories:
        projected=project_factory(instance,assignment,factory.id)
        if projected is None: rows.append(dict(idle=True,Cmax=0)); cmax.append(0); continue
        env=env_for(projected,arm); ex=run_episode(env,policy,sample=False); local=env.event_env.get_schedule(); check_schedule(projected,local).require_valid()
        records.extend(local.records); cmax.append(ex['Cmax']); rows.append(dict(idle=False,Cmax=ex['Cmax'],decisions=ex['decisions'],events=ex['events'],occupations=ex['occupations'],schedule=ex['schedule']))
    from model.records import Schedule
    full=Schedule(instance.digest,assignment,tuple(sorted(records,key=lambda r:r.stage_id)),True,max(cmax,default=0)); check_schedule(instance,full).require_valid()
    return dict(Cmax=max(cmax,default=0),valid=True,factory_Cmax={f.id:rows[i]['Cmax'] for i,f in enumerate(instance.factories)},factory_runs=rows,schedule=full.to_dict())

def validation_mean(policy,arm):
    values=[]; rows=[]
    for i,inst in enumerate(validation_bank().values()):
        a=assignments(inst,i)['round_robin']; r=global_run(inst,a,policy,arm); values.append(r['Cmax']); rows.append(dict(instance=inst.id,Cmax=r['Cmax'],valid=r['valid']))
    return float(np.mean(values)),rows

def train_seed(arm,seed):
    bank=list(source_bank().values()); first=bank[0]; source=source_policy(seed,first)
    params=quality_io.parameters(); train_paras=read(RP3/'protocol.json')['lower_ppo']
    agent=QualityMAPPO(params,train_paras); agent.policy.load_state_dict(source.state_dict()); agent.policy_old.load_state_dict(agent.policy.state_dict())
    folder=OUT/'training'/f'{arm}_{seed}'; folder.mkdir(parents=True,exist_ok=True)
    quality_io.save_policy(folder/'initial.json',agent.policy,params,[first.digest])
    init,init_rows=validation_mean(agent.policy,arm); write(folder/'initial_validation.json',dict(mean_Cmax=init,rows=init_rows))
    best=init; best_step=0; physical=0; episodes=0; next_update=200; mem=QualityMemory(); updates=[]; episode_rows=[]; started=time.perf_counter(); bi=0
    while physical<6000:
        seed_everything(seed+episodes); inst=bank[bi%len(bank)]; bi+=1; episodes+=1; env=env_for(inst,arm)
        ex=run_episode(env,agent.policy_old,sample=True,memory=mem,episode_id=episodes); physical+=ex['decision_count']
        episode_rows.append(dict(episode=episodes,physical_steps=physical,instance=inst.id,Cmax=ex['Cmax'],reward=ex['reward'],valid=ex['valid'],decisions=ex['decision_count']))
        if physical>=next_update or physical>=6000:
            # Candidate counts vary across frozen instances.  The unchanged PPO
            # stack expects a rectangular batch, while VariableMemory provides a
            # non-mutating padded view with illegal padded actions masked out.
            # Keep the original buffer for audit, and only pad at the update
            # boundary so R0/R1 use exactly the same samples.
            u=agent.update(mem.padded()); u.update(point=physical,episode=episodes); updates.append(u); mem=QualityMemory(); next_update+=200
            val,rows=validation_mean(agent.policy,arm); write(folder/'validation_latest.json',dict(point=physical,mean_Cmax=val,rows=rows))
            if val<best:
                best,best_step=val,physical; quality_io.save_policy(folder/'best.json',agent.policy,params,[inst.digest])
    quality_io.save_policy(folder/'final.json',agent.policy,params,[first.digest]);
    if not (folder/'best.json').exists(): quality_io.save_policy(folder/'best.json',agent.policy,params,[first.digest])
    write(folder/'episodes.json',episode_rows); write(folder/'updates.json',updates)
    audit=dict(arm=arm,seed=seed,source_sha=sha256(RP7/'training'/f'B0_{seed}'/'best.json'),initial_validation=init,best_validation=best,best_point=best_step,physical_steps=physical,episodes=episodes,update_count=len(updates),actor_updated=all(u['actor_delta']>0 for u in updates),critic_updated=all(u['critic_delta']>0 for u in updates),actor_delta=sum(u['actor_delta'] for u in updates),critic_delta=sum(u['critic_delta'] for u in updates),wall_seconds=time.perf_counter()-started)
    write(folder/'audit.json',audit); return audit

def freeze_selection():
    rows=[]
    for arm in ARMS:
        for seed in SEEDS:
            a=read(OUT/'training'/f'{arm}_{seed}'/'audit.json'); rows.append(dict(arm=arm,seed=seed,best_point=a['best_point'],best_validation=a['best_validation'],best_sha=sha256(OUT/'training'/f'{arm}_{seed}'/'best.json'),source_sha=a['source_sha']))
    d=read(OUT/'frozen_protocol.json'); d['selection_complete']=rows; d['test_scores_revealed']=False; write(OUT/'selection_complete.json',d); return rows

def telescoping():
    inst=next(iter(source_bank().values())); rows=[]
    for seed in SEEDS:
        p=source_policy(seed,inst); r0=run_episode(QualityStationEnv(inst),p,sample=False); r1=run_episode(TimeDeltaRewardEnv(inst),p,sample=False)
        s0=sum(d['reward'] for d in r0['decisions']); s1=sum(d['reward'] for d in r1['decisions']); target=-r0['Cmax']/QualityStationEnv(inst).reward_scale
        rows.append(dict(seed=seed,Cmax_R0=r0['Cmax'],Cmax_R1=r1['Cmax'],sum_R0=s0,sum_R1=s1,target=target,schedules_equal=r0['schedule']==r1['schedule'],telescoping=bool(np.isclose(s0,target) and np.isclose(s1,target))))
    write(OUT/'reward_telescoping_tests.json',dict(rows=rows,passed=all(x['telescoping'] and x['schedules_equal'] for x in rows))); return rows

def evaluate():
    freeze_selection(); d=read(OUT/'selection_complete.json'); tests={r['id']:__import__('model').load_instance(OUT/r['path']) for r in d['tests']}; (OUT/'test').mkdir(parents=True,exist_ok=True); rows=[]
    for item in d['selection_complete']:
        arm,seed=item['arm'],item['seed']; policy=quality_io.load_policy(OUT/'training'/f'{arm}_{seed}'/'best.json',QualityStationEnv(next(iter(source_bank().values()))))
        for i,(name,inst) in enumerate(tests.items()):
            for alloc in ALLOCATIONS:
                a=assignments(inst,i)[alloc]; r=global_run(inst,a,policy,arm); rows.append(dict(arm=arm,seed=seed,instance=name,allocation=alloc,Cmax=r['Cmax'],valid=r['valid'],factory_Cmax=r['factory_Cmax'],schedule=r['schedule'],factory_runs=r['factory_runs']))
    for row in rows: append(OUT/'test'/'results.jsonl.gz',row)
    write(OUT/'test'/'completed.json',dict(rows=len(rows),valid=all(r['valid'] for r in rows))); d['test_scores_revealed']=True; write(OUT/'data_manifest.json',d); return rows

def gate():
    rows=[json.loads(x) for x in gzip.open(OUT/'test'/'results.jsonl.gz','rt',encoding='utf8') if x.strip()]; pair={}
    for r in rows: pair[(r['seed'],r['instance'],r['allocation'],r['arm'])]=r['Cmax']
    b0=[pair[(s,i,a,'R0')] for s,i,a in {(r['seed'],r['instance'],r['allocation']) for r in rows}]; r1=[pair[(s,i,a,'R1')] for s,i,a in {(r['seed'],r['instance'],r['allocation']) for r in rows}]
    per={str(s):(float(np.mean([pair[(s,i,a,'R0')] for i in {r['instance'] for r in rows} for a in ALLOCATIONS])),float(np.mean([pair[(s,i,a,'R1')] for i in {r['instance'] for r in rows} for a in ALLOCATIONS]))) for s in SEEDS}; wins=sum(v[1]<v[0] for v in per.values()); serious=sum(y>1.2*x for x,y in zip(b0,r1))/len(b0); reduction=1-float(np.mean(r1)/np.mean(b0)); g=dict(mean_R0=float(np.mean(b0)),mean_R1=float(np.mean(r1)),relative_reduction=reduction,per_seed={k:{'R0':v[0],'R1':v[1],'improved':bool(v[1]<v[0])} for k,v in per.items()},seed_wins=int(wins),valid_rate=float(np.mean([r['valid'] for r in rows])),serious_regression_fraction=float(serious),rows=len(rows),conditions={'mean_reduction':bool(reduction>=.02),'seed_wins':bool(wins>=2),'valid_rate':bool(all(r['valid'] for r in rows)),'risk':bool(serious<=.20)},passed=bool(reduction>=.02 and wins>=2 and all(r['valid'] for r in rows) and serious<=.20)); write(OUT/'rp9_gate.json',g); return g

def report():
    g=read(OUT/'rp9_gate.json'); t='# RP9 奖励机制受控实验与研究停止报告\n\n'; t+=f"- 全新实例18；测试记录{g['rows']}；合法率{g['valid_rate']:.1%}\n- R0平均Cmax {g['mean_R0']:.3f}\n- R1平均Cmax {g['mean_R1']:.3f}\n- 相对改善 {g['relative_reduction']:.3%}；seed改善 {g['seed_wins']}/3；严重退化 {g['serious_regression_fraction']:.3%}\n\n| seed | R0 | R1 | 改善 |\n|---:|---:|---:|:---:|\n"; t+=''.join(f"| {s} | {v['R0']:.3f} | {v['R1']:.3f} | {'是' if v['improved'] else '否'} |\n" for s,v in g['per_seed'].items()); t+='\n门禁：\n```json\n'+json.dumps(g['conditions'],ensure_ascii=False,indent=2)+'\n```\n\n'; t+=('RP9 只改变原终局奖励在事件时间上的分配，未修改Actor、Critic、PPO、站序或调度约束。若门禁失败，则停止下层MAPPO继续试错，保留正式B0，转入上层H2与正式对比实验。\n'); (OUT/'RP9_奖励机制受控实验与研究停止报告.md').write_text(t,encoding='utf8'); return g

def main():
    p=argparse.ArgumentParser(); p.add_argument('--prepare',action='store_true'); p.add_argument('--telescoping',action='store_true'); p.add_argument('--train',action='store_true'); p.add_argument('--arm'); p.add_argument('--seed',type=int); p.add_argument('--freeze-selection',action='store_true'); p.add_argument('--evaluate',action='store_true'); p.add_argument('--gate',action='store_true'); p.add_argument('--report',action='store_true'); a=p.parse_args()
    if a.prepare: print(json.dumps(prepare(),ensure_ascii=False))
    if a.telescoping: print(json.dumps(telescoping(),ensure_ascii=False))
    if a.train: print(json.dumps(train_seed(a.arm,a.seed),ensure_ascii=False))
    if a.freeze_selection: print(json.dumps(freeze_selection(),ensure_ascii=False))
    if a.evaluate: print(json.dumps(dict(rows=len(evaluate())),ensure_ascii=False))
    if a.gate: print(json.dumps(gate(),ensure_ascii=False))
    if a.report: print(json.dumps(report(),ensure_ascii=False))
if __name__=='__main__': main()
