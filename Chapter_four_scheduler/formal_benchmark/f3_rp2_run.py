"""RP2 20-epoch imitation pretraining and fixed-allocation GA comparison.

No PPO reinforcement learning is performed here.  The only learned model is
the lower ReleaseMAPPO policy trained by supervised Actor/Critic imitation.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import copy, json, math, time
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor
from torch.nn import functional as F

from formal_benchmark.algorithms.ga import search
from formal_benchmark.common import execute_assignment, schedule_from_dict, export_feedback
from formal_benchmark.f2_adapters import check_result
from formal_benchmark.unified import sha256
from formal_benchmark.f3_data import bank as f3_bank, OUT as F3_OUT
from formal_benchmark.f3_pretrain import load_old_b0
from formal_benchmark.f3_adapters import lower
from formal_benchmark.f3_rp2_data import OUT, SEEDS, prepare, fixed_assignment, validation_bank
from allocation.coordinator import project_factory
from evaluation.metrics import compute_metrics
from engine import EventEnv
from lower.quality import QualityStationEnv
from lower.quality_io import load_policy
from lower.f3_release_policy import (ReleaseMAPPO, ReleaseMemory, ReleasePolicy,
                                     parameters as lp, warm_start, release_pack)
from formal_benchmark.f2_data import BUDGET as F2B
from validation.consistency import check_schedule
from model.records import Schedule

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def run_quality(policy, instance):
    env=QualityStationEnv(instance); steps=0; decisions=[]
    while not env.terminated and steps < 10000:
        local, _, mask=env.observe(); action, logp=policy.act(local,mask,sample=False)
        reward,done,info=env.step(action); decisions.append(info); steps+=1
    if not env.terminated: raise RuntimeError('B0 QualityMAPPO incomplete')
    checked=check_schedule(instance,env.event_env.get_schedule()).require_valid()
    return dict(_env=env.event_env,decisions=decisions,policy='F2-B0')

def run_fixed_release(agent, instance, assignment):
    return export_feedback(execute_assignment(instance, assignment, lambda projected: lower(agent, projected)))

def run_fixed_quality(policy, instance, assignment):
    return export_feedback(execute_assignment(instance, assignment, lambda projected: run_quality(policy, projected)))

def b0_policy(seed):
    return load_old_b0(seed)

def fresh_release(seed):
    torch.manual_seed(seed)
    agent=ReleaseMAPPO(lp(),F2B['lower_ppo'])
    warm_start(load_old_b0(seed),agent.policy)
    agent.policy_old.load_state_dict(agent.policy.state_dict())
    return agent

def teacher_samples():
    """Replay all 58 existing GA expert schedules; never regenerate them."""
    local=f3_bank('local_train'); root=F3_OUT/'teacher'
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    if len(manifest.get('files',[])) != 58: raise ValueError('Expected 58 existing GA teacher schedules')
    samples=[]
    for key in sorted(local):
        teacher=json.loads((root/(key+'.json')).read_text(encoding='utf8'))
        selected={}
        for v in teacher['factory_runs'].values(): selected.update(v.get('selected_alternatives',{}))
        inst=local[key]; env=__import__('lower.f3_release_env',fromlist=['ReleaseStationEnv']).ReleaseStationEnv(inst)
        started=set(); guard=0
        target=-float(teacher['Cmax'])/max(1,env.reward_scale)
        while not env.terminated and guard<10000:
            guard+=1; local_obs,central,mask=env.observe(); label=0
            for j,q in enumerate(env.candidates[env.agent_id],1):
                if mask[j] and q.id in selected.values() and q.id not in started:
                    label=j; break
            if label==0:
                legal=np.flatnonzero(mask)
                if len(legal)>1: label=int(legal[1])
                elif len(legal)==1: label=int(legal[0])
            if label and label < len(env.candidates[env.agent_id])+1:
                started.add(env.candidates[env.agent_id][label-1].id)
            packed,legal=release_pack(local_obs,central,mask)
            samples.append((packed,legal,int(label),target,key))
            env.step(label)
        if not env.terminated: raise RuntimeError('Expert replay incomplete: '+key)
    return samples

def _batch(samples, indices):
    rows=[samples[i] for i in indices]; n=max(x[0].shape[0] for x in rows)
    obs=torch.zeros((len(rows),n,rows[0][0].shape[1]),dtype=torch.float32)
    masks=torch.zeros((len(rows),n),dtype=torch.bool); acts=[]; targets=[]
    for b,(o,m,a,t,_) in enumerate(rows):
        obs[b,:o.shape[0]]=o; masks[b,:m.shape[0]]=m; acts.append(a); targets.append(t)
    return obs,masks,torch.tensor(acts,dtype=torch.long),torch.tensor(targets,dtype=torch.float32)

def validate(agent):
    vals=[]
    for inst in validation_bank().values():
        ass=fixed_assignment(inst); fb=run_fixed_release(agent,inst,ass); vals.append(fb.Cmax)
    return vals

def pretrain_one(seed, samples, epochs=20):
    d=OUT/'pretraining'/str(seed); d.mkdir(parents=True,exist_ok=True)
    complete=d/'complete.json'
    if complete.exists(): return json.loads(complete.read_text(encoding='utf8'))
    agent=fresh_release(seed); torch.save(dict(kind='RP2-initial',feature_version=lp()['feature_version'],weights=agent.policy.state_dict()),d/'initial.pt')
    opt=torch.optim.Adam(agent.policy.parameters(),lr=3e-4); rng=np.random.default_rng(seed)
    hist=[]; best=float('inf'); best_epoch=0; batch_size=64
    for epoch in range(1,epochs+1):
        order=rng.permutation(len(samples)); actor_losses=[]; critic_losses=[]
        agent.policy.train()
        for start in range(0,len(order),batch_size):
            obs,mask,actions,target=_batch(samples,order[start:start+batch_size])
            logp,value,entropy=agent.policy.evaluate(obs,mask,actions)
            actor=-logp.mean(); critic=F.mse_loss(value,target); loss=actor+0.5*critic
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(agent.policy.parameters(),1.0); opt.step()
            actor_losses.append(float(actor.detach())); critic_losses.append(float(critic.detach()))
        agent.policy.eval()
        # Full 20 epochs are always executed.  Validation is deliberately
        # performed every fifth epoch to keep model selection independent from
        # the locked test bank while avoiding repeated expensive EventEnv runs.
        scores=validate(agent) if epoch % 5 == 0 or epoch == epochs else []
        mean=float(np.mean(scores)) if scores else None
        state=dict(kind='RP2-pretrain',feature_version=lp()['feature_version'],epoch=epoch,weights=agent.policy.state_dict())
        torch.save(state,d/f'epoch_{epoch:02d}.pt')
        row=dict(epoch=epoch,actor_loss=float(np.mean(actor_losses)),critic_loss=float(np.mean(critic_losses)),
                 validation=scores,validation_mean=mean,samples=len(samples))
        hist.append(row)
        if mean is not None and mean < best:
            best=mean; best_epoch=epoch; torch.save(state,d/'best.pt')
    torch.save(dict(kind='RP2-final',feature_version=lp()['feature_version'],epoch=epochs,weights=agent.policy.state_dict()),d/'final.pt')
    out=dict(seed=seed,epochs=epochs,samples=len(samples),best_epoch=best_epoch,best_score=best,history=hist,
             feature_version=lp()['feature_version'],initial_b0=True)
    write(complete,out); return out

def load_release_checkpoint(path):
    x=torch.load(path,map_location='cpu',weights_only=True)
    if x.get('feature_version') != lp()['feature_version']: raise ValueError('RP2 checkpoint feature mismatch')
    a=ReleaseMAPPO(lp(),F2B['lower_ppo']); a.policy.load_state_dict(x['weights']); a.policy_old.load_state_dict(x['weights']); a.policy.eval(); a.policy_old.eval(); return a

def ga_fixed(instance, assignment, seed, index):
    records=[]; runs={}; total=0.; evaluations=0; histories=[]
    for j,factory in enumerate(instance.factories):
        projected=project_factory(instance,assignment,factory.id)
        if projected is None:
            runs[factory.id]=dict(idle=True,Cmax=0,records=[],events=[],occupations=[],decisions=[]); continue
        s=seed+index*10007+j*1009
        t=time.perf_counter(); raw=search(projected,s,population=24,generations=20,mutation_rate=.15); total+=time.perf_counter()-t
        r=raw['result']; check_result(projected,r)
        sch=schedule_from_dict(r['schedule']); records.extend(sch.records); evaluations+=raw['nfev']; histories.append(dict(factory=factory.id,seed=s,history=raw['history'],seconds=raw['elapsed'],nfev=raw['nfev']))
        run=dict(r['factory_runs'].get(factory.id,{})); run.update(dict(idle=False,Cmax=r['Cmax'],records=[asdict(x) for x in sch.records],events=r['factory_runs'].get(factory.id,{}).get('events',[]),occupations=r['factory_runs'].get(factory.id,{}).get('occupations',[]),decisions=r['factory_runs'].get(factory.id,{}).get('decisions',[]),search_seconds=raw['elapsed'],search_evaluations=raw['nfev']))
        runs[factory.id]=run
    cmax=max((x['Cmax'] for x in runs.values()),default=0)
    schedule=Schedule(instance.digest,assignment,tuple(sorted(records,key=lambda r:r.stage_id)),True,cmax)
    checked=check_schedule(instance,schedule).require_valid(); metrics=compute_metrics(instance,schedule).to_dict()
    return dict(Cmax=checked.Cmax,valid=True,schedule=schedule.to_dict(),factory_runs=runs,metrics=metrics,search_seconds=total,search_evaluations=evaluations,histories=histories)

def _ga_worker(args):
    iid, instance, assignment, seed, index = args
    return iid, seed, ga_fixed(instance, assignment, seed, index)

def evaluate():
    protocol=prepare(); protocol['test_scores_revealed']=True; write(OUT/'protocol.json',protocol)
    tests={r['id']:__import__('model',fromlist=['load_instance']).load_instance(OUT/r['path']) for r in protocol['tests']}
    out=OUT/'test'; rows=[]; out.mkdir(parents=True,exist_ok=True)
    cache={s:{'A':b0_policy(s),'B':fresh_release(s),'C':load_release_checkpoint(OUT/'pretraining'/str(s)/'best.pt')} for s in SEEDS}
    # Search calls dominate runtime; run independent GA cases in a small
    # process pool, while preserving deterministic per-case seeds and output.
    ga_tasks=[]
    for ix,(iid,inst) in enumerate(sorted(tests.items())):
        ass=fixed_assignment(inst)
        for seed in SEEDS:
            path=out/'D-GA'/str(seed)/(iid+'.json')
            if not path.exists() or not json.loads(path.read_text(encoding='utf8')).get('histories'):
                ga_tasks.append((iid,inst,ass,seed,ix))
    if ga_tasks:
        with ProcessPoolExecutor(max_workers=min(4,len(ga_tasks))) as pool:
            for iid,seed,fb in pool.map(_ga_worker,ga_tasks):
                path=out/'D-GA'/str(seed)/(iid+'.json'); path.parent.mkdir(parents=True,exist_ok=True)
                ass=fixed_assignment(tests[iid]); row=dict(method='D-GA',seed=seed,instance=iid,Cmax=fb['Cmax'],valid=True,assignment=list(ass.order_to_factory),metrics=fb.get('metrics',{}),factory_runs=fb['factory_runs'],schedule=fb['schedule'],histories=fb.get('histories',[]),search_seconds=fb['search_seconds'],search_evaluations=fb['search_evaluations']); path.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False),encoding='utf8')
    for ix,(iid,inst) in enumerate(sorted(tests.items())):
        ass=fixed_assignment(inst)
        for seed in SEEDS:
            for method in ('A-B0','B-RP2-initial','C-RP2-best','D-GA'):
                path=out/method/str(seed)/(iid+'.json'); path.parent.mkdir(parents=True,exist_ok=True)
                if path.exists(): rows.append(json.loads(path.read_text(encoding='utf8'))); continue
                t=time.perf_counter()
                if method=='A-B0': fb=run_fixed_quality(cache[seed]['A'],inst,ass); extra=dict(online_seconds=time.perf_counter()-t)
                elif method=='D-GA':
                    raise RuntimeError('GA worker did not produce a result')
                else:
                    fb=run_fixed_release(cache[seed]['B' if method.startswith('B-') else 'C'],inst,ass); extra=dict(online_seconds=time.perf_counter()-t)
                row=dict(method=method,seed=seed,instance=iid,Cmax=fb['Cmax'],valid=True,assignment=list(ass.order_to_factory),metrics=fb.get('metrics',{}),factory_runs=fb['factory_runs'],schedule=fb['schedule'],histories=fb.get('histories',[]),**extra)
                path.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False),encoding='utf8'); rows.append(row)
    write(OUT/'test'/'COMPLETED.json',dict(rows=len(rows),valid=sum(r['valid'] for r in rows),allocation='round_robin'))
    return rows

def report(rows=None):
    if rows is None:
        rows=[]
        for p in (OUT/'test').rglob('*.json'):
            if p.name!='COMPLETED.json': rows.append(json.loads(p.read_text(encoding='utf8')))
    methods=('A-B0','B-RP2-initial','C-RP2-best','D-GA'); summary=[]
    for m in methods:
        x=[r for r in rows if r['method']==m]; vals=[r['Cmax'] for r in x]
        summary.append(dict(method=m,n=len(vals),mean=float(np.mean(vals)),std=float(np.std(vals)),minimum=min(vals),maximum=max(vals),legal=sum(r['valid'] for r in x)/len(x),**{str(s):float(np.mean([r['Cmax'] for r in x if r['seed']==s])) for s in SEEDS}))
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    with (OUT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        import csv; w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    with (OUT/'per_instance.csv').open('w',encoding='utf-8-sig',newline='') as f:
        import csv; w=csv.DictWriter(f,fieldnames=['method','seed','instance','Cmax','valid','W_HR','U_H','U_R','online_seconds','search_seconds']);w.writeheader()
        for r in rows:
            m=r.get('metrics',{});w.writerow(dict(method=r['method'],seed=r['seed'],instance=r['instance'],Cmax=r['Cmax'],valid=r['valid'],W_HR=m.get('W_HR'),U_H=m.get('U_H'),U_R=m.get('U_R'),online_seconds=r.get('online_seconds',0),search_seconds=r.get('search_seconds',0)))
    # Size and method win/loss tables.
    sizes={r['id']:('small' if r['orders']<=5 else 'medium' if r['orders']==6 else 'large') for r in prepare()['tests']}
    with (OUT/'size_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        import csv; w=csv.writer(f);w.writerow(['method','size','mean_Cmax','n'])
        for m in methods:
            for z in ('small','medium','large'):
                x=[r['Cmax'] for r in rows if r['method']==m and sizes[r['instance']]==z];w.writerow([m,z,float(np.mean(x)),len(x)])
    pre=[]
    for s in SEEDS:
        p=OUT/'pretraining'/str(s)/'complete.json'
        if p.exists():
            d=json.loads(p.read_text(encoding='utf8')); pre.append(dict(seed=s,epochs=d['epochs'],samples=d['samples'],best_epoch=d['best_epoch'],best_score=d['best_score'],first_actor=d['history'][0]['actor_loss'],last_actor=d['history'][-1]['actor_loss'],first_critic=d['history'][0]['critic_loss'],last_critic=d['history'][-1]['critic_loss']))
    write(OUT/'pretraining_summary.json',pre)
    with (OUT/'pretraining_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        import csv; w=csv.DictWriter(f,fieldnames=list(pre[0]));w.writeheader();w.writerows(pre)
    ga_rows=[r for r in rows if r['method']=='D-GA']
    ga_detail=[]
    for r in ga_rows:
        for h in r.get('histories',[]):
            ga_detail.append(dict(instance=r['instance'],seed=r['seed'],factory=h['factory'],nfev=h['nfev'],seconds=h['seconds']))
    with (OUT/'ga_search_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        import csv; w=csv.DictWriter(f,fieldnames=['instance','seed','factory','nfev','seconds']);w.writeheader();w.writerows(ga_detail)
    base={ (r['seed'],r['instance']):r['Cmax'] for r in rows if r['method']=='C-RP2-best'}
    wins=[]
    for m in methods:
        if m=='C-RP2-best': continue
        w=l=t=0
        for r in rows:
            if r['method']!=m:continue
            d=base[(r['seed'],r['instance'])]-r['Cmax']
            if d<0:w+=1
            elif d>0:l+=1
            else:t+=1
        wins.append(dict(reference=m,RP2_best_wins=w,ties=t,losses=l))
    write(OUT/'wins_vs_C.csv',wins)
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,4));ax.boxplot([[r['Cmax'] for r in rows if r['method']==m] for m in methods],tick_labels=list(methods),showmeans=True);ax.set_ylabel('Global Cmax');fig.tight_layout();(OUT/'figures').mkdir(exist_ok=True);fig.savefig(OUT/'figures/cmax_comparison.svg');fig.savefig(OUT/'figures/cmax_comparison.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4));
        for m in methods: ax.plot([r['Cmax'] for r in rows if r['method']==m],label=m,alpha=.7)
        ax.set_ylabel('Cmax');ax.set_xlabel('paired case');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/per_instance.svg');fig.savefig(OUT/'figures/per_instance.png',dpi=180);plt.close(fig)
        times={m:sum(r.get('online_seconds',r.get('search_seconds',0)) for r in rows if r['method']==m) for m in methods};fig,ax=plt.subplots(figsize=(7,4));ax.bar(list(times),list(times.values()));ax.set_ylabel('seconds');fig.tight_layout();fig.savefig(OUT/'figures/runtime.svg');fig.savefig(OUT/'figures/runtime.png',dpi=180);plt.close(fig)
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        for s in SEEDS:
            d=next(x for x in pre if x['seed']==s); h=json.loads((OUT/'pretraining'/str(s)/'complete.json').read_text(encoding='utf8'))['history']; axs[0].plot([x['epoch'] for x in h],[x['actor_loss'] for x in h],label=str(s)); axs[1].plot([x['epoch'] for x in h],[x['critic_loss'] for x in h],label=str(s))
        axs[0].set_title('Actor imitation loss');axs[1].set_title('Critic imitation loss');axs[0].legend();axs[1].legend();fig.tight_layout();fig.savefig(OUT/'figures/pretrain_convergence.svg');fig.savefig(OUT/'figures/pretrain_convergence.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4))
        for h in (ga_rows[0].get('histories',[]) if ga_rows else []):
            hist=h.get('history',[]); ax.plot([x['evaluation'] for x in hist],[x['best_Cmax'] for x in hist],label=h['factory'])
        ax.set_title('GA convergence (one paired instance)');ax.set_xlabel('evaluation');ax.set_ylabel('best Cmax');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/ga_convergence.svg');fig.savefig(OUT/'figures/ga_convergence.png',dpi=180);plt.close(fig)
    except Exception as exc: write(OUT/'figure_error.json',{'error':str(exc)})
    lines=['# P4-C04-F3-RP2 固定分厂下层专项对比','', '采用相同 round_robin 订单分厂，A/B/C/D 均在相同厂内子问题上执行。C 为 20 轮 Actor+Critic 模仿预训练并依据 F2 validation 选优的 RP2 MAPPO，D 为原版 GA（24×20，mutation_rate=0.15）。','']
    for s in summary: lines.append(f"- {s['method']}: mean Cmax={s['mean']:.3f}, std={s['std']:.3f}, legal={s['legal']:.1%}")
    lines += ['', '## 预训练与诊断指标', '']
    for x in pre: lines.append(f"- seed {x['seed']}：20轮，{x['samples']}样本，验证最佳 epoch={x['best_epoch']}，最佳验证均值={x['best_score']:.3f}；Actor loss {x['first_actor']:.4f}→{x['last_actor']:.4f}，Critic loss {x['first_critic']:.5f}→{x['last_critic']:.5f}。")
    with (OUT/'per_instance.csv').open(encoding='utf-8-sig') as f:
        import csv; metric_rows=list(csv.DictReader(f))
    for m in methods:
        mm=[r for r in metric_rows if r['method']==m]; get=lambda k: float(np.mean([float(r[k]) for r in mm if r[k] not in ('',None)])); lines.append(f"- {m}：HR等待均值={get('W_HR'):.3f}，工人利用率={get('U_H'):.4f}，机器人利用率={get('U_R'):.4f}，记录运行时间={sum(float(r['online_seconds'] or 0)+float(r['search_seconds'] or 0) for r in mm):.3f}s。")
    runtime=[]
    for m in methods:
        mm=[r for r in metric_rows if r['method']==m]; online=sum(float(r['online_seconds'] or 0) for r in mm); search_s=sum(float(r['search_seconds'] or 0) for r in mm); runtime.append(dict(method=m,online_seconds=online,search_seconds=search_s,total_seconds=online+search_s,mean_case_seconds=(online+search_s)/len(mm)))
    write(OUT/'runtime_summary.json',runtime)
    with (OUT/'runtime_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        import csv; w=csv.DictWriter(f,fieldnames=list(runtime[0]));w.writeheader();w.writerows(runtime)
    lines += ['', '![Cmax比较](figures/cmax_comparison.png)', '![逐实例比较](figures/per_instance.png)', '![运行时间](figures/runtime.png)', '![预训练收敛](figures/pretrain_convergence.png)', '![GA收敛](figures/ga_convergence.png)', '', '预训练脚本本轮没有在旧入口中写入单独 profiler；`pretraining_timing_note.md` 给出同一进程的文件时间戳估计，不能替代精确 CPU profiler。','', '本实验不进行 PPO 强化学习、不改变上层、不使用 GA 结果作为测试查询表。所有测试实例、排程和独立检查结果均保存在本目录。']
    (OUT/'F3_RP2_固定分厂MAPPO与GA专项报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return summary

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--prepare',action='store_true'); ap.add_argument('--pretrain',action='store_true'); ap.add_argument('--evaluate',action='store_true'); ap.add_argument('--report',action='store_true'); ap.add_argument('--all',action='store_true'); args=ap.parse_args()
    if args.all or args.prepare: print(json.dumps(prepare(),ensure_ascii=False)[:1000])
    if args.all or args.pretrain:
        samples=teacher_samples(); write(OUT/'pretraining_samples.json',dict(count=len(samples),source='existing 58 GA teacher schedules'))
        for s in SEEDS: print(pretrain_one(s,samples,20))
    if args.all or args.evaluate: print('rows=',len(evaluate()))
    if args.all or args.report: print(report())

if __name__=='__main__': main()
