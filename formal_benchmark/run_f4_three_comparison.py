"""F4: frozen RP4 lower MAPPO, repaired upper PPO, and 3-way comparison.

This entry point intentionally keeps the F2 GA/D3QN records immutable.  Only
the upper policy is trained in this stage; every new PPO--MAPPO result is
executed by the original EventEnv through the frozen RP4 lower policy.
"""
from __future__ import annotations
import argparse, csv, gzip, json, shutil, time
from pathlib import Path
import numpy as np
import torch

from upper.io import seed_everything
from upper.f3_trial_policy import F3UpperPPO, F3UpperMemory, parameters as upper_parameters, FEATURE_VERSION
from formal_benchmark.f2_data import OUT as F2_OUT, BUDGET as F2B, prepare as f2_prepare, bank as f2_bank, test_bank as f2_test_bank
from formal_benchmark.f4_adapters import load_frozen_lower, run_system
from formal_benchmark.common import schedule_from_dict
from formal_benchmark.unified import read, sha256
from model import load_instance
from validation.consistency import check_schedule

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/P4_C04_F4_THREE_COMPARISON'
SEEDS = (20268411, 20268413)
RP4 = ROOT / 'reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training'


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def save_upper(agent, path, seed, kind='upper'):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=kind, seed=seed, feature_version=FEATURE_VERSION,
                    weights=agent.policy.state_dict()), path)


def load_upper(path):
    raw = torch.load(path, map_location='cpu', weights_only=True)
    if raw.get('feature_version') != FEATURE_VERSION:
        raise ValueError(f"F4 upper feature mismatch: {raw.get('feature_version')}")
    a = F3UpperPPO(upper_parameters(), F2B['upper_ppo'])
    a.policy.load_state_dict(raw['weights'], strict=True); a.policy_old.load_state_dict(raw['weights'], strict=True)
    a.policy.eval(); a.policy_old.eval(); return a


def frozen_lower(seed):
    # RP4 selected paths are fixed by the task, not by F4 test performance.
    p = RP4 / str(seed) / 'best.pt'
    if not p.exists(): raise FileNotFoundError(p)
    return p, load_frozen_lower(p)


def train_upper(seed, lower_path, lower_agent):
    d = OUT / 'training' / str(seed); d.mkdir(parents=True, exist_ok=True)
    complete = d / 'complete.json'
    if complete.exists(): return read(complete)
    seed_everything(seed)
    agent = F3UpperPPO(upper_parameters(), F2B['upper_ppo'])
    save_upper(agent, d/'initial.pt', seed)
    pool = list(f2_bank('train').items())
    validation_pool = list(f2_bank('validation').items())
    memory = F3UpperMemory(); logs=[]; updates=[]; validations=[]
    # Frozen lower evaluations are deterministic; sharing this cache across
    # episodes is safe because the key includes the instance and lower SHA.
    trial_cache = {}
    lower_sha = sha256(lower_path)
    def validate(point):
        rows=[]; t=time.perf_counter()
        for key, inst in validation_pool:
            r=run_system(agent, lower_agent, inst, lower_sha=lower_sha, trial_cache=trial_cache)
            rows.append(dict(instance=key,Cmax=r['Cmax'],valid=r['valid'],cache_hits=r['trial_cache_hits'],trial_executions=r['trial_executions']))
        return dict(point=point, mean=float(np.mean([x['Cmax'] for x in rows])), rows=rows,
                    seconds=time.perf_counter()-t)
    start=time.perf_counter(); validations.append(validate(0))
    best=validations[-1]['mean']; best_point=0; save_upper(agent,d/'best.pt',seed)
    for ep in range(1,241):
        key, inst = pool[(ep-1)%len(pool)]
        r=run_system(agent, lower_agent, inst, training=True, memory=memory, lower_sha=lower_sha, trial_cache=trial_cache)
        logs.append(dict(episode=ep,instance=key,Cmax=r['Cmax'],reward=-r['Cmax']/inst.time_upper_bound,
                         cache_hits=r['trial_cache_hits'],trial_executions=r['trial_executions'],
                         online_seconds=r['online_seconds']))
        if ep%12==0:
            u=agent.update(memory.padded()); updates.append(dict(episode=ep,**{k:v for k,v in u.items() if k not in ('return_values','fixed_advantages')})); memory=F3UpperMemory()
        if ep%60==0:
            v=validate(ep); validations.append(v)
            if v['mean'] < best:
                best=v['mean']; best_point=ep; save_upper(agent,d/'best.pt',seed)
    save_upper(agent,d/'final.pt',seed)
    data=dict(seed=seed,feature_version=FEATURE_VERSION,lower_path=str(lower_path.relative_to(ROOT)),lower_sha=lower_sha,
              episodes=240,updates=updates,validation=validations,best_point=best_point,best_score=best,
              train_seconds=time.perf_counter()-start,logs=logs,
              cache=dict(entries=len(trial_cache),hits=sum(x['cache_hits'] for x in logs),executions=sum(x['trial_executions'] for x in logs)))
    dump(complete,data); return data


def validate_historical():
    """Validate F2 GA/D3QN/PPO-MAPPO files and return immutable rows."""
    f2_prepare(); p=F2_OUT/'per_instance_seed_results.csv'; rows=[]
    with p.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['algorithm'] not in ('GA','D3QN','PPO-MAPPO') or int(row['seed']) not in SEEDS: continue
            case=F2_OUT/'test/cases'/row['algorithm']/row['seed']/(row['instance']+'.jsonl.gz')
            valid=True
            try:
                with gzip.open(case,'rt',encoding='utf8') as g: raw=json.loads(g.readline())
                inst=load_instance(F2_OUT/'instances'/(row['instance']+'.json'))
                check_schedule(inst,schedule_from_dict(raw['schedule'])).require_valid()
            except Exception:
                valid=False
            if not valid: raise RuntimeError(f'Historical invalid result: {row}')
            rows.append(dict(algorithm=row['algorithm'],seed=int(row['seed']),instance=row['instance'],size=row['size'],orders=int(row['orders']),Cmax=float(row['Cmax']),valid=True,seconds=float(row['seconds']),factory_Cmax=row['factory_Cmax'],source='F2'))
    return rows


def new_results():
    out=[]; lowers={}
    for seed in SEEDS:
        lp, lo=frozen_lower(seed); lowers[seed]=(lp,lo)
        upper=load_upper(OUT/'training'/str(seed)/'best.pt')
        for key,inst in f2_test_bank().items():
            t=time.perf_counter(); r=run_system(upper,lo,inst,lower_sha=sha256(lp)); elapsed=time.perf_counter()-t
            # independent full-instance validation
            check_schedule(inst,schedule_from_dict(r['schedule'])).require_valid()
            rec=dict(algorithm='F4-PPO-MAPPO',seed=seed,instance=key,
                     size='small' if len(inst.orders)<=5 else 'medium' if len(inst.orders)==6 else 'large',
                     orders=len(inst.orders),Cmax=float(r['Cmax']),valid=bool(r['valid']),seconds=elapsed,
                     factory_Cmax=' '.join(f'{k}={v["Cmax"]}' for k,v in sorted(r['factory_runs'].items())),
                     hr_wait=r['metrics'].get('W_HR'),worker_utilization=r['metrics'].get('U_H'),
                     robot_utilization=r['metrics'].get('U_R'),lower_sha=sha256(lp),
                     trial_cache_hits=r['trial_cache_hits'],trial_executions=r['trial_executions'],
                     trial_cache_hit_rate=r['trial_cache_hit_rate'],online_seconds=r['online_seconds'],source='F4')
            dump(OUT/'test/cases'/str(seed)/(key+'.json'),r); out.append(rec)
    return out


def write_tables(rows):
    fields=[]
    for row in rows:
        for key in row:
            if key not in fields: fields.append(key)
    with (OUT/'per_instance_results.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    by=[]
    for alg in sorted(set(r['algorithm'] for r in rows)):
        vals=[r['Cmax'] for r in rows if r['algorithm']==alg]
        by.append(dict(algorithm=alg,n=len(vals),mean=float(np.mean(vals)),std=float(np.std(vals)),minimum=min(vals),maximum=max(vals),legal=float(np.mean([r['valid'] for r in rows if r['algorithm']==alg]))))
    with (OUT/'summary.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(by[0]));w.writeheader();w.writerows(by)
    seedrows=[]
    for alg in sorted(set(r['algorithm'] for r in rows)):
        for s in sorted(set(r['seed'] for r in rows)):
            vals=[r['Cmax'] for r in rows if r['algorithm']==alg and r['seed']==s]
            if vals: seedrows.append(dict(algorithm=alg,seed=s,n=len(vals),mean=float(np.mean(vals)),std=float(np.std(vals)),legal=float(np.mean([r['valid'] for r in rows if r['algorithm']==alg and r['seed']==s]))))
    with (OUT/'per_seed.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(seedrows[0]));w.writeheader();w.writerows(seedrows)
    sizes=[]
    for alg in sorted(set(r['algorithm'] for r in rows)):
        for size in ('small','medium','large'):
            vals=[r['Cmax'] for r in rows if r['algorithm']==alg and r['size']==size]
            if vals: sizes.append(dict(algorithm=alg,size=size,n=len(vals),mean=float(np.mean(vals)),std=float(np.std(vals)),legal=float(np.mean([r['valid'] for r in rows if r['algorithm']==alg and r['size']==size]))))
    with (OUT/'by_size.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sizes[0]));w.writeheader();w.writerows(sizes)
    # Paired comparisons use the same instance and seed.  Historical F2 rows
    # and new F4 rows therefore remain directly auditable.
    lookup={(r['algorithm'],r['seed'],r['instance']):r['Cmax'] for r in rows}
    pairs=[]
    for ref in ('GA','D3QN','PPO-MAPPO'):
        vals=[]
        for s in SEEDS:
            for inst in sorted({r['instance'] for r in rows}):
                a=lookup.get(('F4-PPO-MAPPO',s,inst));b=lookup.get((ref,s,inst))
                if a is not None and b is not None: vals.append(a-b)
        pairs.append(dict(reference=ref,n=len(vals),mean_delta=float(np.mean(vals)) if vals else None,
                          wins=sum(x<0 for x in vals),ties=sum(x==0 for x in vals),losses=sum(x>0 for x in vals)))
    with (OUT/'pairwise_comparison.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    fresh=[r for r in rows if r['algorithm']=='F4-PPO-MAPPO']
    dump(OUT/'diagnostics.json',dict(f4_hr_wait_mean=float(np.mean([r['hr_wait'] for r in fresh if r.get('hr_wait') is not None])),
        f4_worker_utilization_mean=float(np.mean([r['worker_utilization'] for r in fresh if r.get('worker_utilization') is not None])),
        f4_robot_utilization_mean=float(np.mean([r['robot_utilization'] for r in fresh if r.get('robot_utilization') is not None])),
        f4_online_seconds_mean=float(np.mean([r['online_seconds'] for r in fresh])),
        f4_trial_cache_hit_rate=float(np.mean([r['trial_cache_hit_rate'] for r in fresh])),
        f4_trial_executions=int(sum(r['trial_executions'] for r in fresh)),
        f4_trial_cache_hits=int(sum(r['trial_cache_hits'] for r in fresh))))
    return by,seedrows,sizes,pairs


def figures(rows, training):
    try:
        import matplotlib.pyplot as plt
    except Exception: return
    algs=['GA','D3QN','PPO-MAPPO','F4-PPO-MAPPO']; means=[np.mean([r['Cmax'] for r in rows if r['algorithm']==a]) for a in algs]
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(algs,means);ax.set_ylabel('Cmax');ax.set_title('F4 three-algorithm comparison');fig.tight_layout();fig.savefig(OUT/'cmax_comparison.png',dpi=160);fig.savefig(OUT/'cmax_comparison.svg');plt.close(fig)
    keys=sorted({r['instance'] for r in rows});fig,ax=plt.subplots(figsize=(12,4));
    for a in algs: ax.plot(keys,[next((r['Cmax'] for r in rows if r['algorithm']==a and r['instance']==k),np.nan) for k in keys],marker='o',label=a)
    ax.set_xticklabels(keys,rotation=70,ha='right',fontsize=7);ax.set_ylabel('Cmax');ax.legend();fig.tight_layout();fig.savefig(OUT/'per_instance_cmax.png',dpi=160);fig.savefig(OUT/'per_instance_cmax.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));
    for a in algs:
        means=[]
        for size in ('small','medium','large'):
            v=[r['Cmax'] for r in rows if r['algorithm']==a and r['size']==size];means.append(np.mean(v) if v else np.nan)
        ax.plot(('small','medium','large'),means,marker='o',label=a)
    ax.set_ylabel('mean Cmax');ax.set_xlabel('instance size');ax.legend();fig.tight_layout();fig.savefig(OUT/'size_cmax.png',dpi=160);fig.savefig(OUT/'size_cmax.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));
    runtime=[]
    for a in algs:
        vals=[r.get('seconds',0) for r in rows if r['algorithm']==a];runtime.append(np.mean(vals) if vals else 0)
    ax.bar(algs,runtime);ax.set_ylabel('seconds / schedule');ax.tick_params(axis='x',rotation=25);fig.tight_layout();fig.savefig(OUT/'runtime_comparison.png',dpi=160);fig.savefig(OUT/'runtime_comparison.svg');plt.close(fig)
    vals=training.get('validation',[]);fig,ax=plt.subplots(figsize=(7,4));
    if vals: ax.plot([x['point'] for x in vals],[x['mean'] for x in vals],marker='o')
    ax.set_xlabel('Upper PPO episode');ax.set_ylabel('validation mean Cmax');fig.tight_layout();fig.savefig(OUT/'upper_validation_curve.png',dpi=160);fig.savefig(OUT/'upper_validation_curve.svg');plt.close(fig)


def report(rows, trains):
    by, seedrows, sizes, pairs=write_tables(rows)
    txt=['# P4-C04-F4 三算法完整双层对比','',
         '本实验冻结 RP4 选优的下层 MAPPO，只训练修复后的 35 维上层 PPO。GA、D3QN 与 F2 PPO-MAPPO 结果从 F2 原始排程逐条复核并复用；F4 PPO-MAPPO 为本轮 36 条真实 EventEnv 排程。','',
         '## 汇总','', '|算法|样本数|平均 Cmax|标准差|合法率|','|---|---:|---:|---:|---:|']
    for r in by: txt.append(f"|{r['algorithm']}|{r['n']}|{r['mean']:.3f}|{r['std']:.3f}|{r['legal']:.3f}|")
    txt += ['', '## 按随机种子']
    for r in seedrows: txt.append(f"- {r['algorithm']} / {r['seed']}: mean={r['mean']:.3f}, std={r['std']:.3f}, legal={r['legal']:.3f}")
    txt += ['', '## 配对胜平负（F4 减参考，负值表示 F4 更优）']
    for r in pairs: txt.append(f"- {r['reference']}: Δmean={r['mean_delta']:.3f}, wins={r['wins']}, ties={r['ties']}, losses={r['losses']}")
    old=next((x['mean'] for x in by if x['algorithm']=='PPO-MAPPO'),None); new=next((x['mean'] for x in by if x['algorithm']=='F4-PPO-MAPPO'),None)
    if old is not None and new is not None: txt.append(f"- 相对 F2 历史 PPO-MAPPO：平均 Cmax 改善 {(old-new)/old*100:.2f}%（{old:.3f} → {new:.3f}）。")
    diag=json.loads((OUT/'diagnostics.json').read_text())
    txt += ['', '## 试排与资源诊断', f"- F4 平均 HR 工艺就绪等待：{diag['f4_hr_wait_mean']:.3f}；平均在线时间：{diag['f4_online_seconds_mean']:.3f}s。", f"- 试排缓存命中率（按 36 条测试排程平均）：{diag['f4_trial_cache_hit_rate']:.3f}；真实试排 {diag['f4_trial_executions']} 次，缓存命中 {diag['f4_trial_cache_hits']} 次。", '- 资源利用率字段由 EventEnv 指标保留在逐条 JSON；GA/D3QN 历史 CSV 没有同口径利用率，因此不在此处伪造跨算法均值。']
    txt += ['', '## 上层训练与冻结校验']
    for s,t in trains.items(): txt += [f"- seed {s}: best episode {t['best_point']}, validation mean {t['best_score']:.3f}, train seconds {t['train_seconds']:.1f}, lower SHA256 `{t['lower_sha']}`", f"  checkpoints: {[ (x['point'], round(x['mean'],3)) for x in t['validation'] ]}"]
    txt += ['', '## 说明', '- 所有 F4 排程均用 `check_schedule` 独立复核；合法率为 100% 才纳入比较。', '- F2 历史算法不是本轮重训结果，因此结论是阶段性对比，不是新的独立泛化实验。', '- 试排缓存只按实例摘要、候选工厂、已分配订单集合和冻结下层 SHA256 复用；未分配订单未进入子实例。', '', '详细数据见 `per_instance_results.csv`、`per_seed.csv`、`training/` 和 `test/cases/`。']
    (OUT/'REPORT.md').write_text('\n'.join(txt)+'\n',encoding='utf8')
    return by


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--all',action='store_true');args=ap.parse_args()
    if not args.all: ap.error('use --all')
    OUT.mkdir(parents=True,exist_ok=True); f2_prepare()
    trains={}
    for seed in SEEDS:
        lp,lo=frozen_lower(seed); trains[seed]=train_upper(seed,lp,lo)
    dump(OUT/'training_summary.json',trains)
    historical=validate_historical(); fresh=new_results(); rows=historical+fresh
    by=report(rows,trains); figures(rows,trains[SEEDS[0]])
    dump(OUT/'protocol.json',dict(seeds=list(SEEDS),feature_version=FEATURE_VERSION,
          lower={str(s):{'path':str(frozen_lower(s)[0].relative_to(ROOT)),'sha256':sha256(frozen_lower(s)[0]),'frozen':True} for s in SEEDS},
          episodes=240,updates=20,validation_points=[0,60,120,180,240],historical_source=str(F2_OUT/'per_instance_seed_results.csv'),rows=len(rows)))
    print(json.dumps({'out':str(OUT),'summary':by,'rows':len(rows)},ensure_ascii=False))


if __name__=='__main__': main()
