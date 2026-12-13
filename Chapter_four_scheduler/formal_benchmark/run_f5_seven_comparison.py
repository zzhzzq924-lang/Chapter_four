"""Frozen F4/F2 seven-method evaluation; atomic, locked, resumable cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
import os
from pathlib import Path
import platform
import time
import traceback
import numpy as np
import torch
from .f2_data import OUT as F2, prepare as prepare_f2, selection, test_bank, resolve, write
from .f2_adapters import load, system
from .f2_evaluate import search, check_case
from .unified import sha256, jsonl, check_result
from .common import schedule_from_dict
from evaluation.metrics import compute_metrics
from upper.io import seed_everything

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/P4_C04_F5_SEVEN_COMPARISON'
F4=ROOT/'reports/P4_C04_F4_THREE_COMPARISON'
BASE='965d8b92ab66459bdb9e868838e456e9fbaba4b9'
SEEDS=(20268411,20268413)
ALGORITHMS=('GA','DE','DQN','D3QN','PPO-IPPO','Discrete SAC','F4 PPO-MAPPO')
NEW=('DE','DQN','PPO-IPPO','Discrete SAC')

def prepare():
    f2=prepare_f2(); pairs=selection()
    with (F2/'best_sha256.csv').open(encoding='utf-8-sig') as f:
        index={(x['algorithm'],int(x['seed']),x['layer']):x for x in csv.DictReader(f)}
    models=[]
    for a in ('DQN','D3QN','PPO-IPPO','Discrete SAC'):
        for s in SEEDS:
            for layer in ('upper','lower'):
                r=pairs[a,s][layer]; p=resolve(r); x=index[a,s,layer]
                if x['path']!=r['path'] or x['sha256']!=sha256(p): raise ValueError('Selection CSV mismatch')
                models.append(dict(algorithm=a,seed=s,layer=layer,**r))
    for s in SEEDS:
        for layer,p in [('upper',F4/'training'/str(s)/'best.pt'),('lower',ROOT/f'reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training/{s}/best.pt')]:
            models.append(dict(algorithm='F4 PPO-MAPPO',seed=s,layer=layer,path=p.relative_to(ROOT).as_posix(),sha256=sha256(p)))
    sources={}
    for folder in ('formal_benchmark','engine','model','validation','upper','lower','allocation','evaluation'):
        for p in sorted((ROOT/folder).glob('*.py')):
            sources[p.relative_to(ROOT).as_posix()]=sha256(p)
    protocol=dict(base=BASE,seeds=list(SEEDS),algorithms=list(ALGORITHMS),new=list(NEW),tests=f2['tests'],models=models,
                  f2_protocol=sha256(F2/'protocol.json'),f2_selection=sha256(F2/'selection.json'),
                  budget=dict(population=24,generations=20,strategy='best1bin',mutation=[.5,1],CR=.7,evaluations=504,confirmation=1),
                  sources=sources,python=platform.python_version(),platform=platform.platform(),
                  interpretation='Previously examined F2 test set. Stage comparison, not independent generalization.')
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        prior=json.loads((OUT/'protocol.json').read_text(encoding='utf8'))
        if prior!=protocol: raise ValueError('Frozen F5 protocol differs')
    else: write(OUT/'protocol.json',protocol)
    return protocol

def case_path(a,s,key): return OUT/'test'/a/str(s)/(key+'.json.gz')

def read_case(p):
    with gzip.open(p,'rt',encoding='utf8') as f: return json.load(f)

def save_case(p,r):
    p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+f'.{os.getpid()}.part')
    with gzip.open(tmp,'wt',encoding='utf8') as f: json.dump(r,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    tmp.replace(p)

def validate(r,inst,a,s):
    if (r['algorithm'],r['seed'],r['instance'])!=(a,s,inst.id): raise ValueError('Case identity')
    actual=check_result(inst,r)
    if actual!=max(x['end'] for x in r['schedule']['records']): raise ValueError('Recomputed Cmax mismatch')
    if a in ('DQN','D3QN','PPO-IPPO','Discrete SAC'):
        pair=selection()[a,s]
        if any(r.get(k+'_sha')!=pair[k]['sha256'] for k in ('upper','lower')): raise ValueError('Model hash mismatch')
    if a=='DE' and (len(r['history'])!=504 or r['confirmations']!=1): raise ValueError('DE budget')
    if r.get('protocol_sha')!=sha256(OUT/'protocol.json'): raise ValueError('Case protocol mismatch')
    return actual

def evaluate_one(key):
    torch.set_num_threads(1)
    a,s,iid=key; inst=test_bank()[iid]; p=case_path(*key)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists(): validate(read_case(p),inst,a,s); return 'resumed'
    lock=p.with_suffix('.lock')
    try: fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError: return 'locked'
    os.close(fd)
    try:
        seed_everything(s); t=time.perf_counter()
        if a in ('GA','D3QN'):
            source=F2/'test/cases'/a/str(s)/(iid+'.jsonl.gz'); r=next(jsonl(source))
            check_case(r,inst,a,s,selection(),sha256(F2/'selection.json'))
            origin='F4-verified F2 historical'; seconds=r.get('search_seconds',r.get('inference_seconds',0))
        elif a=='F4 PPO-MAPPO':
            source=F4/'test/cases'/str(s)/(iid+'.json'); r=json.loads(source.read_text(encoding='utf8'))
            origin='F4 historical'; seconds=next(x['seconds'] for x in csv.DictReader((F4/'per_instance_results.csv').open(encoding='utf8')) if x['algorithm']=='F4-PPO-MAPPO' and int(x['seed'])==s and x['instance']==iid)
        elif a=='DE':
            r=search(a,inst,s,24,20); source=None;origin='F5 actual search';seconds=time.perf_counter()-t
        else:
            pair=selection()[a,s];up,lo=(load(a,k,pair[k]) for k in ('upper','lower'))
            start=time.perf_counter();r=system(a,up,lo,inst,lower_sha=pair['lower']['sha256']);seconds=time.perf_counter()-start
            r.pop('prefixes',None); r.update(upper_sha=pair['upper']['sha256'],lower_sha=pair['lower']['sha256'])
            source=None;origin='F5 actual inference'
        r.update(algorithm=a,seed=s,instance=iid,protocol_sha=sha256(OUT/'protocol.json'),timing_source=origin,
                 solve_seconds=float(seconds),source_path=source.relative_to(ROOT).as_posix() if source else None,
                 source_sha256=sha256(source) if source else None)
        validate(r,inst,a,s);save_case(p,r)
        return f'{a} {s} {iid} Cmax={r["Cmax"]}'
    except Exception:
        write(OUT/'test/failures'/f'{a}_{s}_{iid}_{time.time_ns()}.json',dict(key=key,error=traceback.format_exc()))
        raise
    finally: lock.unlink(missing_ok=True)

def evaluate(workers=6):
    prepare();t=time.perf_counter();keys=[(a,s,k) for a in ALGORITHMS for s in SEEDS for k in test_bank()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n,r in enumerate(pool.map(evaluate_one,keys),1):
            if n%12==0: print(n,len(keys),r,flush=True)
    if not (OUT/'evaluation_runtime.json').exists(): write(OUT/'evaluation_runtime.json',dict(wall_seconds=time.perf_counter()-t,workers=workers))

def table(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def report():
    protocol=prepare();rows=[]
    for a in ALGORITHMS:
        for s in SEEDS:
            for iid,inst in test_bank().items():
                r=read_case(case_path(a,s,iid));c=validate(r,inst,a,s)
                m=compute_metrics(inst,schedule_from_dict(r['schedule'])).to_dict()
                rows.append(dict(algorithm=a,seed=s,instance=iid,orders=len(inst.orders),size='4-5' if len(inst.orders)<=5 else '6' if len(inst.orders)==6 else '7-8',
                    Cmax=c,HR_wait=m['W_HR'],worker_utilization=m['U_H'],robot_utilization=m['U_R'],valid=True,
                    seconds=r['solve_seconds'],timing_source=r['timing_source'],factory_Cmax=json.dumps({f:v['Cmax'] for f,v in r['factory_runs'].items()})))
    assert len(rows)==252
    table('per_instance_seed_results.csv',rows)
    def summarize(a,rs):
        vals=[r['Cmax'] for r in rs]
        return dict(algorithm=a,n=len(rs),mean_Cmax=float(np.mean(vals)),std_Cmax=float(np.std(vals)),minimum=min(vals),maximum=max(vals),
                    mean_seconds=float(np.mean([r['seconds'] for r in rs])),HR_wait=float(np.mean([r['HR_wait'] for r in rs])),
                    worker_utilization=float(np.mean([r['worker_utilization'] for r in rs])),robot_utilization=float(np.mean([r['robot_utilization'] for r in rs])),legal_rate=1.)
    main=[summarize(a,[r for r in rows if r['algorithm']==a]) for a in ALGORITHMS]
    table('main_seven_comparison.csv',main)
    table('per_seed.csv',[dict(seed=s,**summarize(a,[r for r in rows if r['algorithm']==a and r['seed']==s])) for a in ALGORITHMS for s in SEEDS])
    table('by_size.csv',[dict(size=z,**summarize(a,[r for r in rows if r['algorithm']==a and r['size']==z])) for a in ALGORITHMS for z in ('4-5','6','7-8')])
    meanrows=[dict(instance=k,algorithm=a,Cmax=float(np.mean([r['Cmax'] for r in rows if r['instance']==k and r['algorithm']==a]))) for k in test_bank() for a in ALGORITHMS]
    table('per_instance_mean.csv',meanrows)
    lookup={(r['algorithm'],r['seed'],r['instance']):r['Cmax'] for r in rows};proposed=main[-1]['mean_Cmax'];pairs=[]
    for ref in main[:-1]:
        diffs=[lookup[ALGORITHMS[-1],s,k]-lookup[ref['algorithm'],s,k] for s in SEEDS for k in test_bank()]
        pairs.append(dict(reference=ref['algorithm'],improvement_pct=(ref['mean_Cmax']-proposed)/ref['mean_Cmax']*100,wins=sum(d<0 for d in diffs),ties=sum(d==0 for d in diffs),losses=sum(d>0 for d in diffs)))
    table('pairwise_comparison.csv',pairs)
    table('timing.csv',[dict(algorithm=a,source=next(r['timing_source'] for r in rows if r['algorithm']==a),mean_seconds=float(np.mean([r['seconds'] for r in rows if r['algorithm']==a])),total_seconds=sum(r['seconds'] for r in rows if r['algorithm']==a)) for a in ALGORITHMS])
    summary=dict(main=main,pairwise=pairs,rows=252,new_rows=144,reused_rows=108,legal=252,runtime=json.loads((OUT/'evaluation_runtime.json').read_text(encoding='utf8')))
    write(OUT/'summary.json',summary)
    plots(rows,meanrows)
    text=['# P4-C04-F5 第四章七算法完整对比实验报告','','252条完整系统排程均通过统一独立检查。Cmax和HR等待/利用率均由阶段记录重算。新增DE、DQN、PPO-IPPO、Discrete SAC各36条；复用GA、D3QN、F4 PPO-MAPPO各36条。','','|算法|均值Cmax|标准差|平均秒|HR等待|工人利用率|机器人利用率|合法率|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in main: text.append(f"|{x['algorithm']}|{x['mean_Cmax']:.3f}|{x['std_Cmax']:.3f}|{x['mean_seconds']:.3f}|{x['HR_wait']:.3f}|{x['worker_utilization']:.3f}|{x['robot_utilization']:.3f}|100%|")
    text+=['','## 对本文算法的配对比较','']
    for x in pairs:text.append(f"- 对{x['reference']}：改善{x['improvement_pct']:.2f}%；胜/平/负={x['wins']}/{x['ties']}/{x['losses']}（36个实例-种子对）。")
    text+=['','## 协议与解释','','DE严格504次候选评价+1次复核；其他新增算法加载F2验证最佳上下层权重，未重新训练。所有模型同时核对selection.json及best_sha256.csv。本文算法复用F4冻结权重和真实排程。','', '历史GA/D3QN/F4计时与本轮DE及推断计时来源不同，运行时间仅作描述，不据此声称精确时间优势。全部实例是已查看过的F2测试集，因此仅是阶段性完整比较。','','## 复现','','在Chapter_four_scheduler目录使用`.venv-u1/Scripts/python.exe -m formal_benchmark.run_f5_seven_comparison --all --workers 6`。支持--prepare、--evaluate、--report；已有结果先验合法性和协议哈希再跳过；并行进程用独占锁及原子写入。异常锁仅能在确认对应进程退出后人工移除。','','PR #26的F4文件原上传至仓库根目录；本次在Chapter_four_scheduler正确目录同步相同源码与依赖，不改变算法。']
    (OUT/'F5_第四章七算法完整对比实验报告.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

def plots(rows,means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','font.size':10,'svg.fonttype':'none'})
    colors=['#a3adb7']*6+['#c23b32']
    def save(fig,name):
        fig.tight_layout();fig.savefig(dest/(name+'.svg'));fig.savefig(dest/(name+'.png'),dpi=220);plt.close(fig)
    for field,name,label in [('Cmax','mean_cmax','Mean Cmax'),('seconds','solve_time','Seconds (mixed timing sources)')]:
        fig,ax=plt.subplots(figsize=(10,4));ax.bar(ALGORITHMS,[np.mean([r[field] for r in rows if r['algorithm']==a]) for a in ALGORITHMS],color=colors);ax.tick_params(axis='x',rotation=25);ax.set_ylabel(label);save(fig,name)
    fig,ax=plt.subplots(figsize=(12,5))
    for n,a in enumerate(ALGORITHMS):
        rs=[r for r in means if r['algorithm']==a];ax.plot(range(18),[r['Cmax'] for r in rs],label=a,lw=2.5 if n==6 else 1,alpha=1 if n==6 else .7)
    ax.set_xticks(range(18),[r['instance'] for r in means if r['algorithm']==ALGORITHMS[0]],rotation=65,fontsize=7);ax.set_ylabel('Mean Cmax, two seeds');ax.legend(ncol=4);save(fig,'per_instance')
    fig,ax=plt.subplots(figsize=(9,5))
    for n,a in enumerate(ALGORITHMS):ax.plot(['4-5','6','7-8'],[np.mean([r['Cmax'] for r in rows if r['algorithm']==a and r['size']==z]) for z in ('4-5','6','7-8')],label=a,marker='o',lw=2.5 if n==6 else 1)
    ax.set_xlabel('Orders');ax.set_ylabel('Mean Cmax');ax.legend();save(fig,'by_size')
    fig,ax=plt.subplots(figsize=(10,5));ax.boxplot([[r['Cmax'] for r in rows if r['algorithm']==a] for a in ALGORITHMS],tick_labels=ALGORITHMS);ax.tick_params(axis='x',rotation=25);ax.set_ylabel('Cmax');save(fig,'boxplot')

def main():
    p=argparse.ArgumentParser()
    for flag in ('prepare','evaluate','report','all'):p.add_argument('--'+flag,action='store_true')
    p.add_argument('--workers',type=int,default=6);args=p.parse_args()
    if args.prepare or args.all:prepare()
    if args.evaluate or args.all:evaluate(args.workers)
    if args.report or args.all:report()

if __name__=='__main__':main()
