"""F6 deterministic CDR runs plus record-level revalidation of frozen F5."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from . import run_f5_seven_comparison as f5
from .algorithms.dispatching_rules import run_rule, DEFINITIONS, VERSION
from .common import schedule_from_dict
from .unified import sha256, check_result
from .f2_data import OUT as F2, resolve, write
from evaluation.metrics import compute_metrics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/P4_C04_F6_TEN_COMPARISON'
BASE='cfc8c5871a7df5cbb01a33820b8175fed8820e0c'
CDRS=('CDR1','CDR2','CDR3')
ALGORITHMS=CDRS+f5.ALGORITHMS
RULE_TEXT=dict(version=VERSION,rules=DEFINITIONS,order_processing='original Instance.orders sequence',
    MLF='sum of per-stage minimum qualified duration at factory, accumulated assigned work plus current order',
    ECF='MWKR+ECT actual EventEnv trial of assigned prefix/current order at changed factory only; minimize (system Cmax,factory Cmax,factory ID)',
    FIFO='min actual technical-ready time=max(order release,completed predecessors)',
    MOR='max number of unfinished stages in order (including running)',
    MWKR='max unique-stage remaining work: running actual end-now; unstarted factory min duration',
    ECT='compare all qualified alternatives using exact worker/robot/station/object available times; WAIT only if future resource combination finishes strictly before best immediate combination',
    tie='stage: ready time, natural order ID, natural stage ID; ECT: completion, immediate first, natural alternative ID',
    statistics='main mean/std and wins/ties/losses use 18 per-instance means; CDR n=18, RL/search n=36 runs')

def freeze():
    """Check the existing F5 manifest without its directory-wide rediscovery.

    F5 prepare enumerates *.py and rejects newly added experiment modules.
    Here every historically recorded source is checked by its original hash;
    new F6 files are frozen in their own manifest, with F5 left unchanged.
    """
    old=json.loads((f5.OUT/'protocol.json').read_text(encoding='utf8'))
    for rel,digest in old['sources'].items():
        if sha256(ROOT/rel)!=digest: raise ValueError('F5 source changed: '+rel)
    for row in old['tests']: resolve(row)
    for row in old['models']:
        path=(ROOT/row['path']) if row['algorithm']=='F4 PPO-MAPPO' else F2/row['path']
        if sha256(path)!=row['sha256']: raise ValueError('Frozen model changed')
    refs=[]
    for a in f5.ALGORITHMS:
        for s in f5.SEEDS:
            for iid in f5.test_bank():
                p=f5.case_path(a,s,iid);refs.append(dict(algorithm=a,seed=s,instance=iid,path=p.relative_to(ROOT).as_posix(),sha256=sha256(p)))
    data=dict(base=BASE,f5_protocol_sha=sha256(f5.OUT/'protocol.json'),tests=old['tests'],
              historical=refs,algorithms=list(ALGORITHMS),new_runs=54,old_runs=252,total_runs=306,
              rules=RULE_TEXT,sources={p.relative_to(ROOT).as_posix():sha256(p) for p in
                (ROOT/'formal_benchmark/algorithms/dispatching_rules.py',Path(__file__))},
              independent_test=False,statistics='18 instance-level values per algorithm; historical methods average two seeds before comparisons')
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        if json.loads((OUT/'protocol.json').read_text(encoding='utf8'))!=data: raise ValueError('F6 frozen protocol changed')
    else:write(OUT/'protocol.json',data)
    if (OUT/'rule_definitions.json').exists():
        if json.loads((OUT/'rule_definitions.json').read_text(encoding='utf8'))!=RULE_TEXT:raise ValueError('Rule definitions changed')
    else:write(OUT/'rule_definitions.json',RULE_TEXT)
    return data

def dest(a,s,key):return OUT/'test'/a/(str(s) if s is not None else 'deterministic')/(key+'.json.gz')

def read(path):
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.part')
    with gzip.open(tmp,'wt',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    tmp.replace(path)

def validate(obj,inst,a,s):
    if (obj['algorithm'],obj['seed'],obj['instance'])!=(a,s,inst.id):raise ValueError('Identity mismatch')
    if obj['protocol_sha']!=sha256(OUT/'protocol.json'):raise ValueError('Protocol mismatch')
    r=obj['result'];c=check_result(inst,r)
    if c!=max(x['end'] for x in r['schedule']['records']):raise ValueError('Actual Cmax mismatch')
    if a not in CDRS:f5.validate(r,inst,a,s)
    else:
        if r['algorithm']!=a or r['rule_version']!=VERSION:raise ValueError('CDR mismatch')
        if len(r['allocation_decisions'])!=len(inst.orders):raise ValueError('Allocation coverage')
        for n,decision in enumerate(r['allocation_decisions']):
            expected={o.id for o in inst.orders[:n+1]}
            if set(decision['assigned_prefix'])!=expected:raise ValueError('Future order leakage')
            if a=='CDR3' and any(set(x['projected_orders'])-expected for x in decision['candidates']):raise ValueError('Future order in trial')
    return c

def evaluate():
    protocol=freeze();start=time.perf_counter();new=0;reused=0
    bank=f5.test_bank()
    for a in ALGORITHMS:
        for s in ((None,) if a in CDRS else f5.SEEDS):
            for iid,inst in bank.items():
                p=dest(a,s,iid)
                if p.exists():validate(read(p),inst,a,s);continue
                t=time.perf_counter()
                try:
                    if a in CDRS:
                        r=run_rule(inst,a);seconds=time.perf_counter()-t;source=None;source_sha=None;new+=1;origin='F6 actual deterministic execution'
                    else:
                        source=f5.case_path(a,s,iid);r=f5.read_case(source);f5.validate(r,inst,a,s)
                        seconds=r['solve_seconds'];source_sha=sha256(source);reused+=1;origin='F5 archived: '+r['timing_source']
                    obj=dict(algorithm=a,seed=s,instance=iid,protocol_sha=sha256(OUT/'protocol.json'),result=r,
                             solve_seconds=seconds,timing_source=origin,source_path=source.relative_to(ROOT).as_posix() if source else None,
                             source_sha256=source_sha)
                    validate(obj,inst,a,s);save(p,obj)
                except Exception:
                    write(OUT/'failures'/f'{a}_{s}_{iid}_{time.time_ns()}.json',dict(error=traceback.format_exc()));raise
        print(a,'complete',flush=True)
    if not (OUT/'runtime.json').exists():write(OUT/'runtime.json',dict(wall_seconds=time.perf_counter()-start,new_runs=new,reused_runs=reused))

def table(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def collect():
    freeze();bank=f5.test_bank();rows=[]
    for a in ALGORITHMS:
        for s in ((None,) if a in CDRS else f5.SEEDS):
            for iid,inst in bank.items():
                obj=read(dest(a,s,iid));c=validate(obj,inst,a,s);r=obj['result']
                m=compute_metrics(inst,schedule_from_dict(r['schedule']))
                decisions=[d for run in r['factory_runs'].values() for d in run.get('decisions',[])]
                rows.append(dict(algorithm=a,seed=s if s is not None else 'deterministic',instance=iid,
                    size='4-5' if len(inst.orders)<=5 else '6' if len(inst.orders)==6 else '7-8',
                    Cmax=c,HR_wait=m.W_HR,worker_utilization=m.U_H,robot_utilization=m.U_R,
                    solve_seconds=obj['solve_seconds'],timing_source=obj['timing_source'],valid=True,
                    active_ect_waits=sum(bool(d.get('active_wait')) for d in decisions) if a in CDRS else None,
                    factory_Cmax=json.dumps({f:v['Cmax'] for f,v in r['factory_runs'].items()})))
    if len(rows)!=306:raise ValueError('Not 306 unique runs')
    if len({(r['algorithm'],r['seed'],r['instance']) for r in rows})!=306:raise ValueError('Duplicate runs')
    return rows

def report():
    rows=collect();table('per_instance_seed_results.csv',rows)
    metrics=('Cmax','HR_wait','worker_utilization','robot_utilization','solve_seconds')
    means=[]
    for a in ALGORITHMS:
        for iid in f5.test_bank():
            rs=[r for r in rows if r['algorithm']==a and r['instance']==iid]
            means.append(dict(algorithm=a,instance=iid,size=rs[0]['size'],independent_runs=len(rs),
                              **{k:float(np.mean([r[k] for r in rs])) for k in metrics}))
    table('per_instance_mean.csv',means)
    # Wide table aids direct 18-instance comparison with no CDR replication.
    table('per_instance_cmax.csv',[dict(instance=iid,**{a:next(r['Cmax'] for r in means if r['algorithm']==a and r['instance']==iid) for a in ALGORITHMS}) for iid in f5.test_bank()])
    def summary(a,rs):
        return dict(algorithm=a,instances=len(rs),independent_runs=sum(r['independent_runs'] for r in rs),
                    mean_Cmax=float(np.mean([r['Cmax'] for r in rs])),std_Cmax=float(np.std([r['Cmax'] for r in rs])),
                    minimum=min(r['Cmax'] for r in rs),maximum=max(r['Cmax'] for r in rs),
                    **{k:float(np.mean([r[k] for r in rs])) for k in metrics[1:]},legal_rate=1.)
    main=[summary(a,[r for r in means if r['algorithm']==a]) for a in ALGORITHMS]
    table('main_ten_comparison.csv',main)
    table('by_size.csv',[dict(size=z,**summary(a,[r for r in means if r['algorithm']==a and r['size']==z])) for a in ALGORITHMS for z in ('4-5','6','7-8')])
    lookup={(r['algorithm'],r['instance']):r['Cmax'] for r in means};proposed=main[-1]['mean_Cmax'];pairs=[]
    for a in ALGORITHMS[:-1]:
        diffs=[lookup[ALGORITHMS[-1],iid]-lookup[a,iid] for iid in f5.test_bank()]
        reference=next(r['mean_Cmax'] for r in main if r['algorithm']==a)
        pairs.append(dict(reference=a,n_instances=18,improvement_pct=(reference-proposed)/reference*100,
                          wins=sum(x<0 for x in diffs),ties=sum(x==0 for x in diffs),losses=sum(x>0 for x in diffs)))
    table('pairwise_comparison.csv',pairs)
    timing=[dict(algorithm=a,independent_runs=len([r for r in rows if r['algorithm']==a]),
                 mean_seconds=float(np.mean([r['solve_seconds'] for r in rows if r['algorithm']==a])),
                 total_seconds=sum(r['solve_seconds'] for r in rows if r['algorithm']==a),
                 source=next(r['timing_source'] for r in rows if r['algorithm']==a)) for a in ALGORITHMS]
    table('timing.csv',timing)
    data=dict(main=main,pairwise=pairs,independent_runs=306,new_deterministic_runs=54,historical_runs=252,
              legal_runs=306,statistics='18 per-instance means; population standard deviation (ddof=0)',
              active_ect_waits={a:sum(r['active_ect_waits'] for r in rows if r['algorithm']==a) for a in CDRS},
              runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf8')))
    write(OUT/'summary.json',data);plots(means,main)
    txt=['# P4-C04-F6 第四章十算法完整对比实验报告','','本轮新增CDR1、CDR2、CDR3各18条确定性排程，复用并重新验证F5的252条历史排程，共306条独立运行记录，合法率100%。未重新训练或修改七种既有算法。',
         '', '## 固定规则与执行语义','','CDR1=MLF+FIFO+SPT；CDR2=MLF+MOR+ECT；CDR3=ECF+MWKR+ECT。完整定义见rule_definitions.json。订单按实例原始序列分配，编号按自然数排序；同分先技术就绪时间再订单/阶段编号。',
         '', 'ECT使用当前真实占用资源集合估计最早共同可用时刻，包含工人、机器人、工位、对象；只有未来候选预计完工严格优于立即方案才主动WAIT，每次只前进到下一真实事件并重算。无合法START时也通过EventEnv推进完成/订单释放事件。',
         '', 'ECF仅在已分配订单+当前订单的候选工厂投影上真实试排，其他工厂排程直接复用。最终选中投影的实际记录合并后通过全实例独立检查。',
         '', '## 十算法统一结果','','所有均值、标准差、极值和胜平负均以18个实例为单位。原七算法先取两个种子均值，CDR每实例仅一个观测；因此标准差与F5按36条运行直接计算的标准差口径不同。',
         '', '|算法|独立运行数|平均Cmax|实例均值标准差|平均求解秒|HR等待|工人利用率|机器人利用率|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in main:txt.append(f"|{r['algorithm']}|{r['independent_runs']}|{r['mean_Cmax']:.3f}|{r['std_Cmax']:.3f}|{r['solve_seconds']:.4f}|{r['HR_wait']:.3f}|{r['worker_utilization']:.3f}|{r['robot_utilization']:.3f}|")
    txt+=['','## 本文算法相对比较','']
    for r in pairs:txt.append(f"- 相对{r['reference']}：改善{r['improvement_pct']:.2f}%，胜/平/负={r['wins']}/{r['ties']}/{r['losses']}（18实例均值）。")
    rank=1+sum(r['mean_Cmax']<proposed for r in main)
    txt+=['',f'本文算法本轮平均Cmax排名第{rank}，所有更优对比方法和退化样本均原样保留。这里的排名是已查看过的F2测试集上的阶段性结果，不代表新独立泛化证据。',
          '',f"CDR主动ECT等待动作次数：{data['active_ect_waits']}。规则选中次序、所有ECT候选预测、真实事件、资源占用及各厂Cmax均保存在test/压缩JSON内。",
          '', '## 计时与复现','','CDR计时为本轮完整订单分厂与厂内调度的实际墙钟时间（含CDR3试排）；其他方法保留F5记录的历史计时来源。不同环境/执行阶段不能解释为精确加速比。',
          '', '`python -m formal_benchmark.run_f6_ten_comparison --all`，支持--prepare、--evaluate、--report。断点续跑会先复核协议和已有结果的合法性再跳过。',
          '', 'F5旧prepare使用目录枚举冻结源码，增加新实验入口会触发其拒绝；F6按F5已记录的源码白名单逐项验证哈希，历史协议和文件保持原样。全量旧回归需在精确F5源码快照运行，F6专项测试在当前工程运行，测试日志见pytest.txt。']
    (OUT/'F6_第四章十算法完整对比实验报告.md').write_text('\n'.join(txt)+'\n',encoding='utf8')
    print(json.dumps(data,ensure_ascii=False),flush=True)

def plots(means,main):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none','font.size':10})
    colors=['#7e9cb3']*3+['#b0b7bf']*6+['#c23b32']
    def finish(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.svg'));fig.savefig(folder/(name+'.png'),dpi=220);plt.close(fig)
    for field,name,label in [('mean_Cmax','mean_cmax','Mean Cmax (18 instances)'),('solve_seconds','solve_time','Seconds (timing sources differ)')]:
        fig,ax=plt.subplots(figsize=(12,5));ax.bar(ALGORITHMS,[r[field] for r in main],color=colors);ax.tick_params(axis='x',rotation=35);ax.set_ylabel(label);finish(fig,name)
    keys=list(f5.test_bank());fig,ax=plt.subplots(figsize=(13,6))
    for n,a in enumerate(ALGORITHMS):ax.plot(range(18),[next(r['Cmax'] for r in means if r['algorithm']==a and r['instance']==iid) for iid in keys],label=a,lw=2.8 if n==9 else 1.1)
    ax.set_xticks(range(18),keys,rotation=65,fontsize=8);ax.set_ylabel('Cmax (seed means for seven methods)');ax.legend(ncol=5);finish(fig,'per_instance')
    fig,ax=plt.subplots(figsize=(11,6))
    for n,a in enumerate(ALGORITHMS):ax.plot(('4-5','6','7-8'),[np.mean([r['Cmax'] for r in means if r['algorithm']==a and r['size']==z]) for z in ('4-5','6','7-8')],label=a,marker='o',lw=2.8 if n==9 else 1.1)
    ax.set_xlabel('Orders');ax.set_ylabel('Mean Cmax');ax.legend(ncol=2);finish(fig,'by_size')

def main():
    parser=argparse.ArgumentParser()
    for flag in ('prepare','evaluate','report','all'):parser.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    if args.prepare or args.all:freeze()
    if args.evaluate or args.all:evaluate()
    if args.report or args.all:report()

if __name__=='__main__':main()
