"""Immutable, inference-only seven-method evaluation on the frozen F9 holdout."""
from pathlib import Path
import argparse,csv,gzip,json,os,time,hashlib,traceback
import numpy as np
import torch
from model import load_instance
from .unified import sha256,check_result
from .f7_data import ROOT
from .f2_data import OUT as F2,selection,resolve
from .f2_adapters import load,system
from .run_f9_joint import OUT as F9
from upper.io import seed_everything

OUT=ROOT/'reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT'
SEEDS=(20268411,20268413)
NEW=('DQN','D3QN','PPO-IPPO','Discrete SAC')
METHODS=('GA','DE',*NEW,'PPO-MAPPO')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest_object(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def immutable(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if read(p)!=obj:raise ValueError('Refuse to replace frozen artifact: '+str(p))
        return
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def gzread(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
def records(p):
    return [(a,s,r) for a in (*METHODS,'CDR3') for s in SEEDS for r in p['tests'] if a!='CDR3' or s==SEEDS[0]]
def casepath(a,s,i):return OUT/f'cases/{a}/{s}/{i}.json'

def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():
        p=read(OUT/'protocol.json');verify_inputs(p);return p
    original=read(F9/'protocol.json');accepted=read(F9/'acceptance.json');pairs=selection()
    with (F2/'best_sha256.csv').open(encoding='utf-8-sig') as f:index={(r['algorithm'],int(r['seed']),r['layer']):r for r in csv.DictReader(f)}
    models=[]
    for a in NEW:
        for s in SEEDS:
            for layer in ('upper','lower'):
                ref=pairs[a,s][layer];path=resolve(ref);row=index[a,s,layer]
                if (row['path'],row['sha256'])!=(ref['path'],sha256(path)):raise ValueError('F2 selected SHA index mismatch')
                raw=torch.load(path,map_location='cpu',weights_only=True)
                if (raw['method'],raw['layer'])!=(a,layer):raise ValueError('Checkpoint identity mismatch')
                models.append(dict(algorithm=a,seed=s,layer=layer,**ref,
                    feature_version='F2 source-pinned; checkpoint has method/layer/weights but no explicit feature tag',
                    strict_tensor_shapes=True))
    from upper.h2 import FEATURES
    from lower.quality import QUALITY_LOCAL_FEATURES
    from .decoders.d3qn_env import LOWER_FEATURES
    sources={r:sha256(ROOT/r) for r in read(ROOT/'reports/P4_C04_F8_RP3_FORMAL_TRAINING/protocol.json')['sources']}
    expected=read(ROOT/'reports/P4_C04_F8_RP3_FORMAL_TRAINING/protocol.json')['sources']
    if sources!=expected:raise ValueError('Historical algorithm/source semantics changed')
    reused=[]
    for r in accepted['cases']:
        if r['algorithm'] in ('GA','DE','F4','CDR3'):
            path=F9/r['path']
            if sha256(path)!=r['sha256']:raise ValueError('F9 case SHA mismatch')
            reused.append(dict(r,path=path.relative_to(ROOT).as_posix()))
    f4models=[r for r in read(ROOT/'reports/P4_C04_F8_ACTOR_COORDINATION_DIAGNOSIS/models_sha.json') if r['name']=='F4']
    p=dict(version='formal-seven-f9-holdout-v1',base_commit='ee381178782ef994d4461edc211503f30519dace',
        tests=[r for r in original['data'] if r['split']=='test'],test_root=F9.relative_to(ROOT).as_posix(),
        f9_protocol_sha=sha256(F9/'protocol.json'),f9_acceptance_sha=sha256(F9/'acceptance.json'),
        f2_selection_sha=sha256(F2/'selection.json'),f2_index_sha=sha256(F2/'best_sha256.csv'),
        seeds=list(SEEDS),methods=list(METHODS),extra='CDR3',models=models,f4models=f4models,reused=reused,
        features=dict(upper=list(FEATURES),lower_Q=list(LOWER_FEATURES),lower_IPPO=list(QUALITY_LOCAL_FEATURES)),sources=sources,
        inference='original F2 system(training=False), epsilon=0, greedy deterministic; no new adapter',
        statistics='12 paired instance means over two seeds; exact paired sign-flip permutation; Holm correction over six F4 comparisons; population Cmax SD across seed-instance scores',
        caveat='F9 results on these 12 instances have already been examined; immutable final comparison, not newly untouched data.')
    verify_inputs(p);immutable(OUT/'protocol.json',p);return p

def verify_inputs(p):
    for r in p['tests']:
        if sha256(F9/r['path'])!=r['sha256']:raise ValueError('Frozen test JSON changed')
    for r in p['models']:
        if sha256(F2/r['path'])!=r['sha256']:raise ValueError('F2 model changed')
    for r in p['f4models']:
        if sha256(ROOT/r['path'])!=r['sha256']:raise ValueError('F4 model changed')
    for r in p['reused']:
        if sha256(ROOT/r['path'])!=r['sha256']:raise ValueError('Reused case changed')
    for path,h in p['sources'].items():
        if sha256(ROOT/path)!=h:raise ValueError('Algorithm source changed')
    for key,path in [('f9_protocol_sha',F9/'protocol.json'),('f9_acceptance_sha',F9/'acceptance.json'),('f2_selection_sha',F2/'selection.json'),('f2_index_sha',F2/'best_sha256.csv')]:
        if sha256(path)!=p[key]:raise ValueError('Frozen provenance changed')

def checked(p,a,s,t,entry):
    if (entry['algorithm'],entry['seed'],entry['instance'],entry['protocol_sha'],entry['instance_sha'])!=(a,s,t['id'],sha256(OUT/'protocol.json'),t['sha256']):raise ValueError('Case identity mismatch')
    if entry.get('source_path'):
        path=ROOT/entry['source_path']
        if sha256(path)!=entry['source_sha']:raise ValueError('Historical case changed')
        obj=gzread(path);result=obj['result']
        if (obj['algorithm'],obj['seed'],obj['instance'],obj['instance_sha'])!=('F4' if a=='PPO-MAPPO' else a,s,t['id'],t['sha256']):raise ValueError('Reused execution identity mismatch')
        if a=='GA' and (obj['nfev']!=505 or len(obj['history'])!=505):raise ValueError('GA budget mismatch')
        if a=='DE' and (obj['nfev']!=504 or len(obj['history'])!=504):raise ValueError('DE budget mismatch')
    else:
        path=OUT/entry['result_path']
        if sha256(path)!=entry['result_sha']:raise ValueError('New schedule SHA mismatch')
        result=gzread(path)
        for layer in ('upper','lower'):
            m=next(r for r in p['models'] if (r['algorithm'],r['seed'],r['layer'])==(a,s,layer))
            if entry[layer+'_sha']!=m['sha256']:raise ValueError('Wrong model identity')
    inst=load_instance(F9/t['path']);cmax=check_result(inst,result)
    if cmax!=max(r['end'] for r in result['schedule']['records']) or cmax!=entry['Cmax']:raise ValueError('Cmax mismatch')
    return result

def evaluate(p):
    # The frozen protocol pins exactly the selected model pairs. Resuming a
    # completed bank must not require unrelated F2 methods/seeds to be restored.
    pairs={}
    for r in p['models']:pairs.setdefault((r['algorithm'],r['seed']),{})[r['layer']]=r
    loaded={};seal=sha256(OUT/'protocol.json')
    for a,s,t in records(p):
        path=casepath(a,s,t['id'])
        if path.exists():checked(p,a,s,t,read(path));continue
        if (OUT/'FORMAL_SEVEN_COMPLETED.json').exists():raise ValueError('Completed bank is missing a case; create a new version')
        lock=path.with_suffix('.lock');lock.parent.mkdir(parents=True,exist_ok=True)
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
        try:
            entry=dict(algorithm=a,seed=s,instance=t['id'],instance_sha=t['sha256'],protocol_sha=seal,group=t['group'])
            if a not in NEW:
                source=next(r for r in p['reused'] if (r['algorithm'],r['seed'],r['instance'])==('F4' if a=='PPO-MAPPO' else a,s,t['id']))
                obj=gzread(ROOT/source['path'])
                entry.update(source_path=source['path'],source_sha=source['sha256'],Cmax=obj['result']['Cmax'],seconds=obj['seconds'],timing_origin='F9 historical wall time; not new timing')
            else:
                if (a,s) not in loaded:loaded[a,s]=tuple(load(a,k,pairs[a,s][k]) for k in ('upper','lower'))
                upper,lower=loaded[a,s];seed_everything(s);start=time.perf_counter()
                with torch.inference_mode():result=system(a,upper,lower,load_instance(F9/t['path']),lower_sha=pairs[a,s]['lower']['sha256'])
                seconds=time.perf_counter()-start
                raw=OUT/f'schedules/{a}/{s}/{t["id"]}.json.gz';raw.parent.mkdir(parents=True,exist_ok=True)
                if raw.exists():raise FileExistsError('Unindexed schedule retained; inspect before recovery: '+str(raw))
                with gzip.open(raw,'xt',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False)
                entry.update(result_path=raw.relative_to(OUT).as_posix(),result_sha=sha256(raw),Cmax=result['Cmax'],seconds=seconds,
                    upper_sha=pairs[a,s]['upper']['sha256'],lower_sha=pairs[a,s]['lower']['sha256'],timing_origin='new deterministic inference wall time')
            checked(p,a,s,t,entry);immutable(path,entry)
            print(f'{a} {s} {t["id"]} Cmax={entry["Cmax"]}',flush=True)
        finally:lock.unlink()
    verify_inputs(p)

def paired_test(d):
    d=np.asarray(d,dtype=float);observed=abs(d.mean())
    signs=1-2*((np.arange(2**len(d))[:,None]>>np.arange(len(d)))&1)
    return float(np.mean(abs((signs*d).mean(1))>=observed-1e-12))

def report(p):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[];files=[]
    for a,s,t in records(p):
        path=casepath(a,s,t['id']);entry=read(path);checked(p,a,s,t,entry)
        rows.append(dict(algorithm=a,seed=s,instance=t['id'],group=t['group'],Cmax=entry['Cmax'],seconds=entry['seconds'],timing_origin=entry['timing_origin'],legal=True))
        files.append(dict(path=path.relative_to(OUT).as_posix(),sha256=sha256(path)))
        if 'result_path' in entry:files.append(dict(path=entry['result_path'],sha256=entry['result_sha']))
    summary=[];means=[]
    for a in (*METHODS,'CDR3'):
        v=[r for r in rows if r['algorithm']==a];x=[r['Cmax'] for r in v]
        summary.append(dict(algorithm=a,n=len(v),mean_Cmax=float(np.mean(x)),std_Cmax=float(np.std(x)),best=min(x),worst=max(x),legal_rate=1.,mean_seconds=float(np.mean([r['seconds'] for r in v])),timing_origin=v[0]['timing_origin']))
        for t in p['tests']:means.append(dict(algorithm=a,instance=t['id'],group=t['group'],Cmax=float(np.mean([r['Cmax'] for r in v if r['instance']==t['id']]))))
    lookup={(r['algorithm'],r['instance']):r['Cmax'] for r in means};comparisons=[]
    for a in METHODS:
        if a=='PPO-MAPPO':continue
        d=[lookup['PPO-MAPPO',t['id']]-lookup[a,t['id']] for t in p['tests']]
        comparisons.append(dict(reference=a,mean_delta_F4_minus_reference=float(np.mean(d)),wins=sum(x<0 for x in d),ties=sum(x==0 for x in d),losses=sum(x>0 for x in d),p_exact=paired_test(d)))
    prev=0.
    for k,r in enumerate(sorted(comparisons,key=lambda r:r['p_exact'])):
        prev=max(prev,min(1.,(6-k)*r['p_exact']));r['p_holm']=prev;r['significant_005']=prev<.05
    groups=[dict(algorithm=a,group=g,mean_Cmax=float(np.mean([r['Cmax'] for r in means if r['algorithm']==a and r['group']==g]))) for a in (*METHODS,'CDR3') for g in ('simple','medium','complex')]
    seeds=[dict(algorithm=a,seed=s,mean_Cmax=float(np.mean([r['Cmax'] for r in rows if r['algorithm']==a and r['seed']==s]))) for a in (*METHODS,'CDR3') for s in SEEDS if any(r['algorithm']==a and r['seed']==s for r in rows)]
    def csvsave(name,value):
        import io
        f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(value[0]));w.writeheader();w.writerows(value)
        path=OUT/name;content=f.getvalue().encode('utf-8-sig')
        if path.exists():
            if path.read_bytes()!=content:raise ValueError('Frozen table mismatch '+name)
        else:path.write_bytes(content)
    for n,v in [('final_seven.csv',summary[:-1]),('extra_CDR3.csv',summary[-1:]),('per_instance_seed.csv',rows),('per_instance_mean.csv',means),('by_group.csv',groups),('per_seed.csv',seeds),('paired_statistics.csv',comparisons)]:csvsave(n,v)
    immutable(OUT/'final_results.json',dict(seven=summary[:-1],extra_CDR3=summary[-1],paired=comparisons,groups=groups,per_seed=seeds))
    if not (OUT/'FORMAL_SEVEN_COMPLETED.json').exists():
        figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
        fig,ax=plt.subplots(figsize=(10,4));ax.bar([r['algorithm'] for r in summary],[r['mean_Cmax'] for r in summary],color=['#d97824' if r['algorithm']=='PPO-MAPPO' else '#6c899c' for r in summary]);ax.tick_params(axis='x',rotation=25);ax.set_ylabel('Mean Cmax');fig.tight_layout()
        for ext in ('png','svg'):fig.savefig(figdir/f'Cmax_comparison.{ext}',dpi=180)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(10,4));x=np.arange(3);width=.1
        for k,a in enumerate((*METHODS,'CDR3')):ax.bar(x+(k-3.5)*width,[next(r['mean_Cmax'] for r in groups if r['algorithm']==a and r['group']==g) for g in ('simple','medium','complex')],width,label=a)
        ax.set_xticks(x,['simple','medium','complex']);ax.legend(fontsize=7,ncol=4);ax.set_ylabel('Mean Cmax');fig.tight_layout()
        for ext in ('png','svg'):fig.savefig(figdir/f'group_comparison.{ext}',dpi=180)
        plt.close(fig)
        lines=['# 第四章七算法最终冻结评测报告','','使用F9冻结12例；两种子20268411/20268413。PPO–MAPPO仅为F4上层+RP4下层。没有训练、选模或重新生成测试集。CDR3额外12例，不混入168条七算法计数。',
          '这些实例的F9等结果已经被查看，本轮是最终冻结统一对比，不能声称本次全部算法评测前均未接触这组测试。',
          '','|算法|平均Cmax|总体标准差|最优|最差|合法率|','|---|---:|---:|---:|---:|---:|']
        for r in summary:lines.append(f"|{r['algorithm']}|{r['mean_Cmax']:.4f}|{r['std_Cmax']:.4f}|{r['best']}|{r['worst']}|100%|")
        lines+=['','## 配对统计','按12个实例各算法的双种子均值配对，不能把24条相关运行当作24个独立实例。差值为F4减去对手；负数表示F4较好。精确双侧符号翻转置换检验枚举4096种符号，并对六个比较使用Holm校正；其对称/可交换假设及小样本限制须保留，不因均值略优就宣称显著。']
        for r in comparisons:lines.append(f"- 对{r['reference']}：均差{r['mean_delta_F4_minus_reference']:+.4f}，胜/平/负{r['wins']}/{r['ties']}/{r['losses']}，p={r['p_exact']:.6f}，Holm p={r['p_holm']:.6f}，0.05显著={r['significant_005']}。")
        lines+=['','## 来源、接口及冻结','GA/DE/F4各24条与CDR3的12条直接引用F9原始已验SHA排程，未重跑。四种缺失算法各24条使用F2原始system(training=False)真实EventEnv执行，没有新动作适配器或决策替换。',
         'F2历史checkpoint没有显式特征版本字段，不能虚构版本标签；本轮以method/layer、selection.json、best_sha256.csv、严格权重形状、固定特征名和历史源码SHA共同验证接口。没有重新选模。',
         'GA/DE预算核验为24种群、20代、504评价+1复核。运行时间明确分为F9历史墙钟与本轮新推断时间，不据不同计时批次宣称精确加速比。',
         'FORMAL_SEVEN_COMPLETED.json固定全部记录与衍生文件SHA。已完成且SHA一致的记录跳过；完成后拒绝写入缺失结果或替换现存文件，任何修正须创建新版本。',
         '复现检查：python -m formal_benchmark.run_final_seven_f9 --all。论文表图直接读取final_results.json及CSV；无需重新执行算法。']
        (OUT/'七算法正式冻结实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
        files += [dict(path=x.relative_to(OUT).as_posix(),sha256=sha256(x)) for x in sorted(OUT.iterdir()) if x.is_file() and x.name!='FORMAL_SEVEN_COMPLETED.json']
        files += [dict(path=x.relative_to(OUT).as_posix(),sha256=sha256(x)) for x in sorted(figdir.iterdir()) if x.is_file()]
        immutable(OUT/'FORMAL_SEVEN_COMPLETED.json',dict(status='FROZEN',seven_records=168,extra_CDR3=12,new_executions=96,reused=84,legal=180,protocol_sha=sha256(OUT/'protocol.json'),files=files))
    verify_completed()

def verify_completed():
    path=OUT/'FORMAL_SEVEN_COMPLETED.json'
    if path.exists():
        for r in read(path)['files']:
            if sha256(OUT/r['path'])!=r['sha256']:raise ValueError('Frozen archive modified: '+r['path'])

def main():
    a=argparse.ArgumentParser();a.add_argument('--all',action='store_true');a.add_argument('--prepare',action='store_true');a.add_argument('--evaluate',action='store_true');a.add_argument('--report',action='store_true');args=a.parse_args()
    verify_completed();p=prepare()
    if args.all or args.evaluate:evaluate(p)
    if args.all or args.report:report(p)
if __name__=='__main__':main()
