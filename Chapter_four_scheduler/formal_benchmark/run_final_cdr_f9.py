"""Independent configuration of unchanged F6 rules; 36 actual EventEnv runs."""
from pathlib import Path
import argparse,copy,csv,gzip,hashlib,importlib.util,io,json,time
import numpy as np
from model import load_instance
from .f7_data import ROOT
from .unified import sha256,check_result
from .run_final_seven_f9 import immutable

OUT=ROOT/'reports/P4_C04_FINAL_CDR_F9_HOLDOUT'
BASE=ROOT/'reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT'
CFG=ROOT/'configs/final_cdr_f9.json'
SOURCE=ROOT/'formal_benchmark/algorithms/dispatching_rules.py'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def isolated_rules(config):
    if sha256(SOURCE)!=config['source_sha256']:raise ValueError('Original F6 source changed')
    spec=importlib.util.spec_from_file_location('_independent_final_cdr_f9',SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.DEFINITIONS=copy.deepcopy(config['rules'])
    return module
def prepare():
    config=read(CFG);base=read(BASE/'protocol.json');completion=read(BASE/'FORMAL_SEVEN_COMPLETED.json')
    if completion['seven_records']!=168 or completion['status']!='FROZEN':raise ValueError('PR38 frozen acceptance missing')
    if completion['protocol_sha']!=sha256(BASE/'protocol.json'):raise ValueError('PR38 protocol SHA mismatch')
    if sha256(SOURCE)!=base['sources']['formal_benchmark/algorithms/dispatching_rules.py'] or sha256(SOURCE)!=config['source_sha256']:raise ValueError('F6/PR38 source mismatch')
    protected={r['path']:sha256(BASE/r['path']) for r in completion['files']}
    for r in completion['files']:
        if protected[r['path']]!=r['sha256']:raise ValueError('PR38 historical frozen artifact modified')
    p=dict(config=config,config_sha=sha256(CFG),tests=base['tests'],test_root=base['test_root'],
       base_protocol_sha=sha256(BASE/'protocol.json'),base_completion_sha=sha256(BASE/'FORMAL_SEVEN_COMPLETED.json'),protected=protected,
       models=base['models']+base['f4models'],sources=base['sources'],
       mechanism='Execute the exact F6 source in an independent module namespace; only independent DEFINITIONS differ; original module dictionary untouched')
    verify_inputs(p);immutable(OUT/'protocol.json',p);return p
def verify_inputs(p):
    if sha256(CFG)!=p['config_sha']:raise ValueError('Rule configuration changed')
    for r in p['tests']:
        if sha256(ROOT/p['test_root']/r['path'])!=r['sha256']:raise ValueError('Test changed')
    for path,h in p['protected'].items():
        if sha256(BASE/path)!=h:raise ValueError('Frozen seven-algorithm result changed')
    for path,h in p['sources'].items():
        if sha256(ROOT/path)!=h:raise ValueError('Historical code changed')
    for r in p['models']:
        path=ROOT/r['path'] if r in read(BASE/'protocol.json')['f4models'] else ROOT/'reports/P4_C04_F2_FINAL_SEVEN'/r['path']
        if sha256(path)!=r['sha256']:raise ValueError('Historical model changed')
def checked(p,a,t,obj):
    if (obj['algorithm'],obj['instance'],obj['instance_sha'],obj['protocol_sha'],obj['rules'])!=(a,t['id'],t['sha256'],sha256(OUT/'protocol.json'),p['config']['rules'][a]):raise ValueError('Wrong result identity')
    c=check_result(load_instance(ROOT/p['test_root']/t['path']),obj['result'])
    if c!=obj['Cmax'] or c!=max(r['end'] for r in obj['result']['schedule']['records']):raise ValueError('Cmax mismatch')
def load_case(path):
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)
def run(p):
    adapter=isolated_rules(p['config'])
    from .algorithms import dispatching_rules as original
    before=copy.deepcopy(original.DEFINITIONS)
    for a in p['config']['rules']:
        for t in p['tests']:
            path=OUT/f'cases/{a}/{t["id"]}.json.gz'
            if path.exists():checked(p,a,t,load_case(path));continue
            if (OUT/'CDR_COMPLETED.json').exists():raise ValueError('Completed bank cannot be extended or repaired in place')
            inst=load_instance(ROOT/p['test_root']/t['path']);start=time.perf_counter()
            result=adapter.run_rule(inst,a);elapsed=time.perf_counter()-start
            obj=dict(algorithm=a,instance=inst.id,instance_sha=t['sha256'],protocol_sha=sha256(OUT/'protocol.json'),
                rules=p['config']['rules'][a],Cmax=result['Cmax'],seconds=elapsed,result=result)
            checked(p,a,t,obj);path.parent.mkdir(parents=True,exist_ok=True)
            with gzip.open(path,'xt',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)
            print(f'{a} {inst.id} Cmax={result["Cmax"]}',flush=True)
    if original.DEFINITIONS!=before or before['CDR3']['allocation']!='ECF':raise ValueError('Original CDR3 was modified')
    verify_inputs(p)
def report(p):
    rows=[];files=[];stage_records=[]
    for a in p['config']['rules']:
        for t in p['tests']:
            path=OUT/f'cases/{a}/{t["id"]}.json.gz';obj=load_case(path);checked(p,a,t,obj)
            rows.append(dict(algorithm=a,instance=t['id'],Cmax=obj['Cmax'],seconds=obj['seconds'],legal=True))
            files.append(dict(path=path.relative_to(OUT).as_posix(),sha256=sha256(path)))
            stage_records.extend(dict(algorithm=a,instance=t['id'],**r) for r in obj['result']['schedule']['records'])
    summary=[]
    for a in p['config']['rules']:
        v=[r for r in rows if r['algorithm']==a];x=[r['Cmax'] for r in v]
        summary.append(dict(algorithm=a,combination='+'.join(p['config']['rules'][a].values()),n=12,mean_Cmax=float(np.mean(x)),std_Cmax=float(np.std(x)),min_Cmax=min(x),max_Cmax=max(x),mean_seconds=float(np.mean([r['seconds'] for r in v])),total_seconds=sum(r['seconds'] for r in v),legal_rate=1.))
    def savecsv(name,data):
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
        target=OUT/name;b=stream.getvalue().encode('utf-8-sig')
        if target.exists():
            if target.read_bytes()!=b:raise ValueError('Existing table differs')
        else:target.write_bytes(b)
    savecsv('comparison.csv',summary);savecsv('per_instance.csv',rows);savecsv('stage_records.csv',stage_records)
    immutable(OUT/'summary.json',dict(methods=summary,records=36,legal=36,training=False,other_algorithms_executed=False))
    if not (OUT/'CDR_COMPLETED.json').exists():
        lines=['# 三种MLF组合调度规则补充实验报告','','基线PR #38，commit 476dbf1aa6f7eb32414e8f2122c1fab4692a3cac。12个F9冻结实例，每种规则独立运行一次，共36条；没有运行其他七算法或重新训练。',
        '复用PR #28源文件，经规范换行文本对比与SHA确认当前文件一致。独立模块执行同一源码，只对独立配置中的CDR3分厂项采用MLF。原模块及原ECF-CDR3、历史记录不变。',
        '','|方法|组合|平均Cmax|总体标准差|最小|最大|平均秒|合法率|','|---|---|---:|---:|---:|---:|---:|---:|']
        for r in summary:lines.append(f"|{r['algorithm']}|{r['combination']}|{r['mean_Cmax']:.4f}|{r['std_Cmax']:.4f}|{r['min_Cmax']}|{r['max_Cmax']}|{r['mean_seconds']:.6f}|100%|")
        lines+=['','统计标准差基于12个实际实例值，不是随机种子波动。最小/最大是观测值，不是已证明的最优界。全部结果来自原EventEnv实际START/WAIT、订单分配与资源释放，逐条经过原独立一致性检查。',
         '新版CDR3只表示MLF+MWKR+ECT；不能与历史ECF+MWKR+ECT的标签混用，也未将本轮结果写回七算法正式冻结目录。',
         '完整排程、事件、资源占用及决策见cases/；stage_records.csv提供可直接读取的阶段记录。协议固定实例、模型及历史结果SHA，结束时再次核验。没有依据结果修改规则。',
         '复现：python -m formal_benchmark.run_final_cdr_f9 --all；已完成记录校验后跳过，不重复运行。结果更正须新版本。']
        (OUT/'三种CDR规则补充实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
        files.extend(dict(path=q.name,sha256=sha256(q)) for q in sorted(OUT.iterdir()) if q.is_file())
        immutable(OUT/'CDR_COMPLETED.json',dict(records=36,legal=36,protocol_sha=sha256(OUT/'protocol.json'),files=files))
    verify_completed()
def verify_completed():
    path=OUT/'CDR_COMPLETED.json'
    if path.exists():
        for r in read(path)['files']:
            if sha256(OUT/r['path'])!=r['sha256']:raise ValueError('Completed result modified')
def main():
    a=argparse.ArgumentParser();a.add_argument('--all',action='store_true');a.add_argument('--prepare',action='store_true');a.add_argument('--evaluate',action='store_true');a.add_argument('--report',action='store_true');args=a.parse_args()
    verify_completed();p=prepare()
    if args.all or args.evaluate:run(p)
    if args.all or args.report:report(p)
if __name__=='__main__':main()
