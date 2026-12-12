"""F3 72-schedule evaluation and GA pairing."""
import json,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from formal_benchmark.algorithms.ga import search
from formal_benchmark.unified import check_result
from validation.consistency import check_schedule
from .f3_data import OUT,SEEDS,bank,prepare,write,BUDGET
from .f3_train import load_lower,load_upper
from .f3_adapters import system

def evaluate_one(key):
    a,seed,iid=key;inst=bank('test')[iid]
    out=OUT/'test'/a/str(seed)/(iid+'.json');out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():return json.loads(out.read_text(encoding='utf8'))
    t=time.perf_counter()
    if a=='GA':
        raw=search(inst,seed,population=8,generations=2)
        r=raw['result']; check_result(inst,r)
        row=dict(algorithm=a,seed=seed,instance=iid,Cmax=r['Cmax'],valid=True,
                 search_evaluations=len(raw['history']),search_seconds=raw['elapsed'],
                 schedule=r['schedule'],factory_runs=r['factory_runs'],history=raw['history'],
                 confirmations=1)
    else:
        lo=load_lower(OUT/'training'/'lower'/str(seed)/'best.pt')
        up=load_upper(OUT/'training'/'upper'/str(seed)/'best.pt')
        r=system(up,lo,inst)
        row=dict(algorithm=a,seed=seed,instance=iid,Cmax=r['Cmax'],valid=True,
                 inference_seconds=time.perf_counter()-t,schedule=r['schedule'],
                 factory_runs=r['factory_runs'],allocation_decisions=r['allocation_decisions'],
                 counts=r.get('counts',{}),lower_sha=str(seed))
        check_schedule(inst,__import__('formal_benchmark.common',fromlist=['schedule_from_dict']).schedule_from_dict(r['schedule'])).require_valid()
    out.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False),encoding='utf8')
    return row

def evaluate(workers=4):
    keys=list(product(('F3-PPO-MAPPO','GA'),SEEDS,bank('test')))
    todo=[k for k in keys if not (OUT/'test'/k[0]/str(k[1])/(k[2]+'.json')).exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool: list(pool.map(evaluate_one,todo))
    rows=[json.loads((OUT/'test'/a/str(s)/(i+'.json')).read_text(encoding='utf8')) for a,s,i in keys]
    write(OUT/'test'/'COMPLETED.json',dict(rows=len(rows),valid=sum(r['valid'] for r in rows),new_records=len(todo)))
    return rows
