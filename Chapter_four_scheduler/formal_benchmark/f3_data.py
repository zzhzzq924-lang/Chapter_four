"""Frozen F3 protocol derived from F2 inputs and a fresh 12-case holdout."""
from pathlib import Path
from dataclasses import replace
import json, shutil
from model import generate_instance, save_instance, load_instance
from .f2_data import OUT as F2, BASE as F2_BASE, SEEDS, resolve as f2resolve
from .f2_data import bank as f2bank, prepare as f2prepare
from .f1_data import _recipe
from .aligned_data import ROOT, content_digest
from .unified import sha256, read

OUT=ROOT/'reports/P4_C04_F3_RELEASE_GA'
SEEDS=tuple([20268411,20268412,20268413])
ALGORITHMS=('F3-PPO-MAPPO','GA')
BASE='6120ebe112d400b67d02fa3cde141f199cb85fc0'
BUDGET=dict(required_lower_physical=6000,required_upper_episodes=240,
            lower_physical=1200, upper_episodes=12, lower_validate=600,
            upper_validate=60, ga_teacher_population=24, ga_teacher_generations=5,
            ga_population=24,ga_generations=20)

def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',
                 encoding='utf8',newline='\n')

def prepare():
    p=OUT/'protocol.json'
    if p.exists(): return read(p)
    f2=f2prepare()
    for d in ('train','validation','local_train'):
        for row in f2['inputs']:
            if row['split']==d:
                src=F2/row['path']; dst=OUT/d/(row['id']+'.json');dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    hist=set(f2['history'].values())|{r['content'] for r in f2['inputs']}
    tests=[]
    specs=[(4,'chain',2),(4,'fork_join',3),(5,'random',2),(5,'fork_join',3),
           (6,'chain',2),(6,'fork_join',3),(6,'random',2),(6,'chain',3),
           (7,'fork_join',2),(7,'random',3),(8,'chain',2),(8,'fork_join',3)]
    for k,(n,topo,nf) in enumerate(specs):
        cfg=_recipe(70+k)
        cfg['orders']=n;cfg['topology']=topo
        cfg['factories']=cfg['factories'][:nf]
        if nf==3 and len(cfg['factories'])<3:
            cfg['factories']=cfg['factories']+[{'workers':1,'robots':1,'stations':1,'duration_multiplier':3}]
        seed=20268600+k
        while True:
            inst=generate_instance(cfg,seed)
            inst=replace(inst,id=f'f3_holdout_{k:02d}')
            dg=content_digest(inst)
            if dg not in hist: break
            seed+=12
        hist.add(dg)
        dst=OUT/'instances'/(inst.id+'.json');save_instance(inst,dst)
        tests.append(dict(id=inst.id,seed=seed,config=cfg,content=dg,path=dst.relative_to(OUT).as_posix(),sha256=sha256(dst),
                          orders=n,factories=nf,stages=len(inst.stages),size='small' if n<=5 else 'medium' if n==6 else 'large'))
    write(p,dict(base=BASE,seeds=list(SEEDS),algorithms=list(ALGORITHMS),budget=BUDGET,
                 train=[r['id'] for r in f2['inputs'] if r['split']=='train'],
                 validation=[r['id'] for r in f2['inputs'] if r['split']=='validation'],
                 local_train=[r['id'] for r in f2['inputs'] if r['split']=='local_train'],
                 tests=tests,source_protocol=sha256(F2/'protocol.json'),
                 isolation='12 new instances, content digest disjoint from F2 history and inputs'))
    return read(p)

def resolve3(row):
    p=(OUT/row['path']).resolve()
    if not p.is_relative_to(OUT.resolve()) or sha256(p)!=row['sha256']:raise ValueError('F3 artifact digest mismatch')
    return p

def bank(split):
    d=prepare()
    if split=='test': return {r['id']:load_instance(resolve3(r)) for r in d['tests']}
    ids=set(d[split])
    root={'train':F2/'train','validation':F2/'validation','local_train':F2/'local_train'}[split]
    return {i:load_instance(root/(i+'.json')) for i in ids}
