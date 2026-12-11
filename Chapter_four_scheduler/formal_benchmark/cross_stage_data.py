"""Reuse RP3 training/validation bytes; freeze a genuinely new test bank."""
from dataclasses import replace
import json
from model import generate_instance,save_instance,load_instance,FactoryAssignment,feasible_factories_by_order
from .aligned_data import ROOT,OUT as RP3,SEEDS,recipe,content_digest,assignment,freeze_data,local_bank,dataset
from .unified import read,write,sha256

OUT=ROOT/'reports/P4_C04_F0_RP5'
BASE='728d79a0614541e767bb3125413fbe052f3a69b5'
LABELS=('round_robin','seeded_uniform','reverse_round_robin')


def allocations(i,k):
    feasible=feasible_factories_by_order(i)
    return dict(round_robin=assignment(i,'round_robin'),seeded_uniform=assignment(i,'seeded_uniform',20268000+k),
                reverse_round_robin=FactoryAssignment(tuple((o.id,feasible[o.id][(-1-n)%len(feasible[o.id])])
                                                           for n,o in enumerate(i.orders))))


def prepare():
    path=OUT/'data_manifest.json'
    if path.exists():
        data=read(path)
        for p,h in data['historical_protected'].items():
            if sha256(ROOT/p)!=h:raise ValueError('Historical RP3/core file changed: '+p)
        for r in data['tests']:
            if sha256(OUT/r['path'])!=r['sha256']:raise ValueError('Frozen RP5 test changed')
        return data
    old=freeze_data();seen={r['content_digest'] for r in old['instances']}
    # Additional older banks are excluded by content, without reading scores.
    for stage in ('P4_C03_H2','P4_C03_H3_RP1','P4_C04_F0_RP1'):
        for p in (ROOT/'reports'/stage/'instances').glob('*.json'):seen.add(content_digest(load_instance(p)))
    protected={str(p.relative_to(ROOT).as_posix()):sha256(p) for p in RP3.rglob('*') if p.is_file()}
    protected.update(read(RP3/'source_freeze.json'))
    
    previous=ROOT/'reports/P4_C04_F0_RP4'
    for p in (previous/'instances').glob('*.json'):seen.add(content_digest(load_instance(p)))
    protected.update({p.relative_to(ROOT).as_posix():sha256(p) for p in previous.rglob('*') if p.is_file()})
    protected.update(read(previous/'source_versions.json')['new_source_sha256'])
    tests=[]
    for k in range(12):
        cfg=recipe(k);seed=20267000+k;i=generate_instance(cfg,seed)
        orders=tuple(replace(o,release_time=(n%4)*(1+k%2) if cfg['release_time'] else 0) for n,o in enumerate(i.orders))
        bound=max(o.release_time for o in orders)+sum(max(q.duration for q in i.alternatives if q.stage_id==s.id) for s in i.stages)
        meta=i.generation_config|dict(rp4_postprocessing='same RP3 release rule; safe serial horizon',recipe_index=k)
        i=replace(i,id=f'warm_test_{k:02d}',orders=orders,time_upper_bound=bound,generation_config_json=json.dumps(meta,sort_keys=True))
        digest=content_digest(i)
        if digest in seen:raise ValueError('Duplicate scheduling content')
        seen.add(digest);p=OUT/f'instances/{i.id}.json';save_instance(i,p)
        tests.append(dict(id=i.id,path=p.relative_to(OUT).as_posix(),seed=seed,config=cfg,sha256=sha256(p),
                          content_digest=digest,instance_digest=i.digest,
                          assignments={name:a.order_to_factory for name,a in allocations(i,k).items()}))
    data=dict(base_commit=BASE,train_manifest_sha=sha256(RP3/'data_manifest.json'),
              training=old['instances'][:12],validation=[r for r in old['instances'] if r['split']=='validation'],
              local_train=old['local_train'],tests=tests,historical_protected=protected,
              test_rule='only static JSON/hash/assignments before three validation selections; no test scores',
              normalization='fixed lower comparisons use original raw JSON, identical projection for all algorithms')
    write(path,data);return data


def test_bank(*,evaluation=False):
    if not evaluation or not (OUT/'selection_complete.json').exists():raise PermissionError('RP5 tests locked until all6 selections verified')
    data=prepare();return {r['id']:load_instance(OUT/r['path']) for r in data['tests']}
