"""New, content-deduplicated 12/6/9 bank and common fixed local training bank."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
from model import generate_instance,save_instance,load_instance,FactoryAssignment,feasible_factories_by_order
from allocation.coordinator import project_factory
from upper.h2 import subset
from formal_benchmark.unified import ROOT,read,write,sha256

OUT=ROOT/'reports/P4_C04_F0_RP3'
BASE='a5f8594be30ca161fbe25cf8fe2cac54c6c76179'
SEEDS=(20262111,20262112,20262113)


def content_digest(instance):
    value=instance.to_dict()
    for k in ('id','generation_config','time_upper_bound'):value.pop(k,None)
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def recipe(k):
    staggered=k%3!=0
    return dict(orders=4+k%7,stages_per_order=3+k%4,topology=('chain','fork_join','random')[k%3],
                duration_range=[2,10],release_time=8 if staggered else 0,
                qualification_probability=.75+.05*(k%3),conflict_probability=.3+.3*(k%2),
                mode_weights={'H':1,'R':1,'H/R':1,'H&R':1+k%3},
                factories=[dict(workers=1+(k+j)%2,robots=1+(k+j+1)%2,stations=1+(k+2*j)%3,
                                duration_multiplier=1+j%2) for j in range(2+k%2)])


def assignment(instance,kind,seed=0):
    feasible=feasible_factories_by_order(instance);rng=random.Random(seed)
    return FactoryAssignment(tuple((o.id,(feasible[o.id][n%len(feasible[o.id])] if kind=='round_robin' else rng.choice(feasible[o.id])))
                                   for n,o in enumerate(instance.orders)))


def freeze_data():
    path=OUT/'data_manifest.json'
    if path.exists():
        data=read(path)
        for r in data['instances']+data['local_train']:
            if sha256(OUT/r['path'])!=r['sha256']:raise ValueError('Frozen aligned data changed')
        return data
    OUT.mkdir(parents=True,exist_ok=True);old=set()
    for folder in ['P4_C03_H2','P4_C03_H3_RP1','P4_C04_F0_RP1']:
        for p in (ROOT/'reports'/folder/'instances').glob('*.json'):
            old.add(content_digest(load_instance(p)))
    rows=[];local=[];seen=set();objects={}
    for split,count,offset in [('train',12,20263000),('validation',6,20263100),('test',9,20263200)]:
        for k in range(count):
            cfg=recipe(k);seed=offset+k;i=generate_instance(cfg,seed)
            orders=tuple(replace(o,release_time=(n%4)*(1+k%2) if cfg['release_time'] else 0) for n,o in enumerate(i.orders))
            bound=max(o.release_time for o in orders)+sum(max(q.duration for q in i.alternatives if q.stage_id==s.id) for s in i.stages)
            meta=i.generation_config | dict(aligned_postprocessing='release=(order_index mod4)*(1+k mod2), or all0; recompute safe serial upper bound',recipe_index=k)
            i=replace(i,id=f'aligned_{split}_{k:02d}',orders=orders,time_upper_bound=bound,generation_config_json=json.dumps(meta,sort_keys=True))
            digest=content_digest(i)
            if digest in old or digest in seen:raise ValueError('Duplicate scheduling content, ignoring IDs/seeds/upper bounds')
            seen.add(digest);rel=f'instances/{i.id}.json';save_instance(i,OUT/rel);objects[i.id]=i
            max_candidates=max(sum(q.factory_id==f.id for q in i.alternatives) for f in i.factories)+1
            if max_candidates>512:raise ValueError('Predefined capacity512 insufficient; choose new data protocol before training')
            rows.append(dict(id=i.id,split=split,path=rel,seed=seed,config=cfg,sha256=sha256(OUT/rel),
                             instance_digest=i.digest,content_digest=digest,orders=len(i.orders),stages=len(i.stages),
                             factories=len(i.factories),max_candidates=max_candidates,release_times=sorted({o.release_time for o in orders})))
            if split=='train':
                # Both algorithms use exactly this bank and identical cyclic order.
                for variant in ('round_robin','seeded_uniform'):
                    a=assignment(i,variant,seed+10000)
                    context=subset(i,{o.id for o in i.orders})
                    for f in i.factories:
                        p=project_factory(context,a,f.id)
                        if p is None:continue
                        name=f'{i.id}_{variant}_{f.id}';p=replace(p,id=name)
                        file=f'local_train/{name}.json';save_instance(p,OUT/file)
                        local.append(dict(id=name,path=file,parent=i.id,variant=variant,factory=f.id,
                                          assignment=a.order_to_factory,sha256=sha256(OUT/file),instance_digest=p.digest))
    data=dict(version='aligned-12-6-9-v1',base_commit=BASE,seeds=SEEDS,instances=rows,local_train=local,
              duplicate_rule='ignore ID, generator metadata and safe upper bound; compare complete resources/orders/DAG/alternatives',
              historical_content_count=len(old),split_seed_ranges=dict(train=[20263000,20263011],validation=[20263100,20263105],test=[20263200,20263208]))
    write(path,data);return data


def dataset(split,*,evaluation=False):
    if split=='test' and not (evaluation and (OUT/'selection_complete.json').exists()):
        raise PermissionError('Test scheduling gated until all six training/selection runs complete')
    data=freeze_data();return {r['id']:load_instance(OUT/r['path']) for r in data['instances'] if r['split']==split}


def local_bank():
    data=freeze_data();return {r['id']:load_instance(OUT/r['path']) for r in data['local_train']}
