"""F7 frozen parent-grouped data with label-normalized semantic isolation."""
from dataclasses import replace
from pathlib import Path
import hashlib,json,random
from collections import Counter
from model import generate_instance,load_instance,save_instance,compile_alternatives,feasible_factories_by_order,FactoryAssignment
from allocation.coordinator import project_factory
from engine import EventEnv,StartAction
from validation.consistency import check_schedule
from .f2_data import bank as old_bank,BUDGET as F2B
from .f1_data import _recipe
from .unified import sha256

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/P4_C04_F7_GAE_DENSE_REWARD'
SEEDS=(20268411,20268413)
DOC_COMMIT='b3384474ce216306ab790047197fbf330c9e4282'
EXPECTED_LOWER={20268411:'cd613788b159a8d88db1bcf32680451f00e6b8270d7629b98147c71b17f517de',20268413:'0948e33b59a60219bc3e723eb08b9a0484e5b622ce8f95d77e482d426cdf3f38'}

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(path)

def semantic(instance):
    """Ignore nominal IDs, generator metadata, paths and safe serial bounds."""
    data=instance.to_dict()
    for k in ('id','generation_config','time_upper_bound'):data.pop(k,None)
    groups={'factories':'factory','workers':'worker','robots':'robot','stations':'station','orders':'order','tasks':'task','stages':'stage','alternatives':'alternative'}
    maps={kind:{r['id']:f'{kind}{n}' for n,r in enumerate(data[group])} for group,kind in groups.items()}
    maps['object']={x:f'object{n}' for n,x in enumerate(data['object_ids'])}
    refs={'factory_id':'factory','worker_id':'worker','robot_id':'robot','station_id':'station','order_id':'order','task_id':'task','stage_id':'stage',
          'worker_ids':'worker','robot_ids':'robot','station_ids':'station','eligible_station_ids':'station','task_ids':'task','stage_ids':'stage','predecessors':'stage','object_ids':'object'}
    for group,kind in groups.items():
        for row in data[group]:
            row['id']=maps[kind][row['id']]
            for key,target in refs.items():
                if key not in row:continue
                v=row[key]
                row[key]=sorted(maps[target][x] for x in v) if isinstance(v,list) else maps[target].get(v) if v is not None else None
        if group=='alternatives':
            # Alternative list position/ID does not change scheduling content.
            for row in data[group]:row.pop('id')
            data[group]=sorted(data[group],key=lambda x:json.dumps(x,sort_keys=True))
    data['object_ids']=list(maps['object'].values())
    data['collaboration_pairs']=sorted([maps['worker'][h],maps['robot'][r]] for h,r in data['collaboration_pairs'])
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def allocation(inst,kind='round_robin',seed=0):
    feasible=feasible_factories_by_order(inst);rng=random.Random(seed);loads={f.id:0 for f in inst.factories};pairs=[]
    for n,o in enumerate(inst.orders):
        choices=sorted(feasible[o.id])
        if kind=='round_robin':f=choices[n%len(choices)]
        elif kind=='random':f=rng.choice(choices)
        elif kind=='MLF':
            costs={f:sum(min(q.duration for q in inst.alternatives if q.factory_id==f and q.stage_id==s.id) for s in inst.stages if s.order_id==o.id) for f in choices}
            f=min(choices,key=lambda f:(loads[f]+costs[f],f));loads[f]+=costs[f]
        else:raise ValueError(kind)
        pairs.append((o.id,f))
    return FactoryAssignment(tuple(pairs))

def feasible_schedule(inst):
    env=EventEnv(inst)
    for _ in range(3*len(inst.stages)+len(inst.orders)+5):
        if env.terminated:break
        legal=env.get_legal_actions();starts=[a for a in legal if isinstance(a,StartAction)]
        env.step(starts[0] if starts else legal[-1])
    if not env.terminated:raise RuntimeError('Feasibility replay incomplete')
    return check_schedule(inst,env.get_schedule()).require_valid().Cmax

def history():
    parents={};single=set();paths=[];errors=[]
    for p in sorted((ROOT/'reports').rglob('*.json')):
        if OUT in p.parents or not any(x in ('instances','train','validation','local_train','data') for x in p.parts):continue
        try:
            d=json.loads(p.read_text(encoding='utf8'))
            if not isinstance(d,dict) or not {'orders','stages','alternatives','factories'}<=d.keys():continue
            inst=load_instance(p);digest=semantic(inst)
            paths.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha256(p),semantic=digest))
            if len(inst.factories)>1:parents.setdefault(digest,inst)
            else:single.add(digest)
        except Exception as e:errors.append(dict(path=p.relative_to(ROOT).as_posix(),error=str(e)))
    derived=set(single)
    for inst in parents.values():
        for k,seed in [('round_robin',0),('MLF',0),('random',20268700)]:
            ass=allocation(inst,k,seed)
            for f in inst.factories:
                p=project_factory(inst,ass,f.id)
                if p:derived.add(semantic(p))
    return set(parents)|single,derived,paths,errors

def prepare():
    if (OUT/'data_manifest.json').exists():
        d=json.loads((OUT/'data_manifest.json').read_text(encoding='utf8'))
        for r in d['parents']+d['local_train']+d['validation_local']:
            if sha256(OUT/r['path'])!=r['sha256']:raise ValueError('F7 instance changed')
        return d
    OUT.mkdir(parents=True,exist_ok=True)
    old,old_local,history_paths,errors=history();seen=set(old);parents=[];objects={};rejections=[];seed=20268700
    def admit(inst,split,origin,config=None,generation_seed=None):
        compile_alternatives(inst);ass=allocation(inst)
        for f in inst.factories:
            local=project_factory(inst,ass,f.id)
            if local:feasible_schedule(local)
        p=OUT/split/(inst.id+'.json');save_instance(inst,p)
        objects[inst.id]=inst
        parents.append(dict(id=inst.id,split=split,origin=origin,path=p.relative_to(OUT).as_posix(),sha256=sha256(p),
            semantic=semantic(inst),seed=generation_seed,config=config,orders=len(inst.orders),stages=len(inst.stages),factories=len(inst.factories)))
    for split in ('train','validation'):
        for inst in old_bank(split).values():admit(inst,split,'F2 original, same split only')
        target=20 if split=='train' else 4
        for size in ('small','medium','large'):
            group=lambda n:'small' if n<=5 else 'medium' if n==6 else 'large'
            existing=sum(r['split']==split and group(r['orders'])==size for r in parents)
            for k in range(target-existing):
                while True:
                    current_seed=seed;seed+=1;cfg=_recipe(current_seed%997)
                    cfg['orders']=(4+(k%2)) if size=='small' else 6 if size=='medium' else 7+(k%2)
                    cfg['topology']=('chain','fork_join','random')[k%3]
                    cfg['mode_weights']={'H':1,'R':1,'H/R':1,'H&R':1+k%3}
                    cfg['release_time']=0 if k%4==0 else 4+(k%3)
                    try:
                        inst=generate_instance(cfg,current_seed);inst=replace(inst,id=f'f7_{split}_{size}_{k:02d}')
                        dg=semantic(inst)
                        if dg in seen:raise ValueError('Historical or split semantic duplicate')
                        admit(inst,split,'new generated',cfg,current_seed);seen.add(dg);break
                    except Exception as e:rejections.append(dict(seed=current_seed,config=cfg,error=str(e)))
    local=[];val_local=[];used=set(old_local);train_parent_digests={r['semantic'] for r in parents if r['split']=='train'}
    val_parent_digests={r['semantic'] for r in parents if r['split']=='validation'}
    if train_parent_digests & val_parent_digests:raise ValueError('Parent split leakage')
    for row in parents:
        inst=objects[row['id']]
        if row['split']=='validation':
            ass=allocation(inst)
            for f in inst.factories:
                p=project_factory(inst,ass,f.id)
                if p:
                    file=OUT/'validation_local'/(inst.id+'_'+f.id+'.json');save_instance(p,file)
                    val_local.append(dict(id=file.stem,parent=inst.id,factory=f.id,assignment=ass.order_to_factory,path=file.relative_to(OUT).as_posix(),sha256=sha256(file),semantic=semantic(p)))
            continue
        admitted=0
        # Three distinct projections per training parent, deterministic candidate
        # enumeration independent of learning outcomes. Subsets supply novelty
        # for original parents whose full projections occurred historically.
        for variant in range(200):
            ass=allocation(inst,('round_robin','MLF','random')[variant%3],20268700+variant)
            pairs=ass.order_to_factory
            if variant>=3:
                keep={o.id for j,o in enumerate(inst.orders) if (j+variant//3)%(2+variant%3)!=0}
                pairs=tuple((o,f) for o,f in pairs if o in keep)
            ass=FactoryAssignment(pairs)
            for f in inst.factories:
                p=project_factory(inst,ass,f.id)
                if not p:continue
                dg=semantic(p)
                if dg in used:continue
                feasible_schedule(p);used.add(dg)
                name=f'{inst.id}_local_{admitted}_{f.id}';p=replace(p,id=name);file=OUT/'local_train'/(name+'.json');save_instance(p,file)
                local.append(dict(id=name,parent=inst.id,parent_semantic=row['semantic'],variant=variant,assignment=ass.order_to_factory,
                    factory=f.id,path=file.relative_to(OUT).as_posix(),sha256=sha256(file),semantic=dg,orders=len(p.orders),stages=len(p.stages),
                    workers=len(p.workers),robots=len(p.robots),stations=len(p.stations),modes=dict(Counter(q.mode for q in p.alternatives))))
                admitted+=1
                if admitted==3:break
            if admitted==3:break
        if admitted!=3:raise ValueError('Could not form three unique safe projections: '+inst.id)
    if len(local)!=180 or len({r['semantic'] for r in local})!=180 or {r['semantic'] for r in local}&{r['semantic'] for r in val_local}:raise ValueError('Projection split isolation failed')
    d=dict(version='f7-parent-grouped-60-12-180-v1',parents=parents,local_train=local,validation_local=val_local)
    write(OUT/'data_manifest.json',d)
    write(OUT/'split_audit.json',dict(historical_inputs=history_paths,historical_parent_or_single_count=len(old),historical_projection_count=len(old_local),
        scan_errors=errors,rejections=rejections,parent_overlap=0,train_validation_projection_overlap=0,
        training_projection_historical_overlap=len({r['semantic'] for r in local}&old_local),train_parent_coverage=len({r['parent'] for r in local}),
        original_reuse='Only original 12 train/6 validation parents reused in their own splits; training projections chosen semantically novel even for original parents'))
    write(OUT/'data_statistics.json',dict(train_parents=sum(r['split']=='train' for r in parents),validation_parents=sum(r['split']=='validation' for r in parents),
        local_train=len(local),validation_local=len(val_local),distribution={s:dict(Counter(r['orders'] for r in parents if r['split']==s)) for s in ('train','validation')},
        legacy_9_10_order_note='Original parents retained, including 9/10 orders; >=7 counted in large group. New parents have 4-8 orders.'))
    return d

def bank(split):
    data=prepare();rows=data['local_train'] if split=='local_train' else data['validation_local'] if split=='validation_local' else [r for r in data['parents'] if r['split']==split]
    return {r['id']:load_instance(OUT/r['path']) for r in rows}

def source_lower(seed):return ROOT/f'reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training/{seed}/best.pt'
def source_upper(seed):return ROOT/f'reports/P4_C04_F4_THREE_COMPARISON/training/{seed}/best.pt'

def config(layer):return dict(F2B[layer+'_ppo'],advantage_mode='gae_fixed_active_normalized_v1',gae_lambda=.95)

def freeze_protocol():
    data=prepare()
    models=[]
    for seed in SEEDS:
        p=source_lower(seed)
        if sha256(p)!=EXPECTED_LOWER[seed]:raise ValueError('RP4 selected lower hash differs')
        for layer,p in [('lower',p),('upper',source_upper(seed))]:models.append(dict(seed=seed,layer=layer,path=p.relative_to(ROOT).as_posix(),sha256=sha256(p)))
    sources={p.relative_to(ROOT).as_posix():sha256(p) for folder in ('upper','lower','formal_benchmark','tests') for p in sorted((ROOT/folder).glob('*f7*.py'))}
    protocol=dict(base='3c545117409c4b7a4efade78ea2e858c4885e272',document_commit=DOC_COMMIT,seeds=SEEDS,data_sha=sha256(OUT/'data_manifest.json'),models=models,sources=sources,
        lower=config('lower'),upper=config('upper'),physical_budget=18000,lower_update=200,lower_validation=1500,upper_episodes=600,upper_update=12,upper_validation=60,
        BC=dict(epochs=10,lr=.0003,batch=64,grad_clip=.5,critic_coeff=.5),
        lambda_semantics='gamma=1; physical START or clock advance lambda=.95; zero-time pure PASS lambda=1; upper each allocation lambda=.95',
        objective='Telescoping return exactly -actual Cmax/original scale; no extra penalties',
        historical_integrity={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'reports/P4_C04_F6_TEN_COMPARISON').rglob('*') if p.is_file()})
    path=OUT/'protocol.json'
    # JSON normalizes tuples; compare via roundtrip.
    protocol=json.loads(json.dumps(protocol))
    if path.exists():
        if json.loads(path.read_text(encoding='utf8'))!=protocol:raise ValueError('F7 source/config protocol changed')
    else:write(path,protocol)
    return protocol
