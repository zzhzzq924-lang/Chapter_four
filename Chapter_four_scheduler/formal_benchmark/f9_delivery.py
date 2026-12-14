"""Validate and losslessly archive F9 evidence; never starts training."""
import gzip,hashlib,json,tempfile,zipfile,shutil,argparse
from pathlib import Path
from .run_f9_joint import OUT,ROOT,read,projections
from .f7_data import write,semantic
from .unified import sha256,check_result
from model import load_instance
ARCHIVE=ROOT/'reports/P4_C04_F9_ARCHIVE'

def audit():
    p=read(OUT/'protocol.json')
    if sha256(ROOT/'configs/f9_joint.json')!=p['config_sha']:raise ValueError('Config changed')
    history=read(ROOT/'reports/P4_C04_F8_RP3_FORMAL_TRAINING/protocol.json')['sources']
    for path,h in history.items():
        if sha256(ROOT/path)!=h:raise ValueError('Historical source changed: '+path)
    for entries in read(OUT/'structural_audit.json')['sources'].values():
        for r in entries:
            if sha256(ROOT/r['path'])!=r['sha256']:raise ValueError('Historical data changed')
    sources=read(ROOT/'reports/P4_C04_F8_ACTOR_COORDINATION_DIAGNOSIS/models_sha.json')
    for r in sources:
        if sha256(ROOT/r['path'])!=r['sha256']:raise ValueError('Historical weights changed')
    instances={r['id']:load_instance(OUT/r['path']) for r in p['data'] if r['split']=='test'}
    expected={(s,n,i) for s in p['config']['seeds'] for n in ('GA','DE','CDR3','F4','F8','RP3','F9') for i in instances if n!='CDR3' or s==p['config']['seeds'][0]}
    actual=set();source_shas={r['id']:r['sha256'] for r in p['data']}
    checked=[]
    for path in sorted((OUT/'test').rglob('*.json.gz')):
        with gzip.open(path,'rt',encoding='utf8') as f:obj=json.load(f)
        key=(obj['seed'],obj['algorithm'],obj['instance'])
        if key in actual or key not in expected or obj['instance_sha']!=source_shas[obj['instance']]:raise ValueError('Duplicate or wrong test identity')
        actual.add(key)
        if obj['algorithm']=='GA' and (obj['nfev']!=505 or len(obj['history'])!=505):raise ValueError('Wrong GA budget')
        if obj['algorithm']=='DE' and (obj['nfev']!=504 or len(obj['history'])!=504):raise ValueError('Wrong DE budget')
        inst=instances[obj['instance']];check_result(inst,obj['result'])
        checked.append(dict(path=path.relative_to(OUT).as_posix(),sha256=sha256(path),algorithm=obj['algorithm'],instance=obj['instance'],seed=obj['seed'],Cmax=obj['result']['Cmax']))
    if len(checked)!=156 or actual!=expected:raise ValueError(f'Require 156 identified complete test schedules, found {len(checked)}')
    for r in p['data']:
        if sha256(OUT/r['path'])!=r['sha256']:raise ValueError('New data changed')
    metadata=read(ROOT/'reports/P4_C04_F8_RP3_FACTORIAL_DATA/isolation_audit.json')
    forbidden=set(metadata['forbidden_semantics'])
    for r in p['data']:
        if r['split']!='train':forbidden.update(projections(load_instance(OUT/r['path'])))
    locals_=[(q,load_instance(q)) for q in sorted((OUT/'training').glob('*/round_*/local_train/*.json'))]
    larger={len(i.orders) for _,i in locals_ if len(i.orders)>6}
    if larger:
        from itertools import combinations
        from model import feasible_factories_by_order,FactoryAssignment
        from allocation.coordinator import project_factory
        for r in metadata['inventory']:
            if r['classification']!='forbidden':continue
            parent=load_instance(ROOT/r['path']);feasible=feasible_factories_by_order(parent)
            for factory in parent.factories:
                eligible=[o.id for o in parent.orders if factory.id in feasible[o.id]]
                for size in larger:
                    for subset in combinations(eligible,size):
                        forbidden.add(semantic(project_factory(parent,FactoryAssignment(tuple((o,factory.id) for o in subset)),factory.id)))
    for _,instance in locals_:
        if semantic(instance) in forbidden:raise ValueError('Actual local training/validation or historical projection overlap')
    write(OUT/'actual_training_isolation.json',dict(local_instances=len(locals_),forbidden_semantics=len(forbidden),overlap=0,
         extended_historical_subset_sizes=sorted(larger),files=[dict(path=q.relative_to(OUT).as_posix(),sha256=sha256(q),semantic=semantic(i),orders=len(i.orders)) for q,i in locals_]))
    for seed in p['config']['seeds']:
        receipt=read(OUT/f'training/{seed}/complete.json')
        baseline=next(r for r in read(OUT/'validation_baselines.json') if r['seed']==seed and r['algorithm']=='F4')
        if baseline['instances']!=receipt['initial']['instances']:raise ValueError('Initial F9 and frozen F4 execution disagree')
        for layer in ('upper','lower'):
            if sha256(OUT/f'training/{seed}/best_{layer}.pt')!=receipt[layer+'_sha']:raise ValueError('Selected F9 weights changed')
    write(OUT/'acceptance.json',dict(test_records=len(checked),legal=len(checked),cases=checked,
         historical_sources_verified=len(history),historical_models_verified=len(sources),
         protocol_sha=sha256(OUT/'protocol.json'),new_data_files=len(p['data']),
         sources={str(x.relative_to(ROOT)):sha256(x) for x in (ROOT/'formal_benchmark').glob('*f9*.py')}))
    print('156/156 independent schedule checks; historical SHA checks PASS',flush=True)

def package():
    audit();ARCHIVE.mkdir(exist_ok=True)
    files=sorted(p for p in OUT.rglob('*') if p.is_file());inventory=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256(p)) for p in files]
    with tempfile.TemporaryFile() as stream:
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for p in files:z.write(p,p.relative_to(ROOT).as_posix())
        stream.seek(0);parts=[];h=hashlib.sha256();size=0
        while block:=stream.read(200000):
            h.update(block);size+=len(block);p=ARCHIVE/f'f9.zip.part{len(parts)+1:04d}';p.write_bytes(block)
            parts.append(dict(path=p.name,bytes=len(block),sha256=sha256(p)))
    m=dict(parts=parts,archive_bytes=size,archive_sha256=h.hexdigest(),files=inventory)
    with gzip.open(ARCHIVE/'manifest.json.gz','wt',encoding='utf8') as f:json.dump(m,f,ensure_ascii=False)
    print(json.dumps(dict(files=len(files),parts=len(parts),bytes=size)),flush=True)

def restore(destination):
    with gzip.open(ARCHIVE/'manifest.json.gz','rt',encoding='utf8') as f:m=json.load(f)
    dest=Path(destination).resolve()
    with tempfile.TemporaryFile() as stream:
        for r in m['parts']:
            p=(ARCHIVE/r['path']).resolve()
            if p.parent!=ARCHIVE.resolve() or sha256(p)!=r['sha256']:raise ValueError('Part SHA/path mismatch')
            stream.write(p.read_bytes())
        if stream.tell()!=m['archive_bytes']:raise ValueError('Archive byte mismatch')
        stream.seek(0);h=hashlib.sha256()
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
        if h.hexdigest()!=m['archive_sha256']:raise ValueError('Archive SHA mismatch')
        stream.seek(0)
        with zipfile.ZipFile(stream) as z:
            if set(z.namelist())!={r['path'] for r in m['files']}:raise ValueError('Inventory mismatch')
            for r in m['files']:
                target=(dest/r['path']).resolve()
                if not target.is_relative_to(dest):raise ValueError('Unsafe path')
                data=z.read(r['path'])
                if len(data)!=r['bytes'] or hashlib.sha256(data).hexdigest()!=r['sha256']:raise ValueError('Member mismatch')
                if target.exists() and sha256(target)!=r['sha256']:raise FileExistsError(target)
            for r in m['files']:
                target=dest/r['path']
                if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(r['path']))
    print(f'Restored/verified {len(m["files"])} files',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',action='store_true');p.add_argument('--restore');a=p.parse_args()
    if a.restore:restore(a.restore)
    elif a.package:package()
    else:audit()
