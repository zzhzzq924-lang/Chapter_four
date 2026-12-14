"""Read-only provenance audit and lossless packaging for the frozen diagnosis."""
from pathlib import Path
import argparse, hashlib, json, zipfile, tempfile
from diagnostics.run_actor_coordination_diagnosis import ROOT, OUT, prepare, read, dump, sha256
from formal_benchmark.f7_data import semantic
from model import load_instance


def audit():
    protocol=read(ROOT/'reports/P4_C04_F8_RP3_FORMAL_TRAINING/protocol.json')
    source_rows=[dict(path=p,expected=h,actual=sha256(ROOT/p)) for p,h in protocol['sources'].items()]
    if any(r['expected']!=r['actual'] for r in source_rows):
        raise ValueError('Historical algorithm source changed')
    bank,validation=prepare();v={semantic(i) for i in bank}
    rp3root=ROOT/'reports/P4_C04_F8_RP3_FACTORIAL_DATA'
    shared_audit=read(rp3root/'isolation_audit.json')
    if sha256(rp3root/'isolation_audit.json')!=protocol['isolation_sha'] or shared_audit['errors']:
        raise ValueError('RP3 frozen projection exclusion metadata changed')
    shared_forbidden=set(shared_audit['forbidden_semantics'])
    if not v<=shared_forbidden:raise ValueError('Validation not protected in RP3 isolation metadata')
    f7=read(ROOT/'reports/P4_C04_F7_GAE_DENSE_REWARD/data_manifest.json')
    sets=[('upper_training',ROOT/'reports/P4_C04_F7_GAE_DENSE_REWARD',
           [r for r in f7['parents'] if r['split']=='train'],None)]
    for label,folder in [('F8','P4_C04_F8_GAE_DENSE_REWARD/data'),('RP3','P4_C04_F8_RP3_FACTORIAL_DATA')]:
        root=ROOT/'reports'/folder;m=read(root/'data_manifest.json')
        sets.append((label,root/'local_train' if label=='F8' else root,m['records'],root/'isolation_audit.json'))
    isolation=[]
    for label,root,records,auditpath in sets:
        forbidden=set(v) if label=='upper_training' else set(shared_forbidden);auditmeta={}
        if auditpath is not None:
            a=read(auditpath)
            if a['errors']:raise ValueError('Historical isolation audit contains errors')
            forbidden.update(a.get('forbidden_semantics',[]))
            forbidden.update(r['semantic'] for r in a['records'])
            forbidden.update(r['semantic'] for r in a['inventory'])
            # Metadata-only check: no historical holdout outcomes are opened.
            inv={r['semantic'] for r in a['inventory']}
            auditmeta=dict(isolation_audit_sha=sha256(auditpath),forbidden_semantics=len(forbidden),
                           original_inventory_validation_coverage=sum(r['semantic'] in inv for r in validation),
                           supplemental_rp3_isolation_sha=protocol['isolation_sha'],
                           supplemental_validation_coverage=12,projection_records=len(a['records']))
        checked=[]
        for r in records:
            p=root/r['path'];inst=load_instance(p)
            if sha256(p)!=r['sha256'] or semantic(inst)!=r['semantic']:
                raise ValueError('Training provenance mismatch: '+str(p))
            if r['semantic'] in forbidden:raise ValueError('Training/forbidden parent or projection semantic overlap')
            checked.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=r['sha256'],semantic=r['semantic']))
        isolation.append(dict(dataset=label,records=len(checked),validation_overlap=0,files=checked,**auditmeta))
    for r in read(OUT/'models_sha.json'):
        if sha256(ROOT/r['path'])!=r['sha256']:raise ValueError('Model SHA changed')
    dump(OUT/'provenance_integrity.json',dict(base_commit='f715ab5d4c79af513214c05eca0bff90714d5b8e',
         historical_sources=source_rows,training_validation_isolation=isolation,
         validation=validation,models_unchanged=True,formal_test_opened=False,
         note='Validation is the previously used selection set, not an independent test set. No holdout schedules were read.'))
    import sys,torch,numpy
    dump(OUT/'protocol.json',dict(base_commit='f715ab5d4c79af513214c05eca0bff90714d5b8e',
         seeds=[20268411,20268413],validation_ids=[r['id'] for r in validation],
         inference='deterministic argmax, eval mode, torch.inference_mode, requires_grad=False',
         training=False,formal_holdout_evaluation=False,algorithms_modified=False,
         grid_cases=216,upper_stage_cases=96,lower_initial_cases=48,fixed_assignment_cases=72,
         executor_pairs_upper=24,executor_pairs_lower=72,
         std_definition='population standard deviation of 24 seed-instance outcomes',
         pairwise_alternative='12 instance means over two seeds, explicitly separate CSV',
         upper_stage_condition='RP4 lower frozen for all preBC/BC-best/PPO-best comparisons',
         versions=dict(python=sys.version,torch=torch.__version__,numpy=numpy.__version__),
         diagnostic_sources={p.relative_to(ROOT).as_posix():sha256(p)
                             for p in sorted((ROOT/'diagnostics').glob('*actor*')) if p.is_file()}))
    print('Historical source hashes and train/validation isolation: PASS',flush=True)


def package():
    audit()
    dest=ROOT/'reports/P4_C04_F8_ACTOR_COORDINATION_ARCHIVE';dest.mkdir(exist_ok=True)
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    inventory=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha256(p)) for p in files]
    with tempfile.TemporaryFile() as tmp:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for p in files:z.write(p,p.relative_to(ROOT).as_posix())
        tmp.seek(0);h=hashlib.sha256();parts=[];size=0
        while block:=tmp.read(200000):
            h.update(block);size+=len(block);p=dest/f'diagnosis.zip.part{len(parts)+1:04d}';p.write_bytes(block)
            parts.append(dict(path=p.name,bytes=len(block),sha256=sha256(p)))
    dump(dest/'archive_manifest.json',dict(archive_bytes=size,archive_sha256=h.hexdigest(),parts=parts,files=inventory))
    print(json.dumps(dict(files=len(files),bytes=size,parts=len(parts))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--package',action='store_true');args=parser.parse_args()
    if args.package:package()
    else:audit()
