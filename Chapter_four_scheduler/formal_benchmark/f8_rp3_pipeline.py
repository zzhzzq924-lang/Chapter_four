"""RP3 data/protocol adapter; execute the unchanged F8 training functions."""
from pathlib import Path
import importlib.util
import json
from model import load_instance
from . import f8_pipeline as f8
from .f8_rp3_data import check_training_source
from .f7_data import ROOT, OUT as F7_OUT, write, config
from .unified import sha256

DATA = ROOT/'reports/P4_C04_F8_RP3_FACTORIAL_DATA'
OUT = ROOT/'reports/P4_C04_F8_RP3_FORMAL_TRAINING'
PIN = '515a2afbeabcb5e0d5fa16e1a126583290a228a21fd70f3b024c7b1a3d982afe'
OLD = ROOT/'reports/P4_C04_F8_GAE_DENSE_REWARD'


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def historical_receipt():
    expected=read(ROOT/'configs/f8_rp3_original_f8_receipt.json')
    actual=read(OLD/'evaluation_complete.json')
    if actual!=expected:raise ValueError('Original F8 PR32 receipt mismatch')
    # SHA checks only; do not open holdout instances or scheduling scores here.
    for rel,digest in expected['case_hashes'].items():
        if sha256(OLD/rel)!=digest:raise ValueError('Missing/changed historical F8 case: '+rel)
    return expected


def validate_data():
    return check_training_source(DATA,expected_manifest_sha=PIN)


def freeze_protocol(root):
    root=Path(root).resolve()
    if root!=OUT.resolve():raise ValueError('Use independent RP3 training root')
    validate_data();historical_receipt()
    old=read(OLD/'protocol.json')
    for model in old['models']:
        if sha256(ROOT/model['path'])!=model['sha256']:raise ValueError('Initial Actor SHA changed')
    # Frozen instance source metadata only, never use old lower training samples.
    f8.frozen_f7_manifest()
    sources={p.relative_to(ROOT).as_posix():sha256(p)
             for d in ('formal_benchmark','upper','lower','engine','model','allocation','validation','evaluation')
             for p in sorted((ROOT/d).rglob('*.py'))}
    value=dict(version='f8-rp3-formal-training-v1',base_commit='45687f057fc0959e49c989fe38632825c6230cb1',
        data_root=DATA.relative_to(ROOT).as_posix(),data_sha=PIN,
        isolation_sha=sha256(DATA/'isolation_audit.json'),publication_sha=sha256(DATA/'published.json'),
        f7_manifest_sha=sha256(F7_OUT/'data_manifest.json'),f7_protocol_sha=sha256(F7_OUT/'protocol.json'),
        original_f8_protocol_sha=sha256(OLD/'protocol.json'),original_f8_receipt_sha=sha256(OLD/'evaluation_complete.json'),
        config_sha=sha256(ROOT/'configs/f8_training_refinement.json'),models=old['models'],
        seeds=list(f8.SEEDS),lower=dict(config('lower'),lr=.0002),upper=config('upper'),
        critic=dict(epochs=10,batch=128,lr=.0003,rollouts_per_instance=2),
        lower_physical_budget=18000,lower_update=200,lower_validation=1500,
        bc_epochs=10,upper_episodes=600,upper_update=12,upper_validation=60,sources=sources)
    value=json.loads(json.dumps(value));path=root/'protocol.json'
    if path.exists():
        if read(path)!=value:raise ValueError('RP3 protocol changed')
    else:write(path,value)
    return sha256(path)


def training_instances(root):
    if Path(root).resolve()!=OUT.resolve():raise ValueError('Wrong RP3 root')
    manifest=validate_data()
    return [load_instance(DATA/r['path']) for r in manifest['records']]


def adapter():
    # Isolate orchestration globals; no patches to the imported original module.
    # Algorithms, trajectory collectors, optimizers and training loops are the
    # exact original F8 functions imported by the isolated orchestration module.
    spec=importlib.util.spec_from_file_location('formal_benchmark._rp3_f8_adapter',Path(f8.__file__))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.freeze_protocol=freeze_protocol
    module._training=training_instances
    return module
