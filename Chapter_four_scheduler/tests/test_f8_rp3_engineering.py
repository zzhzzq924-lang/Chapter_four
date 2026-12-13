"""Transactional publication and source gates use tiny fixtures only."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from formal_benchmark import f8_rp3_data as rp3
from formal_benchmark import f8_data as old
from model import save_instance


@pytest.fixture(scope="module")
def difficult_samples():
    result=[]
    for i,(orders,topology,workers,robots) in enumerate((
            (5,"chain",1,1), (6,"fork_join",1,2), (6,"random",2,1))):
        row=dict(stations=3,orders=orders,stages=4,topology=topology,
                 asynchronous=i!=0,qualification=.72,conflict=.18,
                 workers=workers,robots=robots,id=f"hard_fixture_{i}",seed=20269111+i)
        inst,record=rp3.generate_slot(row,old.IsolationLedger(),attempt_limit=40)
        result.append((inst,record))
    return result


@pytest.mark.parametrize("index",range(3))
def test_difficult_combinations_real_replay(index,difficult_samples,tmp_path):
    inst,record=difficult_samples[index]
    assert len(inst.stations)==3
    assert len(inst.orders) in (5,6)
    assert record['config']['qualification_probability']==.72
    assert record['competition']['has_shared_resources']
    assert record['competition']['hr_cross']
    assert record['competition']['feasible_replay']
    assert len(record['rejections'])<40
    path=tmp_path/'hard.json';save_instance(inst,path)
    rp3.verify_record(path,dict(record,sha256=rp3.sha256(path)),old.IsolationLedger())


def test_difficult_rejection_keeps_factors_and_is_reproducible(difficult_samples):
    inst,first=difficult_samples[0]
    row=deepcopy(first['factors']);before=deepcopy(row)
    rejected=[]
    for _ in range(2):
        another,record=rp3.generate_slot(row,old.IsolationLedger([old.semantic(inst)]),attempt_limit=40)
        assert row==before
        assert record['rejections'] and record['seed']>first['seed']
        assert record['competition']['hr_cross'] and record['competition']['feasible_replay']
        rejected.append((another.to_dict(),record))
    assert rejected[0]==rejected[1]


def test_bound_exhaustion_preserves_error_and_does_not_relax(monkeypatch,difficult_samples):
    row=deepcopy(difficult_samples[0][1]['factors']);calls=[]
    def reject(config,seed):
        calls.append((deepcopy(config),seed))
        raise ValueError("deliberate qualification failure")
    monkeypatch.setattr(rp3,'generate_instance',reject)
    with pytest.raises(RuntimeError,match="exhausted 3 attempts.*qualification failure"):
        rp3.generate_slot(row,old.IsolationLedger(),attempt_limit=3)
    assert [s for _,s in calls]==list(range(row['seed'],row['seed']+3))
    assert all(c['qualification_probability']==.72 and c['factories'][0]['workers']==1 for c,_ in calls)


def _tiny_builder(sample, fail=False):
    inst,record=sample
    def build(staging):
        file=staging/'local_train'/f'{inst.id}.json';save_instance(inst,file)
        if fail:
            raise RuntimeError('injected second-slot failure')
        old.write(staging/'data_manifest.json',dict(records=[dict(record,path='local_train/'+file.name,sha256=rp3.sha256(file))]))
        old.write(staging/'isolation_audit.json',dict(forbidden_semantics=[]))
    return build


def _tiny_validator(staging):
    data=json.loads((staging/'data_manifest.json').read_text(encoding='utf8'))
    for record in data['records']:
        rp3.verify_record(staging/record['path'],record,old.IsolationLedger())
    return data


def test_atomic_success_visible_only_after_readback(tmp_path,difficult_samples):
    root=tmp_path/'published'
    def verify(staging):
        assert not root.exists()
        assert not (staging/'published.json').exists()
        return _tiny_validator(staging)
    data=rp3._atomic_publish(root,_tiny_builder(difficult_samples[0]),verify)
    assert len(data['records'])==1
    receipt=json.loads((root/'published.json').read_text(encoding='utf8'))
    assert receipt['manifest_sha']==rp3.sha256(root/'data_manifest.json')
    assert not list(tmp_path.glob('.published.staging-*'))


@pytest.mark.parametrize('failure',('build','validate','publish'))
def test_failure_cleans_staging_and_same_path_can_retry(tmp_path,difficult_samples,monkeypatch,failure):
    root=tmp_path/'published'
    def verify(staging):
        _tiny_validator(staging)
        if failure=='validate':raise ValueError('injected validation failure')
    with monkeypatch.context() as scoped:
        if failure=='publish':
            def bad_rename(self,target):raise OSError('injected rename failure')
            scoped.setattr(Path,'rename',bad_rename)
        with pytest.raises((ValueError,RuntimeError,OSError),match='injected'):
            rp3._atomic_publish(root,_tiny_builder(difficult_samples[0],failure=='build'),verify)
    assert not root.exists()
    assert not list(tmp_path.glob('.published.staging-*'))
    rp3._atomic_publish(root,_tiny_builder(difficult_samples[0]),_tiny_validator)
    digest=rp3.sha256(root/'data_manifest.json')
    with pytest.raises(FileExistsError):
        rp3._atomic_publish(root,_tiny_builder(difficult_samples[1]),_tiny_validator)
    assert rp3.sha256(root/'data_manifest.json')==digest


def test_prepare_data_uses_transaction_on_candidate_failure(tmp_path,monkeypatch):
    # Exercise real public orchestration but stop at an injected first build failure.
    monkeypatch.setattr(old,'frozen_f7_manifest',lambda:{})
    monkeypatch.setattr(old,'historical_inventory',lambda m:([],[]))
    monkeypatch.setattr(old,'build_isolation_ledger',lambda p:(old.IsolationLedger(),{}))
    monkeypatch.setattr(rp3,'make_plan',lambda:[])
    monkeypatch.setattr(rp3,'sha256',lambda p:'a'*64)
    def fail(staging,*args):
        (staging/'partial.json').write_text('{}',encoding='utf8')
        raise RuntimeError('injected candidate exhaustion')
    monkeypatch.setattr(rp3,'_populate_data',fail)
    root=tmp_path/rp3.configuration()['output_name']
    with pytest.raises(RuntimeError,match='candidate exhaustion'):
        rp3.prepare_data(root,authorized=True)
    assert not root.exists() and not list(tmp_path.glob('.*.staging-*'))


@pytest.fixture
def identity_bank(tmp_path,monkeypatch):
    # Metadata fixture only: no 180 scheduling instances and no real history edits.
    history=tmp_path/'history';history.mkdir()
    for name in ('data_manifest.json','split_audit.json'):
        (history/name).write_text('{}',encoding='utf8')
    monkeypatch.setattr(old,'F7_OUT',history)
    root=tmp_path/rp3.configuration()['output_name'];root.mkdir()
    manifest=dict(version=rp3.VERSION,dataset_role='rp3-lower-training',
        config=rp3.configuration(),config_sha=rp3.sha256(rp3.CONFIG),records=[],
        f7_manifest_sha=rp3.sha256(history/'data_manifest.json'),inventory_sha=rp3.sha256(history/'split_audit.json'))
    old.write(root/'data_manifest.json',manifest)
    old.write(root/'isolation_audit.json',dict(inventory=[],forbidden_semantics=[]))
    old.write(root/'published.json',dict(version=rp3.VERSION,dataset_role='rp3-lower-training',
        status='complete',manifest_sha=rp3.sha256(root/'data_manifest.json'),isolation_sha=rp3.sha256(root/'isolation_audit.json')))
    return root,rp3.sha256(root/'data_manifest.json')


def test_source_identity_positive_then_full_quota_gate(identity_bank):
    root,digest=identity_bank
    assert rp3._check_source_identity(root,digest)['version']==rp3.VERSION
    # Public training gate cannot accept a metadata-only fixture as a full bank.
    with pytest.raises(ValueError,match='quota mismatch'):
        rp3.check_training_source(root,expected_manifest_sha=digest)


@pytest.mark.parametrize('kind',('old_f8','missing_receipt','wrong_version','unpinned','wrong_sha','isolation','config','history'))
def test_source_mismatch_rejected_before_bank_loading(kind,identity_bank,monkeypatch):
    root,digest=identity_bank
    def forbidden(*args):raise AssertionError('must reject before loading training instances')
    monkeypatch.setattr(rp3,'_validate_data',forbidden)
    if kind=='old_f8':
        renamed=root.with_name('P4_C04_F8_GAE_DENSE_REWARD');root.rename(renamed);root=renamed
    elif kind=='missing_receipt':(root/'published.json').unlink()
    elif kind=='wrong_version':
        p=root/'published.json';d=json.loads(p.read_text(encoding='utf8'));d['version']='f8-lower-180-v2';old.write(p,d)
    elif kind=='unpinned':digest=''
    elif kind=='wrong_sha':digest='0'*64
    elif kind=='isolation':(root/'isolation_audit.json').write_text('{}',encoding='utf8')
    elif kind=='config':
        d=json.loads((root/'data_manifest.json').read_text(encoding='utf8'));d['config_sha']='0'*64
        old.write(root/'data_manifest.json',d);digest=rp3.sha256(root/'data_manifest.json')
        p=root/'published.json';d=json.loads(p.read_text(encoding='utf8'));d['manifest_sha']=digest;old.write(p,d)
    elif kind=='history':(old.F7_OUT/'data_manifest.json').write_text('{"changed":true}',encoding='utf8')
    with pytest.raises((ValueError,FileNotFoundError)):
        rp3.check_training_source(root,expected_manifest_sha=digest)


def test_training_gate_dispatches_full_acceptance(identity_bank,monkeypatch):
    root,digest=identity_bank;seen=[]
    def validate(path,manifest):
        seen.append((path,manifest['version']))
        raise RuntimeError('full acceptance reached')
    monkeypatch.setattr(rp3,'_validate_data',validate)
    with pytest.raises(RuntimeError,match='full acceptance reached'):
        rp3.check_training_source(root,expected_manifest_sha=digest)
    assert seen==[(root,rp3.VERSION)]
