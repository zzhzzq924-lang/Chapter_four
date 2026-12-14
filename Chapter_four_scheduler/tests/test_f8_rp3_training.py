from pathlib import Path
import pytest
from formal_benchmark import f8_rp3_pipeline as rp3
from formal_benchmark import f8_pipeline as old
from formal_benchmark import f8_rp3_evaluate as evaluation


def test_isolated_adapter_preserves_original_globals():
    freeze=old.freeze_protocol;training=old._training
    a=rp3.adapter()
    assert a.freeze_protocol is rp3.freeze_protocol
    assert a._training is rp3.training_instances
    assert old.freeze_protocol is freeze and old._training is training
    assert a.train_lower_f8 is old.train_lower_f8
    assert a.train_upper_f8 is old.train_upper_f8
    assert a.pretrain_upper_f8 is old.pretrain_upper_f8
    assert a.pretrain_critic is old.pretrain_critic
    assert a.run_lower_phase.__globals__['freeze_protocol'] is rp3.freeze_protocol
    assert a.run_upper_rl_phase.__globals__['selected_lower'] is a.selected_lower


def test_training_data_uses_only_explicit_rp3_manifest(monkeypatch):
    seen=[]
    monkeypatch.setattr(rp3,'validate_data',lambda:{'records':[{'path':'local_train/fixture.json'}]})
    monkeypatch.setattr(rp3,'load_instance',lambda p:seen.append(p) or p)
    assert rp3.training_instances(rp3.OUT)==[rp3.DATA/'local_train/fixture.json']
    assert seen==[rp3.DATA/'local_train/fixture.json']
    with pytest.raises(ValueError,match='Wrong RP3 root'):rp3.training_instances(rp3.OLD)


def test_evaluation_cannot_open_holdout_before_selections(monkeypatch):
    monkeypatch.setattr(evaluation,'freeze_protocol',lambda root:'fixture-protocol')
    class Incomplete:
        def selected_system(self,*args):raise ValueError('No trained selection')
    monkeypatch.setattr(evaluation,'adapter',lambda:Incomplete())
    def forbidden():raise AssertionError('Holdout opened before frozen selections')
    monkeypatch.setattr(evaluation.f6.f5,'test_bank',forbidden)
    with pytest.raises(ValueError,match='No trained selection'):evaluation.evaluate()


def test_protocol_rejects_original_result_directory_before_source_reads():
    with pytest.raises(ValueError,match='independent RP3 training root'):
        rp3.freeze_protocol(rp3.OLD)
