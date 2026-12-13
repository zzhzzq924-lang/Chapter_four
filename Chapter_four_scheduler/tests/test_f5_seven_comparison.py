import copy
import pytest
from formal_benchmark import run_f5_seven_comparison as f5

def test_model_selection_csv_and_shared_protocol():
    p=f5.prepare()
    assert len(p['tests'])==18 and len(p['models'])==20
    assert p['budget']['evaluations']==504

def test_atomic_case_roundtrip(tmp_path):
    path=tmp_path/'case.json.gz';raw={'assignment':[['O1','F1']],'Cmax':12}
    f5.save_case(path,raw)
    assert f5.read_case(path)==raw
    assert not list(tmp_path.glob('*.part'))

def test_reused_schedule_cmax_and_protocol_rejection():
    key=('GA',20268411,'f2_holdout_00')
    inst=f5.test_bank()[key[-1]];r=f5.read_case(f5.case_path(*key))
    assert f5.validate(r,inst,*key[:2])==85
    bad=copy.deepcopy(r);bad['Cmax']+=1
    with pytest.raises(ValueError):f5.validate(bad,inst,*key[:2])
    bad=copy.deepcopy(r);bad['protocol_sha']='wrong'
    with pytest.raises(ValueError):f5.validate(bad,inst,*key[:2])
