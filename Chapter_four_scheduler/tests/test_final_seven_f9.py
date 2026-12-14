import pytest
from formal_benchmark.run_final_seven_f9 import immutable,paired_test,read

def test_completed_value_is_never_overwritten(tmp_path):
    p=tmp_path/'case.json';immutable(p,{'x':1});b=p.read_bytes()
    immutable(p,{'x':1});assert p.read_bytes()==b
    with pytest.raises(ValueError):immutable(p,{'x':2})
    assert read(p)=={'x':1}
def test_exact_paired_randomization_respects_zero_and_uniform_differences():
    assert paired_test([0.]*12)==1.
    assert paired_test([1.]*12)==2/4096
    assert paired_test([-1.]*12)==2/4096
def test_missing_case_cannot_be_recreated_after_completion(tmp_path,monkeypatch):
    import formal_benchmark.run_final_seven_f9 as m
    monkeypatch.setattr(m,'OUT',tmp_path)
    monkeypatch.setattr(m,'selection',lambda:{})
    immutable(tmp_path/'protocol.json',{})
    immutable(tmp_path/'FORMAL_SEVEN_COMPLETED.json',{'status':'FROZEN'})
    p=dict(models=[],tests=[dict(id='test',sha256='x')])
    with pytest.raises(ValueError,match='missing a case'):m.evaluate(p)
