import copy
from model import load_instance
from formal_benchmark.run_final_cdr_f9 import isolated_rules,read,CFG,ROOT
from formal_benchmark.algorithms import dispatching_rules as original
from formal_benchmark.unified import check_result

def test_independent_configuration_leaves_original_ecf_untouched():
    before=copy.deepcopy(original.DEFINITIONS);module=isolated_rules(read(CFG))
    assert module.DEFINITIONS['CDR3']==dict(allocation='MLF',stage='MWKR',alternative='ECT')
    assert original.DEFINITIONS==before and before['CDR3']['allocation']=='ECF'
def test_cdr1_cdr2_exact_source_execution_equivalence():
    module=isolated_rules(read(CFG));inst=load_instance(ROOT/'instances/example_distributed.json')
    for name in ('CDR1','CDR2'):
        a=module.run_rule(inst,name);b=original.run_rule(inst,name)
        assert a==b
        check_result(inst,a)
def test_new_cdr3_uses_existing_mlf_and_is_deterministic():
    from model import feasible_factories_by_order
    module=isolated_rules(read(CFG));inst=load_instance(ROOT/'instances/example_distributed.json')
    result=module.run_rule(inst,'CDR3');assert result==module.run_rule(inst,'CDR3')
    expected,_=original.mlf_assignment(inst,feasible_factories_by_order(inst))
    from formal_benchmark.common import schedule_from_dict
    assert schedule_from_dict(result['schedule']).assignments==expected
    assert not result['trial_log']
    check_result(inst,result)
