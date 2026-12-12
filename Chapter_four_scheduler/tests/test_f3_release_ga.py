from types import SimpleNamespace

import pytest

from lower.f3_release_features import dag_index, descendant_min_load
from lower.f3_release_policy import FEATURES, F3_PACKED_DIM, parameters
from lower.quality import E, C
from upper.f3_trial_policy import DIM, FEATURES as UPPER_FEATURES
from formal_benchmark.f3_data import OUT


def graph(predecessors):
    stages = tuple(SimpleNamespace(id=k, predecessors=tuple(v), order_id='O') for k,v in predecessors.items())
    alts = tuple(SimpleNamespace(stage_id=k, duration=v) for k,v in
                 [('A', 3),('B', 5),('C', 4),('D', 2),('E', 7)])
    return SimpleNamespace(stages=stages, alternatives=alts)


def test_chain_uses_transitive_unique_descendants():
    inst=graph({'A':(), 'B':('A',), 'C':('B',)})
    stages,topo,desc=dag_index(inst)
    assert desc['A']==frozenset({'B','C'})
    assert descendant_min_load('A',inst)==9
    assert descendant_min_load('B',inst)==4
    assert descendant_min_load('C',inst)==0


def test_diamond_deduplicates_join_descendant():
    inst=graph({'A':(), 'B':('A',), 'C':('A',), 'D':('B','C'), 'E':('D',)})
    _,_,desc=dag_index(inst)
    assert desc['A']==frozenset({'B','C','D','E'})
    assert descendant_min_load('A',inst)==18


def test_completed_and_running_descendant_estimates():
    inst=graph({'A':(), 'B':('A',), 'C':('B',)})
    assert descendant_min_load('A',inst,{'B':'COMPLETED'}, {})==4
    assert descendant_min_load('A',inst,{'B':'RUNNING'}, {'B':{'end':8}}, now=6)==6


def test_cycle_and_unknown_parent_rejected():
    with pytest.raises(ValueError,match='cycle'):
        dag_index(graph({'A':('B',),'B':('A',)}))
    with pytest.raises(ValueError,match='Missing predecessor'):
        dag_index(graph({'A':('X',)}))

def test_release_feature_and_packed_dimensions_are_versioned():
    assert len(FEATURES)==36
    assert F3_PACKED_DIM==len(FEATURES)+E+1+C
    assert parameters()['feature_version'].startswith('f3-')

def test_upper_trial_feature_dimension_is_fixed():
    assert DIM==35
    assert len(UPPER_FEATURES)==35

def test_f3_evaluation_has_72_legal_records():
    p=OUT/'test'/'COMPLETED.json'
    if not p.exists(): pytest.skip('run F3 evaluation first')
    import json
    d=json.loads(p.read_text(encoding='utf8'))
    assert d['rows']==72 and d['valid']==72
