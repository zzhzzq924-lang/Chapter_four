from dataclasses import replace
import pytest
from engine import EventEnv, StartAction, WaitAction
from engine.examples import fixture_instance, start, dag_instance
from model.examples import example_hrc, examples
from formal_benchmark.algorithms.dispatching_rules import (
    choose_action, run_local, run_cdr1, run_cdr2, run_cdr3, id_key,
    order_remaining, ect_estimates,
)
from formal_benchmark.unified import check_result

def test_fifo_uses_technical_ready_time_not_stage_id():
    i=fixture_instance([
        dict(id='P',qs=[dict(mode='R',r='R',k='KP',p=2)]),
        dict(id='A',pred=('P',),qs=[dict(mode='H',h='HA',k='KA',p=2)]),
        dict(id='B',qs=[dict(mode='H',h='HB',k='KB',p=2)]),
    ])
    env=EventEnv(i);start(env,'P');env.advance_to_next_event()
    a,d=choose_action(env,'FIFO','SPT')
    assert a.stage_id=='B' and d['ready_time']==0

@pytest.mark.parametrize('rule,expected',[('MOR','A'),('MWKR','B')])
def test_mor_mwkr_different_priorities(rule,expected):
    i=fixture_instance([
        dict(id='A',order='OA',qs=[dict(mode='H',h='H',k='K',p=2)]),
        dict(id='A2',order='OA',pred=('A',),qs=[dict(mode='H',h='H',k='K',p=2)]),
        dict(id='B',order='OB',qs=[dict(mode='H',h='H',k='K',p=9)]),
    ])
    env=EventEnv(i);a,_=choose_action(env,rule,'ECT');assert a.stage_id==expected

def test_mwkr_running_remaining_and_dag_unique_count():
    i=fixture_instance([
        dict(id='A',qs=[dict(mode='H',h='H',k='K1',p=4)]),
        dict(id='B',pred=('A',),qs=[dict(mode='H',h='H',k='K1',p=2)]),
        dict(id='C',pred=('A',),qs=[dict(mode='H',h='H',k='K1',p=3)]),
        dict(id='D',pred=('B','C'),qs=[dict(mode='H',h='H',k='K1',p=5)]),
        dict(id='X',order='OX',qs=[dict(mode='R',r='R',k='K2',p=1)]),
    ])
    env=EventEnv(i);start(env,'A');start(env,'X');env.advance_to_next_event()
    snap=env.snapshot();records={r['stage_id']:r for r in snap['records']}
    left=order_remaining(i,snap['statuses'],records,env.now)
    assert left['O']==dict(count=4,work=13)  # A residual3+B2+C3+D5; D once
    assert left['OX']==dict(count=0,work=0)

@pytest.mark.parametrize('fast_duration,expect_wait',[(1,True),(7,False)])
def test_ect_strict_wait_and_equal_completion_prefers_immediate(fast_duration,expect_wait):
    i=fixture_instance([
        dict(id='A',qs=[dict(id='QA',mode='R',r='R',k='KA',p=3)]),
        dict(id='B',qs=[dict(id='slow',mode='H',h='H',k='KB',p=10),
                          dict(id='fast',mode='R',r='R',k='KB',p=fast_duration)]),
    ])
    env=EventEnv(i);start(env,'A');before=env.snapshot()
    action,d=choose_action(env,'FIFO','ECT')
    assert env.snapshot()==before
    assert isinstance(action,WaitAction)==expect_wait
    if expect_wait:
        assert d['active_wait'] and d['ect_estimates'][0]['end']==4
        env.step(action);a,_=choose_action(env,'FIFO','ECT')
        assert a.alternative_id=='fast' and env.now==3
    else:assert action.alternative_id=='slow'

def test_spt_uses_only_immediate_candidates():
    i=fixture_instance([
        dict(id='A',qs=[dict(mode='R',r='R',k='KA',p=3)]),
        dict(id='B',qs=[dict(id='slow',mode='H',h='H',k='KB',p=10),
                          dict(id='fast',mode='R',r='R',k='KB',p=1)]),
    ])
    env=EventEnv(i);start(env,'A');a,_=choose_action(env,'FIFO','SPT')
    assert a.alternative_id=='slow'

@pytest.mark.parametrize('kind',['WORKER','ROBOT','STATION','OBJECT'])
def test_ect_exact_required_resource_union(kind):
    from engine.examples import shared_fixture
    i=shared_fixture(kind);env=EventEnv(i);start(env,'A')
    stage=next(s for s in i.stages if s.id=='B')
    estimates=ect_estimates(i,stage,0,0,env.get_resource_occupations(),set())
    assert estimates[0]['start']==3 and estimates[0]['end']==5
    assert {r['kind'] for r in estimates[0]['resources']} >= {kind}

def test_noncompeting_resources_can_start_in_parallel():
    i=dag_instance();r=run_local(i,'FIFO','SPT');records={x.stage_id:x for x in r['_env'].get_schedule().records}
    assert records['A'].start==records['B'].start==0
    assert records['C'].start==5

@pytest.mark.parametrize('fn',[run_cdr1,run_cdr2,run_cdr3])
def test_hr_stage_release_and_deterministic_full_schedule(fn):
    i=example_hrc();before=i.digest;r=fn(i);again=fn(i)
    assert r['schedule']==again['schedule'] and i.digest==before
    check_result(i,r)
    occ=r['factory_runs']['F1']['occupations']
    hr=[x for x in occ if x['stage_id']=='A2'];assert {x['resource']['kind'] for x in hr}=={'WORKER','ROBOT','STATION','OBJECT'}
    assert len({(x['start'],x['end']) for x in hr})==1
    rstage=[x for x in occ if x['stage_id']=='A3'];assert all(x['resource']['kind']!='WORKER' for x in rstage)

@pytest.mark.parametrize('fn',[run_cdr1,run_cdr2,run_cdr3])
def test_heterogeneous_factory_release_and_full_legality(fn):
    i=examples()['example_distributed.json'];i=replace(i,orders=tuple(replace(o,release_time=7*n) for n,o in enumerate(i.orders)))
    r=fn(i);check_result(i,r);assert len(r['allocation_decisions'])==2
    for d in r['allocation_decisions']:
        if fn==run_cdr3:
            assert all(set(x['projected_orders'])<=set(d['assigned_prefix']) for x in d['candidates'])

def test_unqualified_factory_not_considered_and_natural_id_tie():
    i=examples()['example_distributed.json'];sid=i.stages[0].id
    i=replace(i,alternatives=tuple(q for q in i.alternatives if not(q.factory_id=='F2' and q.stage_id==sid)))
    r=run_cdr1(i);check_result(i,r)
    assert r['allocation_decisions'][0]['factory']=='F1'
    assert [x['factory'] for x in r['allocation_decisions'][0]['candidates']]==['F1']
    assert sorted(['F10','F2','F1'],key=id_key)==['F1','F2','F10']

def test_release_only_wait_no_infinite_loop():
    i=fixture_instance([dict(id='S',qs=[dict(mode='HR',h='H',r='R',k='K',p=2)])],release_times={'O':5})
    r=run_cdr2(i);check_result(i,r)
    records=r['schedule']['records'];assert records[0]['start']==5 and r['Cmax']==7
    assert r['factory_runs']['F']['decisions'][0]['reason']=='no_legal_START'

def test_mlf_accumulates_factory_specific_minimum_work():
    i=examples()['example_distributed.json']
    # Exact, known work totals. Per-stage fast/slow qualified choices are
    # deliberately different: using averages instead of minimums would fail.
    first={s.id for s in i.stages if s.order_id==i.orders[0].id}
    i=replace(i,alternatives=tuple(replace(q,duration=(2 if q.stage_id in first else 3) if q.factory_id=='F1' else 4) for q in i.alternatives))
    r=run_cdr1(i)
    assert [d['factory'] for d in r['allocation_decisions']]==['F1','F2']
    assert r['allocation_decisions'][0]['candidates'][0]['after_load']==12
    assert r['allocation_decisions'][1]['candidates'][0]['after_load']==30
    check_result(i,r)

def test_ecf_actual_trial_prefers_faster_factory_without_future_orders():
    i=examples()['example_distributed.json']
    i=replace(i,alternatives=tuple(replace(q,duration=8 if q.factory_id=='F1' else 1) for q in i.alternatives))
    r=run_cdr3(i)
    assert r['allocation_decisions'][0]['factory']=='F2'
    assert all(t['projected_orders']==[i.orders[0].id] for t in r['trial_log'] if t['order']==i.orders[0].id)
    for t in r['trial_log']:
        assert t['factory_Cmax']==max(x['end'] for x in t['schedule']['records'])
    # The final execute_assignment reuses the selected, actually executed
    # factory trials instead of running an extra scheduling policy.
    assert r['local_cache_hits']>=1
    check_result(i,r)
