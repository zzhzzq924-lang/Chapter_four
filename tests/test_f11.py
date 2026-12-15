from dataclasses import replace
from unittest.mock import patch
import pytest
import torch
from model import generate_instance, FactoryAssignment
from upper.f3_trial_env import F3TrialEnv
from upper.f11_lookahead import branch
from upper.f11_reallocation import neighbors, bottlenecks
from formal_benchmark.f7_data import ROOT
from formal_benchmark.f4_adapters import execute_frozen
from formal_benchmark.f11_schedule_cache import Search, Exhausted, pairs
from formal_benchmark.f11_adapters import native, enhance, load_frozen_pair
from formal_benchmark.unified import check_result
from lower.f3_release_env import ReleaseStationEnv


@pytest.fixture(scope='module')
def fixture():
    p = generate_instance(dict(factories=[{},dict(stations=2)], orders=3, stages_per_order=2), 42)
    u,l,s = load_frozen_pair(ROOT,20268411)
    with torch.inference_mode():
        base, trials, _ = native(p,u,l,s)
        yield p,u,l,s,base,trials


def test_off(fixture):
    p,u,l,s,b,t = fixture
    assert enhance(p,u,l,s,b,t,{},'F4')[0] is b


def test_branches(fixture):
    p,u,l,s,b,t = fixture
    ctx = Search(p,l,s,(24,112))
    e = F3TrialEnv(p,3,ctx.evaluate,trial_cache={},lower_sha=s)
    a, c = branch(e), branch(e)
    initial = c.observe()
    new = a.step(0)[0]
    assert a.partial and not c.partial and not e.assignments and c.index == 0
    assert new['obs'].shape == (3,35) and (new['obs'] != initial['obs']).any()
    assert new['mask'].tolist() == [*a.action_mask(),False]


def test_ineligible():
    assert not list(neighbors((('a','x'),('b','y')),['x'],{'a':['x'],'b':['y']}))


def test_swap_reverse():
    assert ('swap',{'a':'y','b':'x'}) in list(neighbors(
        (('a','x'),('b','y')),['y'],{'a':['x','y'],'b':['x','y']}))


def test_ties():
    assert bottlenecks(dict(Cmax=4,factory_runs={'y':dict(Cmax=4),'x':dict(Cmax=4)})) == ['x','y']


def test_cache_equivalence(fixture):
    p,u,l,s,b,t = fixture
    a = FactoryAssignment((('O1','F1'),('O2','F2'),('O3','F2')))
    ctx = Search(p,l,s,(6,10),reuse=True)
    observations = []
    original = ReleaseStationEnv.observe
    def record(e):
        x,g,m = original(e)
        observations.append((x.tobytes(),g.tokens.tobytes(),g.context.tobytes(),m.tobytes()))
        return x,g,m
    with patch.object(ReleaseStationEnv,'observe',record):
        ref = execute_frozen(l,p,a)
        native_trace = observations.copy()
        observations.clear()
        miss = ctx.evaluate(p,a)
        assert native_trace and observations == native_trace
        observations.clear()
        hit = ctx.evaluate(p,a)
        assert not observations and ctx.hits == 2
        assert ref.factory_runs == miss.factory_runs == hit.factory_runs
        assert ref.schedule == hit.schedule and ref.Cmax == hit.Cmax
        ctx.evaluate(replace(p,time_upper_bound=p.time_upper_bound+1),a)
        assert len(ctx.calls)==4


def test_nested_limit(fixture):
    p,u,l,s,b,t = fixture
    ctx = Search(p,l,s,(24,1),reuse=True)
    with pytest.raises(Exhausted):
        F3TrialEnv(p,3,ctx.evaluate,trial_cache={},lower_sha=s)
    assert len(ctx.calls)==1 and not ctx.plans


@pytest.mark.parametrize('mode',['A','B','AB'])
@pytest.mark.parametrize('limit',[1,100])
def test_legality_and_budget(fixture,mode,limit):
    p,u,l,s,b,t = fixture
    cfg = dict(factory_cache=True,lookahead=dict(max_complete_plans=2,max_nonempty_factory_calls=limit),
               reallocation=dict(max_complete_candidates=2,max_rounds=3,max_nonempty_factory_calls=limit))
    result, stats = enhance(p,u,l,s,b,{},cfg,mode)
    assert check_result(p,result)<=b['Cmax']
    assert len(dict(pairs(result))) == len(p.orders)
    assert stats['calls']<=limit and stats['plans']<=2
    if limit==1:
        assert result is b
    for row in stats['trace']:
        if row['status'] in ('accepted','improved'):
            assert row['Cmax'] < row['before']
    for item in stats['candidates']:
        check_result(p,item)


def test_frozen_files():
    import formal_benchmark.run_f11_enhancement as run
    frozen = run.integrity()
    assert len(frozen['tests']) == 12 and len(frozen['models']) == 4
    if run.PROTOCOL.exists():
        assert frozen == run.read(run.PROTOCOL)


def test_real_ppo_suffix_and_ledger(fixture):
    import formal_benchmark.run_f11_enhancement as run
    from formal_benchmark.f11_report import audit_stage
    p,u,l,s,b,t = fixture
    cfg = run.read(run.CFG)
    for mode in ('A','B'):
        result, data = enhance(p,u,l,s,b,t,cfg,mode)
        audit_stage(mode,data,b,result,cfg)
        assert data['calls'] and data['plans']
        if mode=='A':
            for r in data['trace']:
                suffix = r['suffix']
                assert all(len(row['prefix']) == len(r['prefix'])+i+1
                           for i,row in enumerate(suffix))
                for row in suffix:
                    assert row['mask'][int(row['factory'][1:])-1]
                    assert row['feedback'] and len(row['obs_sha'])==64
            assert len(data['trace'][0]['suffix'])==2
        with pytest.raises(ValueError,match='Factory accounting'):
            audit_stage(mode,dict(data,calls=data['calls']+1),b,result,cfg)
