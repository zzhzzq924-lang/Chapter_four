"""Actual upstream algorithms and exact scheduling adapter contracts."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from engine.examples import wait_instance,shared_fixture,dag_instance
from model import load_instance,FactoryAssignment
from validation.consistency import check_schedule
from formal_benchmark.algorithms.d3qn import Agent,CandidateDuelingQ,Batch
from formal_benchmark.algorithms.d3qn import run_lower,run_upper,SOURCE
from formal_benchmark.decoders.d3qn_env import LowerEnv,UpperEnv,LOWER_FEATURES,UPPER_EXTRA,pack
from formal_benchmark.decoders.random_key_decoder import RandomKeyDecoder
from formal_benchmark.common import schedule_from_dict
from upper.env import FEATURE_NAMES

torch.set_num_threads(1)


def test_source_snapshots_are_byte_identical():
    rows=json.loads((SOURCE/'manifest.json').read_text(encoding='utf-8'))
    for r in rows:
        assert hashlib.sha256((SOURCE/r['path']).read_bytes()).hexdigest()==r['sha256']
    # Core really resolves to supplied snapshot, not a PyPI substitute.
    import inspect
    from tianshou.algorithm.modelfree.dqn import DQN
    assert Path(inspect.getfile(DQN)).is_relative_to(SOURCE)


def test_dueling_value_advantage_and_padding_invariance():
    net=CandidateDuelingQ(3,8)
    x=pack(np.arange(9,dtype=np.float32).reshape(3,3),[True,False,True],5)['obs'][None]
    v,a,m=net.components(x);q,_=net(x)
    assert torch.allclose(q,a-m+v)
    assert torch.allclose(q[:,:3].mean(1),v.squeeze(1),atol=1e-6)
    y=x[:,:3]
    assert torch.allclose(net(y)[0],q[:,:3],atol=1e-6)


class FixedQ(torch.nn.Module):
    def __init__(self,values): super().__init__();self.register_buffer('values',torch.tensor(values,dtype=torch.float32))
    def forward(self,obs,state=None,info=None): return self.values[None].expand(len(obs),-1),state


@pytest.mark.parametrize('mask,expected',[([True,True],2.),([False,True],99.),([False,False],0.)])
def test_actual_native_double_target_online_selects_target_evaluates(mask,expected):
    agent=Agent(1,2,batch_size=1,n_step=1)
    agent.policy.model=FixedQ([3,1]);agent.algorithm.model_old=FixedQ([2,99])
    obs=pack(np.ones((2,1),dtype=np.float32),mask,2)
    agent.remember(obs,0,-3,obs,False)
    assert agent.algorithm.is_double
    assert float(agent.algorithm._target_q(agent.buffer,np.array([0]))[0])==expected


def test_native_terminated_transition_has_no_bootstrap():
    agent=Agent(1,2,batch_size=1,n_step=1)
    agent.policy.model=FixedQ([3,1]);agent.algorithm.model_old=FixedQ([2,99])
    obs=pack(np.ones((2,1),dtype=np.float32),[True,True],2)
    terminal=pack(np.ones((2,1),dtype=np.float32),[False,False],2)
    agent.remember(obs,0,-3,terminal,True)
    batch=agent.algorithm._preprocess_batch(agent.buffer[np.array([0])],agent.buffer,np.array([0]))
    assert float(batch.returns[0])==-3


def test_gradient_update_target_sync_and_checkpoint(tmp_path):
    torch.manual_seed(123);np.random.seed(123)
    a=Agent(len(LOWER_FEATURES),32,batch_size=2,target_update=2)
    before=a.fingerprint();run_lower(dag_instance(),a,train=True,epsilon=.5,update_every=1)
    assert before!=a.fingerprint() and a.updates
    assert any(x['gradient_norm']>0 and x['parameter_delta_l1']>0 for x in a.updates)
    assert [x['target_sync'] for x in a.updates[:3]]==[True,False,True]
    a.save(tmp_path/'a.pt');b=Agent.load(tmp_path/'a.pt')
    assert a.fingerprint()==b.fingerprint()
    assert run_lower(dag_instance(),a)['decisions']==run_lower(dag_instance(),b)['decisions']


@pytest.mark.parametrize('kind',['WORKER','ROBOT','STATION','OBJECT'])
def test_both_complete_shared_resource_cases(kind):
    i=shared_fixture(kind);a=Agent(len(LOWER_FEATURES),10)
    r=run_lower(i,a);check_schedule(i,r['_env'].get_schedule()).require_valid()
    d=RandomKeyDecoder(i);r=d.decode(np.zeros(d.layout.dimension))
    check_schedule(i,schedule_from_dict(r['schedule'])).require_valid()


def test_d3qn_global_active_wait_can_express_fixed_prefix_14():
    e=LowerEnv(wait_instance(),16)
    def start(s):return e.step(next(n for n,q in enumerate(e.qs,1) if q.stage_id==s))
    start('P');assert e.observation()['mask'][0] and e.observation()['mask'][1:].any()
    e.step(0);start('A_HR');e.step(0);start('A_R');start('B')
    while not e.terminated:e.step(0)
    assert e.event_env.now==14
    check_schedule(e.instance,e.event_env.get_schedule()).require_valid()


def test_de_keys_express_both_14_and_16_and_no_noise():
    i=wait_instance();d=RandomKeyDecoder(i);no=len(d.layout.orders);ns=len(d.layout.stages)
    def vector(priorities,wait):
        x=np.zeros(d.layout.dimension)
        for s,v in priorities.items():x[no+d.layout.stages.index(s)]=v
        if wait:x[no+2*ns+1]=.9
        return x
    waited=d.decode(vector({'P':0,'A_HR':.1,'A_R':.2,'B':.9},True))
    busy=d.decode(vector({'P':0,'B':.1,'A_HR':.2,'A_R':.3},False))
    assert waited['Cmax']==14 and busy['Cmax']==16
    assert any(x['active_wait'] for r in waited['factory_runs'].values() for x in r['decisions'])
    assert waited==d.decode(waited['keys'])


def test_de_calls_exact_native_optimizer(monkeypatch):
    from formal_benchmark.algorithms import de
    original=de.differential_evolution;calls=[]
    def spy(*args,**kwargs):calls.append(kwargs);return original(*args,**kwargs)
    monkeypatch.setattr(de,'differential_evolution',spy)
    i=dag_instance();r=de.search(i,5,population=5,generations=2)
    assert calls and calls[0]['strategy']=='best1bin' and not calls[0]['polish']
    assert r['nfev']==15 and len(r['history'])==15 and r['nit']==2
    assert r['result']==de.search(i,5,population=5,generations=2)['result']
    import inspect
    # SciPy's RNG compatibility decorator lives in the installed support library.
    assert Path(inspect.unwrap(original).__code__.co_filename)==de.SOURCE


def test_invalid_action_never_repaired_and_no_state_mutation():
    e=LowerEnv(dag_instance(),30);before=e.event_env.snapshot()
    with pytest.raises(ValueError):e.step(29)
    assert before==e.event_env.snapshot()
    with pytest.raises(ValueError):pack(np.ones((3,2)),[True]*3,2)
    d=RandomKeyDecoder(dag_instance())
    with pytest.raises(ValueError):d.decode(np.zeros(d.layout.dimension-1))


def test_upper_lower_independent_updates_real_feedback_no_future_leak(tmp_path):
    i=load_instance('instances/example_distributed.json')
    lower=Agent(len(LOWER_FEATURES),128,batch_size=2)
    upper=Agent(len(FEATURE_NAMES)+len(UPPER_EXTRA),3,batch_size=2)
    frozen=lower.fingerprint();before=upper.fingerprint()
    for _ in range(3):r=run_upper(i,upper,lower,train=True,epsilon=.5)
    assert upper.fingerprint()!=before and upper.updates
    assert lower.fingerprint()==frozen and not lower.updates
    check_schedule(i,schedule_from_dict(r['schedule'])).require_valid()
    for n,prefix in enumerate(r['prefixes'],1):
        covered={s.stage_id for s in schedule_from_dict(prefix['feedback']['schedule']).records}
        assert covered=={s.id for s in i.stages if s.order_id in prefix['assigned_orders']}
        assert len(prefix['assigned_orders'])==n


def test_seeded_replay_and_network_updates_reproduce():
    outputs=[]
    for _ in range(2):
        torch.manual_seed(8);np.random.seed(8)
        a=Agent(len(LOWER_FEATURES),32,batch_size=2)
        r=run_lower(dag_instance(),a,train=True,epsilon=.5,update_every=1)
        outputs.append((r['decisions'],a.fingerprint(),a.updates))
    assert outputs[0]==outputs[1]


def test_nonzero_order_release_and_terminal_empty_mask():
    i=dag_instance();i=replace(i,orders=tuple(replace(o,release_time=3) for o in i.orders),time_upper_bound=100)
    e=LowerEnv(i,32);obs=e.observation()
    assert obs['mask'][0] and not obs['mask'][1:].any()
    a=Agent(len(LOWER_FEATURES),32);r=run_lower(i,a)
    assert min(x.start for x in r['_env'].get_schedule().records)>=3
    e.event_env=r['_env'];assert not e.observation()['mask'].any()
