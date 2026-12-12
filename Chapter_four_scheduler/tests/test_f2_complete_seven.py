"""Functional tests plus evidence checks on the sealed 7 x 3 x 18 panel."""
import itertools
import numpy as np
import pytest
import torch
from upper.io import seed_everything
from upper.h2 import FeedbackEnv
from model import feasible_factories_by_order,load_instance
from formal_benchmark import f2_data as data
from formal_benchmark.f2_data import (OUT, M,I,S,RL,SEEDS,ALGORITHMS,prepare,
                                      resolve,read,content_digest,bank,selection)
from formal_benchmark.f2_adapters import create, system, load, check_result, network
from formal_benchmark.f2_evaluate import verified,checked_choice,search
from formal_benchmark.f2_sac import SAC
from formal_benchmark.unified import jsonl


@pytest.fixture(scope='module')
def train():
    seed_everything(SEEDS[0])
    return next(iter(bank('train').values()))


def test_denied_before_true_selection(tmp_path,monkeypatch):
    monkeypatch.setattr(data,'OUT',tmp_path)
    data.write(tmp_path/'data_manifest.json',dict(selection_complete=True))
    with pytest.raises(PermissionError):
        data.test_bank()
    with pytest.raises(TypeError):
        data.test_bank(True)


def test_digest_disjoint():
    d = prepare()
    previous = set(d['history'].values()) | {r['content'] for r in d['inputs']}
    now = {content_digest(load_instance(resolve(r))) for r in d['tests']}
    assert len(now)==18 and not now & previous
    assert all(any(tag in p for p in d['history']) for tag in ('RP3','RP4','RP5','RP7','RP8','RP9','F1_SEVEN','REJECTED'))


def test_live_masks_terminal_and_twin_learning():
    seed_everything(7)
    model = SAC(3,2)
    assert not torch.equal(model.q1[0].weight,model.q2[0].weight)
    x = torch.zeros(2,6)
    m = torch.tensor([[True,False,False],[True,True,False]])
    p,_ = model.policy(x,m)
    assert p[0,0]==1 and not p[~m].any()
    assert torch.equal(model.target(x,~torch.ones_like(m),torch.ones(2),torch.ones(2,dtype=torch.bool)),torch.ones(2))
    with pytest.raises(ValueError):
        model.policy(x,torch.zeros_like(m))
    o = dict(obs=np.zeros((3,2),dtype='f'),mask=m[1].numpy())
    end = dict(obs=o['obs'],mask=np.zeros(3,dtype=bool))
    target = model.tq2[-1].weight.clone()
    for _ in range(34):
        model.learn(o,0,-1.,end,True)
    u = model.updates[-1]
    assert np.isfinite(list(u.values())).all() and u['q_gap']>0
    assert u['target_entropy']==pytest.approx(.8*np.log(2)) and abs(u['alpha']-.2)>1e-6
    assert not torch.equal(model.tq2[-1].weight,target)
    assert all(t.grad is None for t in model.tq1.parameters())


@pytest.mark.parametrize('a',[M,I,S])
def test_real_policy_overrides_least_count_and_uses_own_lower(a,monkeypatch):
    # Observe the trained networks without replacing their logits or the chosen action.
    pair = selection()[a,SEEDS[0]]
    upper,lower = [load(a,k,pair[k]) for k in ('upper','lower')]
    calls = [0,0]
    def hook(i):
        def observe(*args):
            calls[i] += 1
        return observe
    network(a,upper).actor.register_forward_hook(hook(0))
    network(a,lower).actor.register_forward_hook(hook(1))
    def forbidden(*args,**kw):
        raise AssertionError('Greedy substitution')
    monkeypatch.setattr('formal_benchmark.run_f1_seven_algorithms._greedy_assignment',forbidden)
    for inst in bank('train').values():
        calls[:] = [0,0]
        result = system(a,upper,lower,inst,lower_sha=pair['lower']['sha256'])
        assert calls[0]==len(inst.orders) and calls[1]>0
        feasible = feasible_factories_by_order(inst)
        n = {f.id:0 for f in inst.factories}
        rule = []
        for o in inst.orders:
            fid = min(feasible[o.id],key=n.get)
            n[fid]+=1
            rule.append(fid)
        for pref in result['prefixes']:
            for r in pref['feedback']['factory_runs'].values():
                if not r['idle']:
                    assert r['lower_policy']==a and r['lower_sha']==pair['lower']['sha256']
        if [d['factory'] for d in result['allocation_decisions']]!=rule:
            assert check_result(inst,result)>0
            return
    pytest.fail('No discriminating assignment in training bank')


def test_h2_and_b0_equivalence(train):
    pair = selection()[M,SEEDS[0]]
    upper,lower = [load(M,k,pair[k]) for k in ('upper','lower')]
    actual = system(M,upper,lower,train)
    h2 = FeedbackEnv(train,lower_policy='mappo',lower_checkpoint=resolve(pair['lower']))
    obs,mask = h2.reset()
    for d in actual['allocation_decisions']:
        a,_ = upper.policy.act(obs,mask,sample=False)
        assert a==d['action']
        obs,mask,_,_,_ = h2.step(a)
    assert h2.feedback.schedule.to_dict()==actual['schedule']


@pytest.mark.parametrize('a',RL)
def test_real_layer_choices(a):
    pairs = selection()
    for s in SEEDS:
        pair = pairs[a,s]
        r = read(resolve(pair['receipt']))
        assert r['upper']['lower']==pair['lower']
        for key in ('lower','upper'):
            if key=='lower' and a==M:
                assert r[key]['frozen']
                continue
            d = r[key]
            chosen = checked_choice(d,key=='upper')
            assert chosen['point']==d['best_point'] and d['updates']>0
            if a==S:
                grads = list(jsonl(resolve(d['gradients'])))
                assert min(g['q_gap'] for g in grads)>0
                assert len({g['alpha'] for g in grads})>1
                assert all(np.isfinite(list(g.values())).all() for g in grads)
            if key=='upper':
                for entry in jsonl(resolve(chosen['records'])):
                    assert all(x['method']==a and x['lower_sha']==pair['lower']['sha256'] for x in entry['actions'])
    for k in ('lower','upper'):
        assert len({pairs[a,s][k]['sha256'] for s in SEEDS})==3


@pytest.mark.parametrize('algorithm',['GA','DE'])
def test_search_confirmation_separate(train,algorithm):
    r = search(algorithm,train,42,6,1)
    assert len(r['history'])==12 and r['confirmations']==1
    assert check_result(train,r)==min(x['Cmax'] for x in r['history'])


def test_all_378_rechecked():
    actual = [(r['algorithm'],r['seed'],r['instance']) for r in verified()]
    assert len(actual)==378 and set(actual)==set(itertools.product(ALGORITHMS,SEEDS,data.test_bank()))
