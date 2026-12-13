import json,random
import numpy as np
import torch
from model.examples import example_hrc,examples
from upper.f7_gae import F7Memory
from formal_benchmark.f7_runtime import initialize,local_rollout,upper_rollout,tensor_hash,save_agent,load_agent
from formal_benchmark.f7_data import prepare,semantic,OUT

def test_lower_real_rollout_update_and_old_sync():
    a,_=initialize('lower',20268411);m=F7Memory();before=tensor_hash(a.policy,'actor.')
    for ep in range(3):local_rollout(a,example_hrc(),True,m,ep)
    u=a.update(m)
    assert u['actor_delta']>0 and u['critic_delta']>0
    assert tensor_hash(a.policy)==tensor_hash(a.policy_old)
    assert tensor_hash(a.policy,'actor.')!=before
    assert u['gae']['pass_lambda1']>0

def test_upper_real_rollout_update_and_forced_masks(tmp_path):
    lo,_=initialize('lower',20268411);up,_=initialize('upper',20268411);m=F7Memory()
    inst=examples()['example_distributed.json']
    for ep in range(3):upper_rollout(up,lo,inst,'test',True,m,ep)
    u=up.update(m)
    assert u['actor_delta']>0 and u['critic_delta']>0
    assert tensor_hash(up.policy)==tensor_hash(up.policy_old)
    p=tmp_path/'upper.pt';save_agent(up,p,'upper');loaded=load_agent(p,'upper')
    assert tensor_hash(loaded.policy)==tensor_hash(up.policy)

def test_frozen_data_group_isolation():
    d=prepare();assert len(d['local_train'])==180
    assert len({r['parent'] for r in d['local_train']})==60
    trains={r['semantic'] for r in d['parents'] if r['split']=='train'}
    vals={r['semantic'] for r in d['parents'] if r['split']=='validation'}
    assert len(trains)==60 and len(vals)==12 and not trains&vals
    assert not {r['semantic'] for r in d['local_train']}&{r['semantic'] for r in d['validation_local']}

def test_resume_policy_optimizer_and_rng(tmp_path,monkeypatch):
    from formal_benchmark import f7_train
    from formal_benchmark.f7_runtime import rng_state
    monkeypatch.setattr(f7_train,'OUT',tmp_path);(tmp_path/'protocol.json').write_text('{}')
    a,_=initialize('lower',20268411);m=F7Memory();local_rollout(a,example_hrc(),True,m,0);a.update(m)
    f7_train.recovery(a,tmp_path/'resume.pt',dict(buffer_size=0,point=12))
    expected=(random.random(),np.random.rand(),torch.rand(1).item())
    b,_=initialize('lower',20268411);state=f7_train.resume(b,tmp_path/'resume.pt')
    actual=(random.random(),np.random.rand(),torch.rand(1).item())
    assert state['point']==12 and actual==expected
    assert tensor_hash(a.policy)==tensor_hash(b.policy)
    assert len(a.optimizer.state_dict()['state'])==len(b.optimizer.state_dict()['state'])

def test_forced_actions_update_critic_but_not_actor():
    from engine.examples import fixture_instance
    i=fixture_instance([dict(id='S',qs=[dict(mode='H',h='H',k='K',p=2)])])
    a,_=initialize('lower',20268411);m=F7Memory();local_rollout(a,i,True,m,0)
    assert all(int(mask.sum())==1 for mask in m.masks)
    u=a.update(m)
    assert u['active_samples']==0 and u['actor_delta']==0 and u['critic_delta']>0

def test_ecf_expert_targets_use_real_final_minus_prefix():
    lo,_=initialize('lower',20268411);up,_=initialize('upper',20268411)
    i=examples()['example_distributed.json'];r=upper_rollout(up,lo,i,'test',expert=True)
    assert len(r['expert_rows'])==len(i.orders)
    for row in r['expert_rows']:
        assert row['mask'][row['action']]
        assert row['target']==-(r['Cmax']-row['prefix_before'])/i.time_upper_bound

def test_semantic_digest_ignores_all_nominal_labels():
    from model import Instance
    i=example_hrc();raw=i.to_dict()
    ids={r['id'] for group in ('factories','workers','robots','stations','orders','tasks','stages','alternatives') for r in raw[group]}
    ids.update(raw['object_ids']);mapping={x:'renamed_'+x for x in ids}
    def rename(x):
        if isinstance(x,str):return mapping.get(x,x)
        if isinstance(x,list):return [rename(v) for v in x]
        if isinstance(x,dict):return {k:rename(v) for k,v in x.items()}
        return x
    assert semantic(i)==semantic(Instance.from_dict(rename(raw)))

def test_full_bc_phase_expert_archive_and_ten_epochs(tmp_path,monkeypatch):
    from dataclasses import replace
    from engine.examples import fixture_instance
    from formal_benchmark import f7_train
    tiny=fixture_instance([dict(id='S',qs=[dict(mode='H',h='H',k='K',p=2)])])
    train={str(k):replace(tiny,id='bc_smoke_train_'+str(k)) for k in range(60)}
    validation={str(k):replace(tiny,id='bc_smoke_val_'+str(k)) for k in range(12)}
    monkeypatch.setattr(f7_train,'OUT',tmp_path)
    monkeypatch.setattr(f7_train,'bank',lambda split:train if split=='train' else validation)
    (tmp_path/'protocol.json').write_text('{}')
    lower,_=initialize('lower',20268411)
    save_agent(lower,tmp_path/'lower/20268411/best.pt','lower')
    result=f7_train.pretrain_upper(20268411)
    assert result['epochs']==10 and result['coverage']==60
    assert len(result['logs'])==10 and len(result['validation'])==3
    assert (tmp_path/'upper/20268411/expert_manifest.json').exists()
