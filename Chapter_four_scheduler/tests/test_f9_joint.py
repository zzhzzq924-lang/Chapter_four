from formal_benchmark.run_f9_joint import gate,initialized
from formal_benchmark.f7_runtime import tensor_hash
import torch

def score(mean,a=10,b=20,c=30):return dict(mean=mean,groups=dict(simple=a,medium=b,complex=c))
def test_joint_gate_rejects_local_only_or_group_regression():
    ref=score(20)
    assert not gate(score(20),ref,ref,.02)
    assert not gate(score(19,c=31),ref,ref,.02)
    assert gate(score(19,c=30.5),ref,ref,.02)
def test_gate_protects_initial_groups_after_repeated_acceptance():
    assert not gate(score(18,c=31),score(19,c=30.5),score(20),.02)
def test_inherited_f4_weights_are_exact():
    from formal_benchmark.f7_runtime import source_upper,source_lower
    u,l=initialized(20268411)
    for a,p in [(u,source_upper(20268411)),(l,source_lower(20268411))]:
        raw=torch.load(p,map_location='cpu',weights_only=True)
        assert all(torch.equal(v,raw['weights'][k]) for k,v in a.policy.state_dict().items())
    assert l.optimizer.param_groups[0]['lr']==.0002

def test_frozen_f9_data_counts_and_hashes():
    from collections import Counter
    from formal_benchmark.run_f9_joint import OUT,read
    from formal_benchmark.unified import sha256
    p=read(OUT/'protocol.json')
    assert Counter(r['split'] for r in p['data'])==dict(train=30,validation=12,test=12)
    assert len({r['semantic'] for r in p['data']})==54
    assert all(sha256(OUT/r['path'])==r['sha256'] for r in p['data'])
    assert Counter(r['group'] for r in p['data'] if r['split']=='validation')==dict(simple=4,medium=4,complex=4)
