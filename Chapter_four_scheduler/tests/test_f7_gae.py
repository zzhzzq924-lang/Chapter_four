import numpy as np
import pytest
import torch
from upper.f7_gae import gae,actor_advantages,F7Memory

def test_hand_calculation_nonzero_values():
    x=gae([0,0,-1],[.3,.2,.1],[False,False,True],[0,0,0],[True]*3)
    assert x['raw'].tolist()==pytest.approx([-1.18775,-1.145,-1.1])
    assert x['targets'].tolist()==pytest.approx([-.88775,-.945,-1.])

def test_two_episode_boundaries_no_bootstrap():
    x=gae([1,2,10],[.1,.2,100],[False,True,True],[1,1,2],[True]*3)
    assert x['targets'][-1]==10
    assert x['targets'][1]==2
    assert x['targets'][0]==pytest.approx(2.91)

@pytest.mark.parametrize('lam',[0.,1.])
def test_lambda_extremes(lam):
    x=gae([1,2,3],[.4,.5,.6],[False,False,True],[0]*3,[True]*3,lam=lam)
    expected=[1+.5,2+.6,3] if lam==0 else [6,5,3]
    assert x['targets'].tolist()==pytest.approx(expected)

def test_pass_trace_insertion_does_not_decay_physical_credit():
    base=gae([0,-1],[.2,.1],[False,True],[0,0],[True,True])
    extra=gae([0,0,-1],[.2,.1,.1],[False,False,True],[0]*3,[True,False,True])
    assert extra['raw'][0]==pytest.approx(base['raw'][0])
    assert extra['effective_lambda'].tolist()==[.95,1.,.95]

def test_forced_actions_participate_in_gae_not_normalization():
    raw=torch.tensor([4.,5.,6.]);active=torch.tensor([True,False,True])
    norm=actor_advantages(raw,active)
    assert norm.tolist()==[-1.,0.,1.] and raw.tolist()==[4.,5.,6.]
    assert actor_advantages(torch.tensor([3.]),torch.tensor([True])).item()==3.
    assert actor_advantages(torch.tensor([3.]),torch.tensor([False])).item()==0.

def test_padding_keeps_microdecision_metadata_and_masks_aligned():
    m=F7Memory()
    for n,e,d in [(2,0,True),(4,1,True)]:m.transition(np.ones((n,3)),np.ones(n,dtype=bool),0,0.,-1,d,e,'K1',2,3,True)
    padded=m.padded()
    assert padded.metadata==m.metadata
    assert padded.masks[0].tolist()==[True,True,False,False]
    assert m.observations[0].shape==(2,3)
    assert padded.metadata[1]['rollout_index']==1

def test_episode_id_change_without_done_rejected():
    with pytest.raises(ValueError):gae([0,-1],[0,0],[False,True],[0,1],[True,True])

def test_targets_are_detached_and_not_standardized():
    value=torch.tensor([.2,.1],requires_grad=True)
    x=gae([0,-1],value,[False,True],[0,0],[True,True])
    assert not x['targets'].requires_grad and not x['raw'].requires_grad
    assert torch.allclose(x['targets'],x['raw']+x['values'])
    assert x['targets'][-1]==-1
