"""Saved abstract multi-size recipes; held-out instances never select checkpoints."""

from engine.examples import fixture_instance, wait_instance
from model import generate_instance
from model.examples import example_hrc
from .examples import training_instance


def instances():
    train = {
        'train_K1_S3': fixture_instance([
            dict(id='A',qs=[dict(id='A_fast',mode='HR',h='H1',r='R1',k='K1',p=2),dict(id='A_slow',mode='H',h='H1',k='K1',p=8)]),
            dict(id='B',pred=('A',),qs=[dict(mode='R',r='R1',k='K1',p=5),dict(mode='H',h='H1',k='K1',p=3)]),
            dict(id='C',qs=[dict(mode='H',h='H1',k='K1',p=4),dict(mode='R',r='R1',k='K1',p=7)]),
        ]),
        'train_K2_S4': example_hrc(),
        'train_K3_S8': training_instance(),
    }
    test = {
        'test_K1_S5': generate_instance(dict(factories=[dict(workers=2,robots=2,stations=1)],orders=1,stages_per_order=5,topology='fork_join'),20261214),
        'test_K2_S6': generate_instance(dict(factories=[dict(workers=2,robots=1,stations=2)],orders=1,stages_per_order=6,topology='fork_join'),20261215),
        'test_K3_S7': generate_instance(dict(factories=[dict(workers=3,robots=1,stations=3)],orders=1,stages_per_order=7,topology='fork_join'),20261216),
    }
    return train,test
