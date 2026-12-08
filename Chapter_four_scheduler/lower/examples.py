"""Explicit synthetic L1 pilot and scripted acceptance paths; no baseline solver."""

from engine.examples import fixture_instance, wait_instance
from .env import StationEnv


def training_instance():
    return fixture_instance([
        dict(id='A_H', objects=('GA',), qs=[dict(mode='H', h='H1', k='K1', p=4), dict(mode='H', h='H2', k='K1', p=6)]),
        dict(id='A_HR', pred=('A_H',), objects=('GA',), qs=[dict(mode='HR', h='H1', r='R1', k='K1', p=3), dict(mode='HR', h='H2', r='R2', k='K2', p=4)]),
        dict(id='A_R', pred=('A_HR',), objects=('GA',), qs=[dict(mode='R', r='R1', k='K1', p=5), dict(mode='R', r='R2', k='K3', p=4)]),
        dict(id='B', objects=('GB',), qs=[dict(mode='H', h='H1', k='K2', p=6), dict(mode='R', r='R2', k='K2', p=7)]),
        dict(id='C1', objects=('GC1',), qs=[dict(mode='H', h='H2', k='K3', p=2)]),
        dict(id='C2', objects=('GC2',), qs=[dict(mode='R', r='R1', k='K2', p=4)]),
        dict(id='D_JOIN', pred=('C1', 'C2'), objects=('GC1', 'GC2'), qs=[dict(mode='HR', h='H2', r='R2', k='K3', p=3)]),
        dict(id='E', objects=('GA',), qs=[dict(mode='H', h='H1', k='K3', p=3)]),
    ], horizon=100)


def scripted_wait(reserve_worker=True):
    """Same committed P=[0,4) as C-stage; station actions express 14 and 16."""
    env = StationEnv(wait_instance())
    plan = [(0, 'K1', 'P')]
    if reserve_worker:
        plan += [(4, 'K1', 'A_HR'), (7, 'K1', 'A_R'), (7, 'K2', 'B')]
    else:
        plan += [(0, 'K2', 'B'), (7, 'K1', 'A_HR'), (10, 'K1', 'A_R')]
    for _ in range(100):
        if env.terminated:
            result = env.result()
            if plan:
                raise AssertionError('Incomplete scripted path')
            return env, result
        match = next((p for p in plan if p[:2] == (env.event_env.now, env.agent_id)), None)
        action = env.action_for_stage(match[2]) if match else 0
        env.step(action)
        if match:
            plan.remove(match)
    raise RuntimeError('Script exceeded finite decision bound')
