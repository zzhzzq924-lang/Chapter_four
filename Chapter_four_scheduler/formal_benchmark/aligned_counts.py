"""Actual successful EventEnv operations, separate from station microdecisions."""
from collections import Counter,defaultdict
from contextlib import contextmanager
from engine import EventEnv,StartAction,WaitAction
from allocation.coordinator import FactoryCoordinator

COUNTS=defaultdict(Counter)
CURRENT='unscoped'


@contextmanager
def phase(name):
    global CURRENT
    old=CURRENT;CURRENT=name
    try:yield
    finally:CURRENT=old


def snapshot(name):return dict(COUNTS[name])


def install():
    original=(EventEnv.__init__,EventEnv.reset,EventEnv.step,FactoryCoordinator.execute)
    def init(self,*a,**kw):COUNTS[CURRENT]['event_env_constructs']+=1;original[0](self,*a,**kw)
    def reset(self,*a,**kw):COUNTS[CURRENT]['event_env_resets']+=1;return original[1](self,*a,**kw)
    def step(self,action):
        COUNTS[CURRENT]['event_step_attempts']+=1
        result=original[2](self,action)
        COUNTS[CURRENT]['successful_event_steps']+=1
        COUNTS[CURRENT]['START' if isinstance(action,StartAction) else 'WAIT']+=1
        return result
    def execute(self,*a,**kw):COUNTS[CURRENT]['coordinator_execute_calls']+=1;return original[3](self,*a,**kw)
    EventEnv.__init__=init;EventEnv.reset=reset;EventEnv.step=step;FactoryCoordinator.execute=execute
    def restore():EventEnv.__init__,EventEnv.reset,EventEnv.step,FactoryCoordinator.execute=original
    return restore
