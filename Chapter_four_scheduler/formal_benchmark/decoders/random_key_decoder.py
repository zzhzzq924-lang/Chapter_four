"""Four-segment random keys -> complete deterministic EventEnv schedule.

F: one legal-factory quantile per order.
P: one priority key per stage (DAG is never flattened).
A: one legal-alternative quantile per stage, after factory assignment.
W: decision-indexed WAIT preference keys, per factory. At most S+O real
   events per factory; key > .8 requests WAIT only when that action is legal.

Selected alternatives remain fixed for a chromosome. If none of them can
start now, advancing to the next real event is part of this serial schedule
generation scheme, not an illegal-action repair. No alternate policy is used.
"""
from dataclasses import dataclass
import numpy as np
from engine import EventEnv,StartAction,WaitAction
from model import FactoryAssignment,feasible_factories_by_order
from formal_benchmark.common import execute_assignment,export_feedback


@dataclass(frozen=True)
class Layout:
    orders: tuple
    stages: tuple
    factories: tuple
    wait_capacity: int

    @property
    def dimension(self): return len(self.orders)+2*len(self.stages)+len(self.factories)*self.wait_capacity


class RandomKeyDecoder:
    version='f0-event-random-keys-v1'

    def __init__(self,instance):
        self.instance=instance
        self.layout=Layout(tuple(o.id for o in instance.orders),tuple(sorted(s.id for s in instance.stages)),
                           tuple(f.id for f in instance.factories),2*len(instance.stages)+len(instance.orders)+2)
        self.feasible=feasible_factories_by_order(instance)

    @staticmethod
    def select(key,choices):
        if not choices: raise ValueError('Empty discrete key domain')
        return choices[min(int(key*len(choices)),len(choices)-1)]

    def decode(self,vector):
        x=np.asarray(vector,dtype=float)
        if x.shape!=(self.layout.dimension,) or not np.isfinite(x).all() or (x<0).any() or (x>1).any():
            raise ValueError('Random keys must be a finite [0,1] vector of exact layout size')
        no,ns=len(self.layout.orders),len(self.layout.stages)
        assignment=FactoryAssignment(tuple((o,self.select(x[i],self.feasible[o])) for i,o in enumerate(self.layout.orders)))
        owners=dict(assignment.order_to_factory)
        priority=dict(zip(self.layout.stages,x[no:no+ns]))
        selected={}
        stage={s.id:s for s in self.instance.stages}
        for i,s in enumerate(self.layout.stages):
            qs=tuple(sorted((q for q in self.instance.alternatives if q.stage_id==s and q.factory_id==owners[stage[s].order_id]),key=lambda q:q.id))
            selected[s]=self.select(x[no+ns+i],qs).id
        def local(projected):
            env=EventEnv(projected);decisions=[]
            fi=self.layout.factories.index(projected.factories[0].id)
            offset=no+2*ns+fi*self.layout.wait_capacity
            for index in range(self.layout.wait_capacity):
                if env.terminated: break
                legal=env.get_legal_actions()
                starts=[a for a in legal if isinstance(a,StartAction) and selected[a.stage_id]==a.alternative_id]
                wait=next((a for a in legal if isinstance(a,WaitAction)),None)
                request_wait=x[offset+index]>.8
                if wait is not None and (request_wait or not starts):
                    action=wait
                elif starts:
                    action=min(starts,key=lambda a:(priority[a.stage_id],a.stage_id))
                else:
                    raise RuntimeError('Selected-alternative decoder has no feasible event; no fallback')
                before=env.now;env.step(action)
                decisions.append(dict(kind='WAIT' if isinstance(action,WaitAction) else 'START',time=before,next_time=env.now,
                                      stage_id=getattr(action,'stage_id',None),alternative_id=getattr(action,'alternative_id',None),
                                      active_wait=isinstance(action,WaitAction) and bool(starts),wait_key=float(x[offset+index])))
            if not env.terminated: raise RuntimeError('Random-key event budget exhausted')
            return dict(_env=env,decisions=decisions,selected_alternatives=selected)
        feedback=execute_assignment(self.instance,assignment,local)
        return dict(**export_feedback(feedback),decoder_version=self.version,keys=x.tolist())
