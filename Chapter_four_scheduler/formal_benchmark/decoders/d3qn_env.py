"""Centralized candidate D3QN adapters on the unchanged C-stage EventEnv.

Lower action 0 = PASS/WAIT for the whole factory, legal only with a real future
event. Other actions explicitly select stage, station and H/R/HR combination.
Unlike station MAPPO there are no artificial station turns or local PASS loops.
"""
import numpy as np
from engine import EventEnv, StartAction, WaitAction
from model import FactoryAssignment
from upper.env import AllocationEnv
from upper.h2 import subset
from formal_benchmark.common import execute_assignment

LOWER_FEATURES = ('wait','stage_rank','station_rank','worker_rank','robot_rank','H','R','HR',
                  'duration','relative_duration','not_ready','ready','running','completed',
                  'pred_fraction','pred_remaining','release_remaining','worker_remaining',
                  'robot_remaining','station_remaining','object_remaining','successor_load',
                  'worker_competition','robot_competition','station_competition','clock',
                  'remaining_stages','ready_stages','hr_remaining','workers','robots','stations')
UPPER_EXTRA = ('actual_partial_Cmax','worker_time','robot_time','station_time','partial_delta','assigned_stages')


def pack(rows, legal, capacity):
    if len(rows) > capacity or len(rows) != len(legal):
        raise ValueError('Candidate capacity exceeded or mask mismatch')
    obs = np.zeros((capacity, rows.shape[1] + 1), dtype=np.float32)
    obs[:len(rows), :-1] = rows
    obs[:len(rows), -1] = 1  # candidate-present, distinct from currently legal
    mask = np.zeros(capacity, dtype=bool); mask[:len(legal)] = legal
    return dict(obs=obs, mask=mask)


class LowerEnv:
    def __init__(self, instance, capacity):
        self.instance, self.capacity = instance, capacity
        self.event_env = EventEnv(instance)
        self.qs = tuple(sorted(instance.alternatives, key=lambda q:q.id))
        self.stage = {s.id:s for s in instance.stages}
        self.order = {o.id:o for o in instance.orders}
        self.stages = tuple(sorted(self.stage)); self.stations = tuple(sorted(k.id for k in instance.stations))
        self.workers = tuple(sorted(w.id for w in instance.workers)); self.robots = tuple(sorted(r.id for r in instance.robots))
        self.minimum = {s:min(q.duration for q in self.qs if q.stage_id == s) for s in self.stages}
        self.successors = {s:tuple(t.id for t in instance.stages if s in t.predecessors) for s in self.stages}
        self.scale = max(1, instance.time_upper_bound)
        self.decisions = []

    @staticmethod
    def rank(key, ids):
        return 0 if key is None else (ids.index(key) + 1) / len(ids)

    def observation(self):
        snap = self.event_env.snapshot(); now = self.event_env.now
        states = snap['statuses']; ready = {s for s,v in states.items() if v == 'READY'}
        records = {r['stage_id']:r for r in snap['records']}
        remain = {(o.resource.kind,o.resource.id):o.end-now for o in self.event_env.get_resource_occupations() if o.start <= now < o.end}
        legal = self.event_env.get_legal_actions()
        ids = {a.alternative_id for a in legal if isinstance(a, StartAction)}
        mask = [any(isinstance(a, WaitAction) for a in legal)] + [q.id in ids for q in self.qs]
        common = [now/self.scale, sum(v!='COMPLETED' for v in states.values())/len(states), len(ready)/len(states),
                  sum('HR' in s.allowed_modes and states[s.id]!='COMPLETED' for s in self.stage.values())/len(states),
                  len(self.workers)/10, len(self.robots)/10, len(self.stations)/10]
        rows = np.zeros((len(self.qs)+1,len(LOWER_FEATURES)),dtype=np.float32)
        rows[0,0] = 1; rows[0,-7:] = common
        for i,q in enumerate(self.qs,1):
            s = self.stage[q.stage_id]; pred = s.predecessors
            competition = [len({x.stage_id for x in self.qs if x.stage_id in ready and getattr(x,field)==key})/len(states)
                           if key is not None else 0 for field,key in [('worker_id',q.worker_id),('robot_id',q.robot_id),('station_id',q.station_id)]]
            rows[i] = [0,self.rank(s.id,self.stages),self.rank(q.station_id,self.stations),self.rank(q.worker_id,self.workers),
                       self.rank(q.robot_id,self.robots),float(q.mode=='H'),float(q.mode=='R'),float(q.mode=='HR'),
                       q.duration/self.scale,q.duration/self.minimum[s.id],*[float(states[s.id]==v) for v in ('NOT_READY','READY','RUNNING','COMPLETED')],
                       sum(states[p]=='COMPLETED' for p in pred)/max(1,len(pred)),
                       max((max(0,records.get(p,{}).get('end',now)-now) for p in pred),default=0)/self.scale,
                       max(0,self.order[s.order_id].release_time-now)/self.scale,
                       remain.get(('WORKER',q.worker_id),0)/self.scale,remain.get(('ROBOT',q.robot_id),0)/self.scale,
                       remain.get(('STATION',q.station_id),0)/self.scale,
                       max((remain.get(('OBJECT',g),0) for g in s.object_ids),default=0)/self.scale,
                       sum(self.minimum[t] for t in self.successors[s.id] if states[t]!='COMPLETED')/self.scale,*competition,*common]
        return pack(rows, mask, self.capacity)

    @property
    def terminated(self): return self.event_env.terminated

    def step(self, action):
        obs = self.observation()
        if type(action) is not int or not 0 <= action < self.capacity or not obs['mask'][action]:
            raise ValueError('Illegal lower D3QN action; no fallback')
        before = self.event_env.now
        if action == 0:
            self.event_env.step(WaitAction(self.event_env.state_version))
        else:
            q = self.qs[action-1]
            self.event_env.step(StartAction(q.stage_id,q.id,self.event_env.state_version))
        done = self.terminated
        # Exact telescoping reward, gamma=1: sum rewards = -actual Cmax/Tref.
        # No duration proxy or heuristic demonstration labels.
        reward = -(self.event_env.now-before)/self.scale
        self.decisions.append(dict(action=action,kind='WAIT' if not action else 'START',time=before,next_time=self.event_env.now,
                                   alternative_id=None if not action else self.qs[action-1].id,
                                   active_wait=not action and bool(obs['mask'][1:].any())))
        return self.observation(),reward,done


class UpperEnv(AllocationEnv):
    """Inherited static allocation features + real frozen-D3QN prefix feedback.

    Only assigned orders enter prefix scheduling. No MAPPO path is called.
    """
    def __init__(self, instance, capacity, lower_runner):
        self.capacity, self.lower_runner = capacity, lower_runner
        self.partial, self.previous, self.prefixes = {}, {}, []
        super().__init__(instance)

    def reset(self):
        self.partial, self.previous, self.prefixes = {}, {}, []
        return super().reset()

    def observation(self):
        base = super().observation()
        extra = np.zeros((len(self.factory_ids),len(UPPER_EXTRA)),dtype=np.float32)
        for n,f in enumerate(self.factory_ids):
            r = self.partial.get(f,{})
            extra[n] = [r.get('Cmax',0)/100,r.get('WORKER',0)/100,r.get('ROBOT',0)/100,
                        r.get('STATION',0)/100,(r.get('Cmax',0)-self.previous.get(f,{}).get('Cmax',0))/100,r.get('stages',0)/50]
        return np.concatenate([base,extra],axis=1)

    def observe(self): return pack(self.observation(),self.action_mask(),self.capacity)

    def step(self, action):
        if self.terminated or type(action) is not int or not 0 <= action < len(self.factory_ids) or not self.action_mask()[action]:
            raise ValueError('Illegal upper D3QN action; no fallback')
        proposed = dict(self.assignments); proposed[self.orders[self.index].id] = self.factory_ids[action]
        partial = subset(self.instance,set(proposed))
        feedback = execute_assignment(partial,FactoryAssignment(tuple(proposed.items())),self.lower_runner)
        self.previous,self.partial = self.partial,{}
        for f,run in feedback.factory_runs.items():
            row = dict(Cmax=run['Cmax'],stages=len(run['records']))
            for o in run['occupations']:
                key=o['resource']['kind']; row[key]=row.get(key,0)+o['end']-o['start']
            self.partial[f]=row
        self.prefixes.append(dict(assigned_orders=list(proposed),feedback=__import__('formal_benchmark.common',fromlist=['export_feedback']).export_feedback(feedback)))
        self.assignments=proposed; self.index+=1
        if self.terminated:
            from dataclasses import replace
            from validation.consistency import check_schedule
            schedule=replace(feedback.schedule,instance_digest=self.instance.digest)
            check_schedule(self.instance,schedule).require_valid()
            self.feedback=replace(feedback,schedule=schedule)
        return self.observe(),-feedback.Cmax/self.reward_scale if self.terminated else 0.,self.terminated
