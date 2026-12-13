"""Upper allocation environment with actual per-factory trial feedback."""
from dataclasses import replace
import numpy as np
from model import FactoryAssignment
from upper.h2 import subset
from formal_benchmark.decoders.d3qn_env import UpperEnv, pack
from .f3_trial_policy import DIM
from formal_benchmark.common import export_feedback
from validation.consistency import check_schedule

class F3TrialEnv(UpperEnv):
    """Upper allocation with real per-candidate trial feedback.

    ``trial_cache`` is deliberately opt-in so historical F3 experiments keep
    their original behaviour.  F4 supplies a cache keyed by the instance,
    candidate factory, assigned-order prefix and frozen lower-model digest.
    """
    def __init__(self, instance, capacity, lower_runner, *, trial_cache=None, lower_sha=None):
        self.trial_cache = trial_cache
        self.lower_sha = lower_sha or ''
        self.trial_cache_hits = 0
        self.trial_executions = 0
        super().__init__(instance, capacity, lower_runner)

    def reset(self):
        self.trial_cache_hits = 0
        self.trial_executions = 0
        return super().reset()

    def _cache_key(self, fid, proposed):
        return (self.instance.digest, str(fid), tuple(sorted(proposed.items())), self.lower_sha)

    def _trial_feedback(self, fid, proposed):
        key = self._cache_key(fid, proposed)
        if self.trial_cache is not None and key in self.trial_cache:
            self.trial_cache_hits += 1
            return self.trial_cache[key]
        partial = subset(self.instance, set(proposed))
        # The projected instance contains only already assigned orders plus the
        # current candidate.  No future order is exposed to the lower runner.
        fb = self.lower_runner(partial, FactoryAssignment(tuple(proposed.items())))
        self.trial_executions += 1
        if self.trial_cache is not None:
            self.trial_cache[key] = fb
        return fb

    def _trial_row(self,fid):
        if self.terminated:return np.zeros(5,dtype=np.float32)
        oid=self.orders[self.index].id
        if fid not in self.feasible[oid]:
            return np.zeros(5,dtype=np.float32)
        proposed=dict(self.assignments); proposed[oid]=fid
        fb=self._trial_feedback(fid, proposed)
        cf=next((v['Cmax'] for k,v in fb.factory_runs.items() if k==fid),0)
        before=self.partial.get(fid,{}).get('Cmax',0)
        other=[v.get('Cmax',0) for k,v in self.partial.items() if k!=fid]
        glob=max([cf,*other],default=cf)
        oldglob=max([v.get('Cmax',0) for v in self.partial.values()],default=0)
        # Waiting is measured against the actual release/predecessor-ready time
        # in the projected schedule, not against the record's own end time.
        run=fb.factory_runs.get(fid,{})
        recs={r['stage_id']:r for r in run.get('records',())}
        alts={q.id:q for q in self.instance.alternatives}
        stages={s.id:s for s in self.instance.stages}
        orders={o.id:o for o in self.instance.orders}
        wait=0
        for sid,r in recs.items():
            q=alts.get(r.get('chosen_alternative_id')); s=stages.get(sid)
            if q is None or s is None or q.mode!='HR': continue
            ready=max([getattr(orders.get(s.order_id),'release_time',0)] +
                      [recs[p]['end'] for p in s.predecessors if p in recs])
            wait += max(0,int(r['start'])-int(ready))
        s=max(1,self.reward_scale)
        return np.asarray((cf/s,(cf-before)/s,glob/s,(glob-oldglob)/s,wait/s),dtype=np.float32)
    def observation(self):
        base=super().observation() # 29 dims
        trial=np.vstack([self._trial_row(f) for f in self.factory_ids])
        return np.concatenate([base,trial],axis=1)
    def observe(self):
        return pack(self.observation(),self.action_mask(),self.capacity)

    def step(self, action):
        if self.terminated or type(action) is not int or not 0 <= action < len(self.factory_ids) or not self.action_mask()[action]:
            raise ValueError('Illegal F4 upper assignment')
        proposed=dict(self.assignments); proposed[self.orders[self.index].id]=self.factory_ids[action]
        feedback=self._trial_feedback(self.factory_ids[action], proposed)
        self.previous,self.partial=self.partial,{}
        for fid,run in feedback.factory_runs.items():
            row=dict(Cmax=run['Cmax'], stages=len(run.get('records',())))
            for occupation in run.get('occupations',()):
                kind=occupation['resource']['kind']; row[kind]=row.get(kind,0)+occupation['end']-occupation['start']
            self.partial[fid]=row
        self.prefixes.append(dict(assigned_orders=list(proposed), feedback=export_feedback(feedback)))
        self.assignments=proposed; self.index += 1
        if self.terminated:
            schedule=replace(feedback.schedule, instance_digest=self.instance.digest)
            check_schedule(self.instance,schedule).require_valid()
            self.feedback=replace(feedback,schedule=schedule)
        reward=-feedback.Cmax/self.reward_scale if self.terminated else 0.0
        return self.observe(), reward, self.terminated, self.feedback
