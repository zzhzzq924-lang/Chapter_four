"""Upper allocation environment with actual per-factory trial feedback."""
from dataclasses import replace
import numpy as np
from model import FactoryAssignment
from upper.h2 import subset
from formal_benchmark.decoders.d3qn_env import UpperEnv, pack
from .f3_trial_policy import DIM

class F3TrialEnv(UpperEnv):
    def _trial_row(self,fid):
        if self.terminated:return np.zeros(5,dtype=np.float32)
        oid=self.orders[self.index].id
        proposed=dict(self.assignments); proposed[oid]=fid
        partial=subset(self.instance,set(proposed))
        fb=self.lower_runner(partial,FactoryAssignment(tuple(proposed.items())))
        cf=next((v['Cmax'] for k,v in fb.factory_runs.items() if k==fid),0)
        before=self.partial.get(fid,{}).get('Cmax',0)
        other=[v.get('Cmax',0) for k,v in self.partial.items() if k!=fid]
        glob=max([cf,*other],default=cf)
        oldglob=max([v.get('Cmax',0) for v in self.partial.values()],default=0)
        # Waiting is measured against the actual release/predecessor-ready time
        # in the projected schedule, not against the record's own end time.
        recs={r.stage_id:r for r in getattr(fb.schedule,'records',())}
        alts={q.id:q for q in self.instance.alternatives}
        stages={s.id:s for s in self.instance.stages}
        orders={o.id:o for o in self.instance.orders}
        wait=0
        for sid,r in recs.items():
            q=alts.get(r.alternative_id); s=stages.get(sid)
            if q is None or s is None or q.mode!='HR': continue
            ready=max([getattr(orders.get(s.order_id),'release_time',0)] +
                      [recs[p].end for p in s.predecessors if p in recs])
            wait += max(0,int(r.start)-int(ready))
        s=max(1,self.reward_scale)
        return np.asarray((cf/s,(cf-before)/s,glob/s,(glob-oldglob)/s,wait/s),dtype=np.float32)
    def observation(self):
        base=super().observation() # 29 dims
        trial=np.vstack([self._trial_row(f) for f in self.factory_ids])
        return np.concatenate([base,trial],axis=1)
    def observe(self):
        return pack(self.observation(),self.action_mask(),self.capacity)
