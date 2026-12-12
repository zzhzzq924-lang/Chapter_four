"""F3 local event environment.

The event kernel and safety mask remain inherited from QualityStationEnv.
"""
from __future__ import annotations
import numpy as np
from .quality import QualityStationEnv
from .f3_release_features import descendant_min_load, release_lookahead
from .f3_release_policy import FEATURES

class ReleaseStationEnv(QualityStationEnv):
    feature_version='f3-dag-descendant-release-lookahead-v1'
    def local_observation(self):
        base=super().local_observation()
        rows=np.zeros((base.shape[0],len(FEATURES)),dtype=np.float32)
        rows[:,:base.shape[1]]=base
        statuses=self.event_env.snapshot()['statuses']
        records={r['stage_id']:r for r in self.event_env.snapshot()['records']}
        scale=self.reward_scale
        for i,q in enumerate(self.candidates[self.agent_id],1):
            stage=self.stages[q.stage_id]
            rows[i,QUALITY_SUCCESSOR_INDEX]=descendant_min_load(stage.id,self.instance,statuses,records,self.event_env.now)/scale
            if q.mode=='HR':
                feat,detail=release_lookahead(self,q,scale)
            else:
                feat,detail=np.zeros(5,dtype=np.float32),dict(resource_only=[],hr_targets=0,future_event=False,live_start_count=0)
            rows[i,base.shape[1]:]=feat
            self.last_release_detail[q.id]=detail
        feat,detail=release_lookahead(self,None,scale)
        rows[0,base.shape[1]:]=feat
        self.last_release_detail['PASS']=detail
        return rows
    def reset(self):
        self.last_release_detail={}
        return super().reset()

from .quality import QUALITY_LOCAL_FEATURES
QUALITY_FEATURES=tuple(QUALITY_LOCAL_FEATURES)
QUALITY_SUCCESSOR_INDEX=QUALITY_FEATURES.index('successor_load')
