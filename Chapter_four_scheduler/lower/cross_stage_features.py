"""Stage-weighted external blocking; live legality, immutable static cache."""
from functools import lru_cache
import numpy as np
from engine.calendars import required_resources

RISK_FEATURES=('other_stage_any_conflict_fraction','other_stage_full_block_fraction',
               'full_block_criticality_fraction','mean_alternative_loss_fraction')
COORD_FEATURES=('other_legal_stage_fraction','other_max_remaining_path','other_active_station_fraction',
                'own_legal_stage_fraction','own_max_remaining_path')

def compute(env):
    if not hasattr(env,'_stage_static'):
        env._stage_static={q.id:frozenset(required_resources(env.stages[q.stage_id],q)) for qs in env.candidates.values() for q in qs}
        env._stage_min={s:min(q.duration for q in env.instance.alternatives if q.stage_id==s) for s in env.stage_ids}
        env._stage_succ={s:tuple(t.id for t in env.stages.values() if s in t.predecessors) for s in env.stage_ids}
    starts,_=env._context();statuses=env.event_env.snapshot()['statuses'];other={};own=set();stations=set()
    for k,qs in env.candidates.items():
        for q in qs:
            if q.id not in starts:continue
            if k==env.agent_id:own.add(q.stage_id)
            else:other.setdefault(q.stage_id,[]).append(q);stations.add(k)
    @lru_cache(None)
    def path(s):return 0 if statuses[s]=='COMPLETED' else env._stage_min[s]+max((path(t) for t in env._stage_succ[s]),default=0)
    context=np.asarray([len(other)/len(env.stage_ids),max(map(path,other),default=0)/env.reward_scale,
        len(stations)/max(1,len(env.station_ids)-1),len(own)/len(env.stage_ids),max(map(path,own),default=0)/env.reward_scale],dtype=np.float32)
    risk=np.zeros((env.max_actions,4),dtype=np.float32)
    for at,q in enumerate(env.candidates[env.agent_id],1):
        groups={s:alts for s,alts in other.items() if s!=q.stage_id}
        if not groups:continue
        hits={s:sum(bool(env._stage_static[q.id]&env._stage_static[p.id]) for p in alts) for s,alts in groups.items()}
        full={s for s in groups if hits[s]==len(groups[s])}
        risk[at]=[sum(v>0 for v in hits.values())/len(groups),len(full)/len(groups),
             sum(path(s) for s in full)/max(1,sum(path(s) for s in groups)),
             sum(hits[s]/len(groups[s]) for s in groups)/len(groups)]
    return risk,context
