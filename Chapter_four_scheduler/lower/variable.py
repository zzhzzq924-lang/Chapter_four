"""L2 variable-size features and masked learned pooling, on unchanged L1 engine.

Only the Critic representation and buffer packing change. The Actor, conditional
action protocol and COMPLETE-only reward still use existing implementations.
"""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from third_party.fjsp_gnn_drl.mlp import MLPActor, MLPCritic
from upper.policy import AllocationPolicy
from upper.ppo import PPO
from .env import StationEnv, LOCAL_FEATURES, STATUSES
from .mappo import MultiAgentMemory

FEATURE_VERSION = 'l2-entity-local-v1'
ENTITY_FEATURES = ('stage','worker','robot','station','object','alternative',
                   'NOT_READY','READY','RUNNING','COMPLETED','H','R','HR',
                   'duration','remaining','release_remaining','pred_done_fraction',
                   'pred_count','successor_count','candidate_count','station_rank',
                   'worker_rank','robot_rank','stage_rank','object_count','start','end',
                   'capability_count','reachability','legal_now')
CONTEXT_FEATURES = ('clock','cursor_fraction','round_has_start','log_stage_count',
                    'log_worker_count','log_robot_count','log_station_count','log_alternative_count')
L, E, C = len(LOCAL_FEATURES), len(ENTITY_FEATURES), len(CONTEXT_FEATURES)
PACKED_DIM = L + E + 1 + C


@dataclass(frozen=True)
class GlobalEntities:
    tokens: np.ndarray
    context: np.ndarray


class VariableStationEnv(StationEnv):
    """L1 action/event semantics inherited; global tokens replace flattened DAG."""
    feature_version = FEATURE_VERSION

    def global_observation(self):
        snap, scale, now = self.event_env.snapshot(), self.reward_scale, self.event_env.now
        records = {r['stage_id']: r for r in snap['records']}
        statuses, remaining = snap['statuses'], self._remaining()
        starts, _ = self._context()
        tokens = []
        def row(**values):
            tokens.append([values.get(name, 0.0) for name in ENTITY_FEATURES])
        for sid in self.stage_ids:
            s, record = self.stages[sid], records.get(sid, {})
            qs = [q for q in self.instance.alternatives if q.stage_id == sid]
            row(stage=1, **{v:float(statuses[sid]==v) for v in STATUSES},
                duration=min(q.duration for q in qs)/scale,
                remaining=max(0,record.get('end',now)-now)/scale,
                release_remaining=max(0,self.orders[s.order_id].release_time-now)/scale,
                pred_done_fraction=sum(statuses[p]=='COMPLETED' for p in s.predecessors)/max(1,len(s.predecessors)),
                pred_count=len(s.predecessors)/len(self.stage_ids),
                successor_count=sum(sid in t.predecessors for t in self.stages.values())/len(self.stage_ids),
                candidate_count=len(qs)/max(1,len(self.instance.alternatives)),
                stage_rank=self._rank(sid,self.stage_ids),object_count=len(s.object_ids)/max(1,len(self.instance.object_ids)),
                start=record.get('start',-1)/scale,end=record.get('end',-1)/scale)
        for kind, collection, ids in [('worker',self.instance.workers,self.worker_ids),
                                      ('robot',self.instance.robots,self.robot_ids),
                                      ('station',self.instance.stations,self.station_ids)]:
            for r in sorted(collection,key=lambda r:r.id):
                row(**{kind:1,kind+'_rank':self._rank(r.id,ids)},
                    remaining=remaining.get((kind.upper(),r.id),0)/scale,
                    capability_count=len(r.capability_tags)/10,
                    reachability=len(getattr(r,'eligible_station_ids',()))/len(self.station_ids))
        for g in sorted(self.instance.object_ids):
            row(object=1,remaining=remaining.get(('OBJECT',g),0)/scale)
        for k in self.station_ids:
            for q in self.candidates[k]:
                row(alternative=1,**{m:float(q.mode==m) for m in ('H','R','HR')},
                    duration=q.duration/scale,stage_rank=self._rank(q.stage_id,self.stage_ids),
                    station_rank=self._rank(k,self.station_ids),worker_rank=self._rank(q.worker_id,self.worker_ids),
                    robot_rank=self._rank(q.robot_id,self.robot_ids),legal_now=float(q.id in starts))
        context = [now/scale,self.cursor/len(self.station_ids),float(self.round_started)]
        context += [np.log1p(n)/10 for n in (len(self.stage_ids),len(self.worker_ids),len(self.robot_ids),
                                            len(self.station_ids),len(self.instance.alternatives))]
        return GlobalEntities(np.asarray(tokens,dtype=np.float32),np.asarray(context,dtype=np.float32))


def pack(local, central, mask):
    n = max(len(local),len(central.tokens))
    packed = np.zeros((n,PACKED_DIM),dtype=np.float32)
    padded_mask = np.zeros(n,dtype=bool)
    packed[:len(local),:L] = local
    packed[:len(central.tokens),L:L+E] = central.tokens
    packed[:len(central.tokens),L+E] = 1
    packed[:,L+E+1:] = central.context
    padded_mask[:len(mask)] = mask
    return packed,padded_mask


class MaskedEntityCritic(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        self.encoder = MLPActor(2,E,hidden,hidden)
        self.head = MLPCritic(3,2*hidden+C,hidden,1)

    def forward(self,tokens,valid,context):
        if not valid.any(dim=1).all():
            raise ValueError('Empty global entity set')
        encoded = self.encoder(tokens)
        mean = encoded.masked_fill(~valid[:,:,None],0).sum(dim=1)/valid.sum(dim=1,keepdim=True)
        maximum = encoded.masked_fill(~valid[:,:,None],float('-inf')).max(dim=1).values
        return self.head(torch.cat((mean,maximum,context),dim=-1)).squeeze(-1)


class VariablePolicy(AllocationPolicy):
    def __init__(self,model_paras):
        nn.Module.__init__(self)
        if model_paras.get('feature_version') != FEATURE_VERSION:
            raise ValueError('Unsupported L2 feature version')
        hidden=model_paras['hidden_dim']
        self.actor = MLPActor(3,L,hidden,1)
        self.critic = MaskedEntityCritic(hidden)

    # Original masked distribution and local-only act are inherited unchanged.
    def evaluate(self,observations,mask,actions):
        if observations.ndim!=3 or observations.shape[-1]!=PACKED_DIM:
            raise ValueError('Invalid L2 packed feature layout')
        dist=self.distribution(observations[:,:,:L],mask)
        if not mask.gather(1,actions[:,None]).all():
            raise ValueError('Buffer action violates saved L2 mask')
        values=self.critic(observations[:,:,L:L+E],observations[:,:,L+E]>0.5,observations[:,0,L+E+1:])
        return dist.log_prob(actions),values,dist.entropy()


class VariableMAPPO(PPO):
    def __init__(self,model_paras,train_paras):
        if train_paras.get('advantage_mode')!='fixed_active_normalized':
            raise ValueError('L2 requires fixed active advantages')
        super().__init__(model_paras,train_paras,policy_class=VariablePolicy)


class VariableMemory(MultiAgentMemory):
    def add_transition(self,local,central,mask,action,logprob,info,episode_id):
        obs,legal=pack(local,central,mask)
        self.add(obs,legal,action,logprob,info['reward'],info['terminal'])
        self.agent_ids.append(info['agent_id']);self.times.append(info['time'])
        self.next_times.append(info['next_time']);self.episode_ids.append(episode_id)

    def padded(self):
        """Fresh fixed-row view for the unchanged PPO stack; input never mutated."""
        from dataclasses import fields
        if not self.observations:
            raise ValueError('Empty L2 buffer')
        result=VariableMemory()
        for f in fields(MultiAgentMemory):
            setattr(result,f.name,list(getattr(self,f.name)))
        n=max(len(o) for o in self.observations)
        result.observations=[torch.nn.functional.pad(o,(0,0,0,n-len(o))) for o in self.observations]
        result.masks=[torch.nn.functional.pad(m,(0,n-len(m)),value=False) for m in self.masks]
        return result
