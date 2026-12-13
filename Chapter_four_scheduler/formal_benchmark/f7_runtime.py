"""F7 actual lower rollouts, frozen-factory cache, and upper feedback path."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib,random
from pathlib import Path
import numpy as np
import torch
from model import FactoryAssignment
from allocation.coordinator import project_factory
from formal_benchmark.common import execute_assignment,export_feedback
from formal_benchmark.unified import check_result,sha256
from lower.f7_release_env import F7ReleaseStationEnv
from lower.f3_release_policy import parameters as lp,FEATURE_VERSION as LV
from upper.f3_trial_policy import parameters as up,FEATURE_VERSION as UV
from upper.f7_trial_env import F7TrialEnv
from upper.f7_gae import F7ReleaseMAPPO,F7UpperPPO,F7Memory
from .f7_data import config,source_lower,source_upper,EXPECTED_LOWER

def tensor_hash(policy,prefix=''):
    h=hashlib.sha256()
    for k,v in sorted(policy.state_dict().items()):
        if k.startswith(prefix):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state())
def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])

@contextmanager
def preserve_rng():
    state=rng_state()
    try:yield
    finally:restore_rng(state)

def make_agent(layer):return F7ReleaseMAPPO(lp(),config('lower')) if layer=='lower' else F7UpperPPO(up(),config('upper'))

def initialize(layer,seed):
    path=source_lower(seed) if layer=='lower' else source_upper(seed)
    if layer=='lower' and sha256(path)!=EXPECTED_LOWER[seed]:raise ValueError('Unexpected RP4 source weights')
    raw=torch.load(path,map_location='cpu',weights_only=True)
    if raw['feature_version']!=(LV if layer=='lower' else UV):raise ValueError('Actor feature mismatch')
    a=make_agent(layer);actor={k.removeprefix('actor.'):v for k,v in raw['weights'].items() if k.startswith('actor.')}
    a.policy.actor.load_state_dict(actor,strict=True);a.policy_old.load_state_dict(a.policy.state_dict())
    return a,dict(source=str(path),source_sha256=sha256(path),method='Actor inherited exactly; original Critic structure freshly initialized; fresh Adam',actor_hash=tensor_hash(a.policy,'actor.'))

def save_agent(a,path,layer,**metadata):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(format='F7-gae-dense-v1',layer=layer,feature_version=LV if layer=='lower' else UV,
                    weights=a.policy.state_dict(),tensor_hash=tensor_hash(a.policy),**metadata),path)

def load_agent(path,layer):
    raw=torch.load(path,map_location='cpu',weights_only=True)
    if raw.get('format')!='F7-gae-dense-v1' or raw['layer']!=layer or raw['feature_version']!=(LV if layer=='lower' else UV):raise ValueError('F7 checkpoint mismatch')
    with torch.random.fork_rng():a=make_agent(layer)
    a.policy.load_state_dict(raw['weights'],strict=True);a.policy_old.load_state_dict(raw['weights'],strict=True)
    if tensor_hash(a.policy)!=raw['tensor_hash']:raise ValueError('Tensor checkpoint digest mismatch')
    return a

def local_rollout(agent,instance,training=False,memory=None,episode_id=0):
    env=F7ReleaseStationEnv(instance);policy=agent.policy_old if training else agent.policy
    rewards=[];counts=dict(physical=0,micro=0,START=0,WAIT=0,PASS=0)
    for _ in range(len(env.station_ids)*(3*len(instance.stages)+len(instance.orders)+5)):
        local,central,mask=env.observe();act,logprob=policy.act(local,mask,sample=training)
        reward,done,info=env.step(act);info['episode_id']=episode_id
        if training:memory.lower(local,central,mask,act,logprob,info,episode_id)
        rewards.append(reward);counts['micro']+=1;counts['START']+=int(bool(act));counts['WAIT']+=int(info['dt']>0);counts['PASS']+=int(not act);counts['physical']+=int(bool(act))+int(info['dt']>0)
        if done:break
    if not env.terminated:raise RuntimeError('F7 local rollout incomplete')
    err=abs(sum(rewards)+env.event_env.now/env.reward_scale)
    if err>1e-6:raise AssertionError('Dense local return mismatch')
    return dict(_env=env.event_env,decisions=env.decisions,lower_policy='F7-PPO-MAPPO',counts=counts,
                reward_audit=dict(sum_rewards=sum(rewards),Cmax=env.event_env.now,scale=env.reward_scale,error=err))

class ReboundEnv:
    def __init__(self,env,digest,bound):
        self.env=env;self.digest=digest
        if env.now>bound:raise ValueError('Cached schedule violates requested safe bound')
    @property
    def now(self):return self.env.now
    def get_schedule(self):return replace(self.env.get_schedule(),instance_digest=self.digest)
    def get_trace(self):return self.env.get_trace()
    def get_resource_occupations(self):return self.env.get_resource_occupations()

class FactoryCache:
    version='f7-factory-order-set-v1'
    def __init__(self,lower,lower_sha,enabled=True):
        self.lower=lower;self.lower_sha=lower_sha;self.enabled=enabled;self.cache={};self.hits=0;self.executions=0;self.parent_digests={}
    def execute(self,instance,assignment):
        def local(projected):
            # Parent prefix changes do not change a factory's order set.
            # Feature semantics and original safe bounds are fixed; the cached
            # EventEnv records are replayed through the independent checker.
            key=(self.parent_digests.get(instance.id,instance.id),tuple(f.id for f in projected.factories),tuple(sorted(o.id for o in projected.orders)),
                 self.lower_sha,LV,self.version,
                 hashlib.sha256(repr((projected.workers,projected.robots,projected.stations,projected.orders,
                                      projected.stages,projected.alternatives,projected.object_ids)).encode()).hexdigest())
            if self.enabled and key in self.cache:
                self.hits+=1;result=dict(self.cache[key])
                # subset() recomputes a safe prefix serial bound. This is not
                # a policy input; only its resulting serialization digest can
                # differ for an otherwise identical factory. Rebind the record
                # header, then common.execute_assignment independently checks
                # the original executed records against the requested input.
                result['_env']=ReboundEnv(result['_env'],projected.digest,projected.time_upper_bound)
                return result
            result=local_rollout(self.lower,projected);self.executions+=1
            if self.enabled:self.cache[key]=result
            return dict(result)
        return execute_assignment(instance,assignment,local)

def make_upper_env(instance,cache):
    # Each partial feedback is genuinely executed; cache only reuses a single
    # factory's identical resource/order/DAG state under identical lower SHA.
    cache.parent_digests[instance.id]=instance.digest
    return F7TrialEnv(instance,3,cache.execute,trial_cache={},lower_sha=cache.lower_sha)

def upper_rollout(agent,lower,instance,lower_sha,training=False,memory=None,episode_id=0,cache=None,expert=False):
    cache=cache or FactoryCache(lower,lower_sha);env=make_upper_env(instance,cache)
    obs=env.observe();steps=[];expert_rows=[]
    while not env.terminated:
        if expert:
            scores=[]
            for n,fid in enumerate(env.factory_ids):
                if not obs['mask'][n]:continue
                proposed=dict(env.assignments);proposed[env.orders[env.index].id]=fid
                fb=env._trial_feedback(fid,proposed)
                own=fb.factory_runs[fid]['Cmax'];glob=fb.Cmax
                scores.append((glob,own,fid,n))
            action=min(scores)[-1];logprob=0.
            expert_rows.append(dict(obs=obs['obs'].tolist(),mask=obs['mask'].tolist(),action=action,scores=scores,
                                     prefix_before=max((v['Cmax'] for v in env.partial.values()),default=0)))
        else:
            policy=agent.policy_old if training else agent.policy
            action,logprob=policy.act(obs['obs'],obs['mask'],sample=training)
        nxt,reward,done,_=env.step(action)
        info=dict(env.reward_log[-1],episode_id=episode_id,order=env.orders[env.index-1].id,
                  factory=env.factory_ids[action],action=action,mask=obs['mask'].tolist())
        if training:memory.transition(obs['obs'],obs['mask'],action,logprob,reward,done,episode_id,physical_step=True)
        steps.append(info);obs=nxt
    result=export_feedback(env.feedback);check_result(instance,result)
    if abs(sum(x['reward'] for x in steps)+result['Cmax']/env.reward_scale)>1e-6:raise AssertionError('Upper telescope')
    result.update(allocation_decisions=steps,reward_audit=dict(sum_rewards=env.reward_total,Cmax=result['Cmax'],scale=env.reward_scale,error=abs(env.reward_total+result['Cmax']/env.reward_scale)),
                  lower_sha=lower_sha,cache_hits=cache.hits,trial_executions=cache.executions)
    if expert:
        for row in expert_rows:row['target']=-(result['Cmax']-row['prefix_before'])/env.reward_scale
        result['expert_rows']=expert_rows
    return result
