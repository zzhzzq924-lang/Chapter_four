"""Frozen lower MAPPO + U1 upper PPO real feedback; no simultaneous updates."""

import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import torch

from allocation.coordinator import FactoryCoordinator
from model import FactoryAssignment,feasible_factories_by_order,load_instance
from upper.env import AllocationEnv,FEATURE_NAMES
from upper.io import load_policy as load_upper,save_checkpoint,seed_everything
from upper.ppo import PPO,Memory
from lower.variable_io import checkpoint_sha256,write_json


def feedback_json(feedback):
    return dict(Cmax=feedback.Cmax,schedule=feedback.schedule.to_dict(),metrics=feedback.metrics,factories=feedback.factory_runs,
                consistent=not feedback.consistency_issues)


def upper_rollout(env,policy,*,sample,memory=None):
    obs,mask=env.reset();transitions=[];reward_sum=0
    while not env.terminated:
        oid=env.orders[env.index].id
        action,lp=policy.act(obs,mask,sample=sample)
        next_obs,next_mask,reward,done,feedback=env.step(action)
        if memory is not None:memory.add(obs,mask,action,lp,reward,done)
        transitions.append(dict(order_id=oid,factory_id=env.factory_ids[action],action=action,mask=mask.tolist(),logprob=lp,reward=reward))
        obs,mask=next_obs,next_mask;reward_sum+=reward
    if not np.isclose(reward_sum,-feedback.Cmax/env.reward_scale):raise RuntimeError('Upper reward is not actual completion feedback')
    return feedback_json(feedback)|dict(assignments=env.assignments.copy(),reward=reward_sum,transitions=transitions)


def decision_probes(instance,policy):
    """Same pre-terminal observations as the feedback backend; no reward oracle."""
    result={}
    for prefix in ((0,1),(0,1,0),(0,1,1)):
        env=AllocationEnv(instance)
        obs,mask=env.reset()
        for action in prefix:obs,mask,*_=env.step(action)
        with torch.no_grad():
            dist=policy.distribution(torch.tensor(obs)[None],torch.tensor(mask)[None])
        result['O3' if len(prefix)==2 else 'O4_after_'+env.factory_ids[prefix[-1]]]=dist.probs[0].tolist()
    return result


def run_experiment(config,output):
    output=Path(output);instance=load_instance(config['instance_path']);lower=Path(config['lower_checkpoint'])
    before=checkpoint_sha256(lower)
    # Diagnostic enumeration of existing legal assignments, not an optimizer.
    feasible=feasible_factories_by_order(instance);orders=[o.id for o in instance.orders];comparisons=[]
    fixed=FactoryCoordinator(instance);mappo=FactoryCoordinator(instance,lower_policy='mappo',lower_checkpoint=lower)
    for index,choices in enumerate(itertools.product(*(feasible[o] for o in orders))):
        assignment=FactoryAssignment(tuple(zip(orders,choices)))
        a,b=fixed.execute(assignment),mappo.execute(assignment)
        write_json(output/'assignments'/f'{index:02d}_fixed.json',feedback_json(a))
        write_json(output/'assignments'/f'{index:02d}_mappo.json',feedback_json(b))
        comparisons.append(dict(assignments=dict(assignment.order_to_factory),fixed_Cmax=a.Cmax,mappo_Cmax=b.Cmax,
                                mappo_minus_fixed=b.Cmax-a.Cmax,factory_Cmax={k:v['Cmax'] for k,v in b.factory_runs.items()}))
    write_json(output/'assignment_comparison.json',comparisons)
    # Restore actual RP1 policy; only upper parameters can be updated below.
    seed_everything(config['seed'])
    raw=json.loads(Path(config['upper_checkpoint']).read_text(encoding='utf-8'))
    restored=load_upper(config['upper_checkpoint'],instance.digest,FEATURE_NAMES)
    agent=PPO(raw['model_paras'],config['ppo'])
    agent.policy.load_state_dict(restored.state_dict());agent.policy_old.load_state_dict(restored.state_dict())
    env=AllocationEnv(instance,lower_policy='mappo',lower_checkpoint=lower)
    save_checkpoint(output/'initial_upper.json',agent,raw['model_paras'],instance.digest,FEATURE_NAMES)
    initial=upper_rollout(env,agent.policy,sample=False);write_json(output/'initial_upper_execution.json',initial)
    initial_probe=decision_probes(instance,agent.policy)
    # Comparison: same pre-existing upper model through original fixed feedback.
    write_json(output/'initial_upper_fixed_execution.json',upper_rollout(AllocationEnv(instance),agent.policy,sample=False))
    seed_everything(config['seed']);memory=Memory();episodes=[];updates=[]
    for ep in range(1,config['episodes']+1):
        result=upper_rollout(env,agent.policy_old,sample=True,memory=memory)
        write_json(output/'upper_executions'/f'episode_{ep:03d}.json',result)
        episodes.append(dict(episode=ep,Cmax=result['Cmax'],reward=result['reward'],assignments=result['assignments'],consistent=result['consistent']))
        if ep%config['episodes_per_update']==0 or ep==config['episodes']:
            u=agent.update(memory);memory=Memory()
            with torch.random.fork_rng(devices=[]):greedy=upper_rollout(env,agent.policy,sample=False)
            u.update(episode=ep,greedy_Cmax=greedy['Cmax'],assignments=greedy['assignments']);updates.append(u)
    save_checkpoint(output/'final_upper.json',agent,raw['model_paras'],instance.digest,FEATURE_NAMES)
    final=upper_rollout(env,agent.policy,sample=False);write_json(output/'final_upper_execution.json',final)
    write_json(output/'upper_probes.json',dict(initial=initial_probe,final=decision_probes(instance,agent.policy)))
    write_json(output/'episodes.json',episodes);write_json(output/'updates.json',updates);write_json(output/'config.json',config)
    after=checkpoint_sha256(lower)
    if after!=before:raise RuntimeError('Frozen lower weights changed')
    summary=dict(comparisons=comparisons,upper_episodes=len(episodes),initial_greedy_Cmax=initial['Cmax'],final_greedy_Cmax=final['Cmax'],
                 actual_Cmax_values=sorted({e['Cmax'] for e in episodes}),validity_rate=sum(e['consistent'] for e in episodes)/len(episodes),
                 actor_updated=all(u['actor_delta']>0 for u in updates),critic_updated=all(u['critic_delta']>0 for u in updates),
                 lower_checkpoint_sha256_before=before,lower_checkpoint_sha256_after=after,
                 conclusion='Frozen-lower hierarchical interface verified; not simultaneous hierarchical optimization')
    write_json(output/'summary.json',summary);return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/l2_hierarchical.json');p.add_argument('--output',default='reports/P4_C03_L2/hierarchical')
    a=p.parse_args();print(json.dumps(run_experiment(json.loads(Path(a.config).read_text(encoding='utf-8')),a.output)))


if __name__=='__main__':main()
