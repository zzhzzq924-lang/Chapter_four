"""L2 mixed-size actual rollouts, frozen-checkpoint evaluation and learning probes."""

import argparse
import json
from pathlib import Path
import platform
import numpy as np
import torch
from engine.examples import wait_instance
from model import save_instance
from upper.io import seed_everything
from .variable import VariableMAPPO,VariableMemory,VariableStationEnv
from .variable_examples import instances
from .variable_io import parameters,save_policy,load_policy,write_json,checkpoint_sha256,validate_mapping
from .train import run_episode


def execution(env,policy,*,sample=False,reset=True):
    result=run_episode(env,policy,sample=sample,reset=reset)
    minimum={s.id:min(q.duration for q in env.instance.alternatives if q.stage_id==s.id) for s in env.instance.stages}
    durations={q.id:q.duration for q in env.instance.alternatives}
    result['shortest_candidate_fraction']=sum(durations[r['chosen_alternative_id']]==minimum[r['stage_id']] for r in result['schedule']['records'])/len(minimum)
    return result


def greedy_set(policy,suite):
    with torch.random.fork_rng(devices=[]):
        return {name:execution(VariableStationEnv(instance),policy) for name,instance in suite.items()}


def root_probe(policy,instance):
    env=VariableStationEnv(instance);local,_,mask=env.observe()
    with torch.no_grad():
        probabilities=policy.distribution(torch.tensor(local)[None],torch.tensor(mask)[None]).probs[0].tolist()
    choices=[dict(id=q.id,stage=q.stage_id,duration=q.duration,probability=probabilities[i]) for i,q in enumerate(env.candidates[env.agent_id],1) if mask[i]]
    a=[q for q in choices if q['stage']=='A']
    return dict(choices=choices,A_fast_conditional_probability=sum(q['probability'] for q in a if q['id']=='A_fast')/sum(q['probability'] for q in a))


def save_chunk(folder,ep,result):
    path=Path(folder)/'executions'/f'batch_{(ep-1)//12:03d}.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')


def train_seed(config,train,seed,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if any(folder.glob('executions/*.jsonl')):
        raise ValueError('Use a fresh output directory; do not append to previous training')
    seed_everything(seed);params=parameters(config['hidden_dim']);agent=VariableMAPPO(params,config['ppo'])
    digests=[i.digest for i in train.values()]
    save_policy(folder/'initial_policy.json',agent.policy,params,digests)
    initial=greedy_set(agent.policy,train)
    scales={n:VariableStationEnv(i).reward_scale for n,i in train.items()}
    score=lambda results:float(np.mean([r['Cmax']/scales[n] for n,r in results.items()]))
    best,best_episode=score(initial),0
    save_policy(folder/'best_policy.json',agent.policy,params,digests)
    probes=[dict(episode=0,**root_probe(agent.policy,next(iter(train.values()))))]
    memory,episodes,updates=VariableMemory(),[],[]
    names=list(train)
    for ep in range(1,config['episodes']+1):
        name=names[(ep-1)%len(names)];env=VariableStationEnv(train[name])
        result=run_episode(env,agent.policy_old,memory=memory,episode_id=ep)
        result.update(episode=ep,instance_name=name,instance_digest=env.instance.digest)
        qdur={q.id:q.duration for q in env.instance.alternatives}
        shortest=sum(qdur[r['chosen_alternative_id']]==min(q.duration for q in env.instance.alternatives if q.stage_id==r['stage_id']) for r in result['schedule']['records'])/len(env.instance.stages)
        result['shortest_candidate_fraction']=shortest;save_chunk(folder,ep,result)
        episodes.append(dict(episode=ep,instance=name,Cmax=result['Cmax'],reward=result['reward'],valid=result['valid'],complete=result['complete'],shortest_candidate_fraction=shortest))
        if ep%config['episodes_per_update']==0 or ep==config['episodes']:
            padded=memory.padded();u=agent.update(padded)
            evaluated=greedy_set(agent.policy,train);value=score(evaluated)
            u.update(episode=ep,greedy_Cmax={n:r['Cmax'] for n,r in evaluated.items()},normalized_score=value,
                     raw_row_min=min(len(o) for o in memory.observations),raw_row_max=max(len(o) for o in memory.observations))
            write_json(folder/'buffers'/f'update_{len(updates)+1:03d}.json',dict(
                agent_ids=memory.agent_ids,episode_ids=memory.episode_ids,times=memory.times,next_times=memory.next_times,
                row_lengths=[len(o) for o in memory.observations],batch_rows=len(padded.masks[0]),
                legal_indexes=[torch.nonzero(m).flatten().tolist() for m in memory.masks],actions=memory.action_indexes,
                old_logprobs=memory.logprobs,rewards=memory.rewards,terminals=memory.is_terminals,
                returns=u.pop('return_values'),advantages=u.pop('fixed_advantages')))
            updates.append(u)
            probes.append(dict(episode=ep,**root_probe(agent.policy,next(iter(train.values())))))
            if value<best-1e-12:
                best,best_episode=value,ep;save_policy(folder/'best_policy.json',agent.policy,params,digests)
            memory=VariableMemory()
    save_policy(folder/'final_policy.json',agent.policy,params,digests)
    final=greedy_set(agent.policy,train)
    write_json(folder/'initial_execution.json',initial);write_json(folder/'final_execution.json',final)
    write_json(folder/'episodes.json',episodes);write_json(folder/'updates.json',updates);write_json(folder/'choice_probes.json',probes)
    result=dict(seed=seed,episodes=len(episodes),updates=len(updates),best_episode=best_episode,best_normalized_score=best,
                initial_Cmax={n:r['Cmax'] for n,r in initial.items()},final_Cmax={n:r['Cmax'] for n,r in final.items()},
                completion_rate=sum(e['complete'] for e in episodes)/len(episodes),validation_rate=sum(e['valid'] for e in episodes)/len(episodes),
                actor_updated=all(u['actor_delta']>0 for u in updates),critic_updated=all(u['critic_delta']>0 for u in updates),
                A_fast_probability_before=probes[0]['A_fast_conditional_probability'],A_fast_probability_after=probes[-1]['A_fast_conditional_probability'])
    write_json(folder/'summary.json',result);return result


def evaluate_checkpoint(checkpoint,suite,folder,seed=20261230,samples=3):
    before=checkpoint_sha256(checkpoint);seed_everything(seed);results={}
    for name,instance in suite.items():
        env=VariableStationEnv(instance);policy=load_policy(checkpoint,env)
        runs=[execution(env,policy)]+[execution(env,policy,sample=True) for _ in range(samples)]
        write_json(Path(folder)/(name+'.json'),dict(checkpoint_sha256=before,runtime_mapping=validate_mapping(env),runs=runs))
        results[name]=dict(stations=len(instance.stations),stages=len(instance.stages),workers=len(instance.workers),robots=len(instance.robots),
                           candidates=len(instance.alternatives),greedy_Cmax=runs[0]['Cmax'],sampled_Cmax=[r['Cmax'] for r in runs[1:]],
                           shortest_candidate_fraction=runs[0]['shortest_candidate_fraction'],valid=all(r['valid'] and r['complete'] for r in runs))
    # Autonomous continuation AFTER the identical C-stage P=[0,4) commitment.
    wait_runs=[]
    for j in range(samples+1):
        env=VariableStationEnv(wait_instance());policy=load_policy(checkpoint,env)
        env.step(env.action_for_stage('P'))
        local,_,mask=env.observe()
        with torch.no_grad():
            pass_probability=float(policy.distribution(torch.tensor(local)[None],torch.tensor(mask)[None]).probs[0,0])
        r=execution(env,policy,sample=j>0,reset=False)
        r['first_pass_probability']=pass_probability
        r['autonomous_14_path']=r['Cmax']==14
        wait_runs.append(r)
    write_json(Path(folder)/'wait_fixed_prefix.json',wait_runs)
    assert checkpoint_sha256(checkpoint)==before
    return dict(instances=results,wait_greedy_Cmax=wait_runs[0]['Cmax'],wait_greedy_14=wait_runs[0]['autonomous_14_path'],
                wait_sampled_Cmax=[r['Cmax'] for r in wait_runs[1:]],wait_sampled_14=sum(r['autonomous_14_path'] for r in wait_runs[1:]),checkpoint_sha256=before)


def run_training(config,output):
    for key in ('episodes','episodes_per_update','hidden_dim'):
        if type(config[key]) is not int or config[key]<=0:raise ValueError('Positive counts required')
    train,test=instances();output=Path(output)
    for name,instance in (train|test).items():save_instance(instance,output/'instances'/(name+'.json'))
    save_instance(wait_instance(),output/'instances/wait_fixed_prefix.json')
    write_json(output/'config.json',config)
    write_json(output/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device='cpu'))
    results=[]
    for seed in config['seeds']:
        folder=output/f'seed_{seed}';result=train_seed(config,train,seed,folder)
        result['evaluations']={name:evaluate_checkpoint(folder/f'{name}_policy.json',train|test,folder/'inference'/name,seed=20261230+config['seeds'].index(seed),samples=config.get('eval_samples',3)) for name in ('initial','final','best')}
        write_json(folder/'summary.json',result);results.append(result)
    result=dict(results=results,total_episodes=sum(r['episodes'] for r in results),training_instances=list(train),held_out_instances=list(test))
    write_json(output/'summary.json',result)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axs=plt.subplots(2,len(results),figsize=(12,6),squeeze=False)
    for col,r in enumerate(results):
        folder=output/f'seed_{r["seed"]}'
        updates=json.loads((folder/'updates.json').read_text(encoding='utf-8'));probes=json.loads((folder/'choice_probes.json').read_text(encoding='utf-8'))
        for name in train:axs[0,col].plot([u['episode'] for u in updates],[u['greedy_Cmax'][name] for u in updates],label=name)
        axs[0,col].set(title=str(r['seed']),ylabel='Actual greedy Cmax');axs[0,col].legend(fontsize=7)
        axs[1,col].plot([p['episode'] for p in probes],[p['A_fast_conditional_probability'] for p in probes])
        axs[1,col].set(xlabel='Mixed training episode',ylabel='P(A_fast | A selected)',ylim=(0,1))
    fig.tight_layout();fig.savefig(output/'learning_curve.svg');fig.savefig(output/'learning_curve.png',dpi=140);plt.close(fig)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/l2_small.json');p.add_argument('--output',default='reports/P4_C03_L2/lower')
    a=p.parse_args();r=run_training(json.loads(Path(a.config).read_text(encoding='utf-8')),a.output)
    print(json.dumps({k:v for k,v in r.items() if k!='results'}))
    print(json.dumps([{k:v for k,v in r.items() if k!='evaluations'} for r in r['results']]))


if __name__=='__main__':main()
