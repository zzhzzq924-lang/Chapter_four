"""P4-C04-F0-RP3: fresh, common-domain training; no algorithm-core changes."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from model import load_instance
from upper.io import seed_everything
from upper.h2 import FeedbackEnv,FeedbackMemory,FeedbackPolicy,parameters as upper_parameters,save as save_upper,load as load_upper
from upper.ppo import PPO
from lower.quality import QualityMAPPO,QualityMemory,QualityStationEnv
from lower.quality_io import parameters as lower_parameters,save_policy,load_policy
from lower.train import run_episode
from formal_benchmark.algorithms.d3qn import Agent,run_lower,run_upper
from formal_benchmark.decoders.d3qn_env import LOWER_FEATURES,UPPER_EXTRA
from upper.env import FEATURE_NAMES
from formal_benchmark.common import execute_assignment,export_feedback
from formal_benchmark.unified import read,write,append,sha256,proposed_run,check_result,check_prefixes
from formal_benchmark.run_unified_evaluation import parameters_hash
from .aligned_data import ROOT,OUT,BASE,SEEDS,freeze_data,dataset,local_bank,assignment
from .aligned_counts import COUNTS,install,phase,snapshot

UPPER_CONFIG=dict(lr=.0003,betas=[.9,.999],gamma=1.,eps_clip=.2,K_epochs=4,A_coeff=1.,vf_coeff=.5,
                  entropy_coeff=.01,minibatch_size=64,advantage_mode='fixed_active_normalized')
LOWER_CONFIG=dict(lr=.0008,betas=[.9,.999],gamma=1.,eps_clip=.2,K_epochs=4,A_coeff=1.,vf_coeff=.5,
                  entropy_coeff=.005,minibatch_size=128,advantage_mode='fixed_active_normalized')
Q_CONFIG=dict(lr=.0003,hidden=64,buffer_size=1024,batch_size=32,target_update=100,n_step=3)


def get_config(pilot=False):
    if not pilot:return read(OUT/'protocol.json')
    return dict(lower_event_budget=120,lower_validate_every=120,lower_update_event_interval=120,
                upper_episodes=8,upper_validate_every=8,upper_update_episodes=4,lower_capacity=512,upper_capacity=3,
                lower_ppo=LOWER_CONFIG,upper_ppo=UPPER_CONFIG,d3qn=Q_CONFIG)


def ppo_upper_episode(instance,policy,lower,memory=None):
    env=FeedbackEnv(instance,lower_policy='mappo',lower_checkpoint=lower);obs,mask=env.reset();transitions=[]
    while not env.terminated:
        action,lp=policy.act(obs,mask,sample=memory is not None)
        nxt,nmask,reward,done,_=env.step(action)
        if memory is not None:memory.add(obs,mask,action,lp,reward,done)
        transitions.append(dict(observation=obs.tolist(),mask=mask.tolist(),action=action,reward=reward))
        obs,mask=nxt,nmask
    result=dict(**export_feedback(env.feedback),transitions=transitions,
                prefixes=[dict(assigned_orders=p['assigned_orders'],result=dict(Cmax=max(x['Cmax'] for x in p['factories'].values()),
                    schedule=p['schedule'],factory_runs=p['factories'])) for p in env.prefix_feedback])
    check_result(instance,result);check_prefixes(instance,result);return result


def local_run(kind,instance,agent,*,training=False,memory=None,episode=0,epsilon=0):
    if kind=='proposed':
        env=QualityStationEnv(instance)
        result=run_episode(env,agent.policy_old if training else agent.policy,sample=training,memory=memory,episode_id=episode)
        return result,env.event_env
    result=run_lower(instance,agent,train=training,epsilon=epsilon)
    env=result.pop('_env')
    result.update(Cmax=env.now,valid=True,complete=True,schedule=env.get_schedule().to_dict(),
                  events=[asdict(x) for x in env.get_trace()],occupations=[asdict(x) for x in env.get_resource_occupations()],
                  decision_count=len(result['decisions']))
    return result,env


def fixed_system(kind,instance,agent,a):
    def runner(p):
        r,e=local_run(kind,p,agent)
        return dict(_env=e,decisions=r['decisions'],reward=r['reward'])
    result=export_feedback(execute_assignment(instance,a,runner));check_result(instance,result);return result


def evaluate_lower(kind,agent,validation,path,point):
    rows=[]
    with phase('lower_validation'):
        for name,i in validation.items():
            result=fixed_system(kind,i,agent,assignment(i,'round_robin'))
            rows.append(result['Cmax']);append(path,dict(point=point,instance=name,result=result))
    return float(np.mean(rows))


def evaluate_upper(kind,agent,lower,validation,path,point):
    rows=[]
    with phase('upper_validation'):
        for name,i in validation.items():
            result=ppo_upper_episode(i,agent.policy,lower) if kind=='proposed' else run_upper(i,agent,lower)
            check_result(i,result);check_prefixes(i,result)
            rows.append(result['Cmax']);append(path,dict(point=point,instance=name,result=result))
    return float(np.mean(rows))


def compact_update(value):
    # Scalar diagnostics remain in budget JSON; full arrays are separately logged.
    return {k:v for k,v in value.items() if k not in ('return_values','fixed_advantages')}


def train(kind,seed,pilot=False):
    config=get_config(pilot);data=freeze_data();seed_everything(seed);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    bank=local_bank();training=dataset('train');validation=dataset('validation')
    if pilot:
        bank=dict(list(bank.items())[:2]);training=dict(list(training.items())[:2]);validation=training
    dest=OUT/(f'pilot_{kind}' if pilot else f'{kind}_seed_{seed}')
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir(parents=True);start=time.perf_counter();suffix='.json' if kind=='proposed' else '.pt'
    lower_dir=dest/'lower';upper_dir=dest/'upper';lower_dir.mkdir();upper_dir.mkdir()
    if kind=='proposed':
        agent=QualityMAPPO(lower_parameters(),config['lower_ppo']);memory=QualityMemory()
        save=lambda p:save_policy(p,agent.policy,lower_parameters(),[i.digest for i in bank.values()])
        fingerprint=lambda:parameters_hash(agent.policy)
    else:
        agent=Agent(len(LOWER_FEATURES),config['lower_capacity'],**config['d3qn']);memory=None
        save=agent.save;fingerprint=agent.fingerprint
    initial_hash=fingerprint();save(lower_dir/('initial'+suffix));save(lower_dir/('best'+suffix))
    best=evaluate_lower(kind,agent,validation,lower_dir/'validation.jsonl.gz',0);best_point=0
    checkpoints=[dict(point=0,mean_Cmax=best,accepted=True)];updates=[];ep=0;last_update=0;next_val=config['lower_validate_every'];freq=Counter()
    stage_start=time.perf_counter()
    while COUNTS['lower_train']['successful_event_steps']<config['lower_event_budget']:
        name=list(bank)[ep%len(bank)];instance=bank[name];ep+=1;freq[name]+=1
        before=COUNTS['lower_train']['successful_event_steps']
        epsilon=max(.08,1-.92*before/max(1,.8*config['lower_event_budget']))
        with phase('lower_train'):
            result,_=local_run(kind,instance,agent,training=True,memory=memory,episode=ep,epsilon=epsilon)
        steps=COUNTS['lower_train']['successful_event_steps']
        append(lower_dir/'episodes.jsonl.gz',dict(episode=ep,instance=name,event_steps_before=before,event_steps_after=steps,
                native_decisions=result['decision_count'],epsilon=epsilon if kind=='d3qn' else None,result=result))
        final=steps>=config['lower_event_budget'];validate=steps>=next_val or final
        if kind=='proposed' and (steps-last_update>=config['lower_update_event_interval'] or validate):
            stats=agent.update(memory.padded());memory=QualityMemory();last_update=steps
            append(lower_dir/'updates_full.jsonl.gz',dict(point=steps,**stats));updates.append(dict(point=steps,**compact_update(stats)))
        if validate:
            score=evaluate_lower(kind,agent,validation,lower_dir/'validation.jsonl.gz',steps);accepted=score<best
            if accepted:best=score;best_point=steps;save(lower_dir/('best'+suffix))
            checkpoints.append(dict(point=steps,mean_Cmax=score,accepted=accepted));next_val+=config['lower_validate_every']
            print(kind,seed,'lower',steps,'val',score,'best',best,flush=True)
            write(dest/'progress.json',dict(stage='lower',event_steps=steps,episodes=ep))
    save(lower_dir/('final'+suffix));lower_elapsed=time.perf_counter()-stage_start
    if kind=='d3qn':updates=agent.updates
    write(lower_dir/'audit.json',dict(initial_hash=initial_hash,final_hash=fingerprint(),updated=initial_hash!=fingerprint(),
          successful_event_steps=COUNTS['lower_train']['successful_event_steps'],episodes=ep,frequency=freq,
          best_point=best_point,best_validation=best,checkpoints=checkpoints,updates=updates,seconds=lower_elapsed,
          counters_train=snapshot('lower_train'),counters_validation=snapshot('lower_validation'),
          lower_bank_order=list(bank),initialization='fresh random; no historical or pilot weights'))
    del agent,memory
    seed_everything(seed+1000)
    lower_path=lower_dir/('best'+suffix);lower_sha=sha256(lower_path)
    if kind=='proposed':
        frozen_lower=lower_path;upper=PPO(upper_parameters(),config['upper_ppo'],policy_class=FeedbackPolicy);memory=FeedbackMemory()
        save=lambda p:save_upper(p,upper.policy);fingerprint=lambda:parameters_hash(upper.policy)
    else:
        frozen_lower=Agent.load(lower_path);frozen_network=frozen_lower.fingerprint()
        upper=Agent(len(FEATURE_NAMES)+len(UPPER_EXTRA),config['upper_capacity'],**config['d3qn']);memory=None
        save=upper.save;fingerprint=upper.fingerprint
    initial_hash=fingerprint();save(upper_dir/('initial'+suffix));save(upper_dir/('best'+suffix))
    best=evaluate_upper(kind,upper,frozen_lower,validation,upper_dir/'validation.jsonl.gz',0);best_ep=0
    checkpoints=[dict(point=0,mean_Cmax=best,accepted=True)];updates=[];freq=Counter();stage_start=time.perf_counter()
    for ep in range(1,config['upper_episodes']+1):
        name=list(training)[(ep-1)%len(training)];i=training[name];freq[name]+=1
        epsilon=max(.08,1-.92*(ep-1)/max(1,.8*config['upper_episodes']))
        with phase('upper_train'):
            if kind=='proposed':result=ppo_upper_episode(i,upper.policy_old,lower_path,memory)
            else:result=run_upper(i,upper,frozen_lower,train=True,epsilon=epsilon)
        check_result(i,result);check_prefixes(i,result)
        append(upper_dir/'episodes.jsonl.gz',dict(episode=ep,instance=name,epsilon=epsilon if kind=='d3qn' else None,result=result))
        if kind=='proposed' and (ep%config['upper_update_episodes']==0 or ep==config['upper_episodes']):
            stats=upper.update(memory.padded());memory=FeedbackMemory()
            append(upper_dir/'updates_full.jsonl.gz',dict(episode=ep,**stats));updates.append(dict(episode=ep,**compact_update(stats)))
        if ep%config['upper_validate_every']==0 or ep==config['upper_episodes']:
            score=evaluate_upper(kind,upper,frozen_lower,validation,upper_dir/'validation.jsonl.gz',ep);accepted=score<best
            if accepted:best=score;best_ep=ep;save(upper_dir/('best'+suffix))
            checkpoints.append(dict(point=ep,mean_Cmax=score,accepted=accepted))
            print(kind,seed,'upper',ep,'val',score,'best',best,flush=True)
            write(dest/'progress.json',dict(stage='upper',episodes=ep))
        if sha256(lower_path)!=lower_sha:raise ValueError('Frozen lower checkpoint changed')
    save(upper_dir/('final'+suffix))
    if kind=='d3qn':
        if frozen_lower.fingerprint()!=frozen_network:raise ValueError('Frozen D3QN lower parameters changed')
        updates=upper.updates
    write(upper_dir/'audit.json',dict(initial_hash=initial_hash,final_hash=fingerprint(),updated=initial_hash!=fingerprint(),
          episodes=config['upper_episodes'],frequency=freq,best_episode=best_ep,best_validation=best,checkpoints=checkpoints,
          updates=updates,seconds=time.perf_counter()-stage_start,counters_train=snapshot('upper_train'),
          counters_validation=snapshot('upper_validation'),lower_sha_before=lower_sha,lower_sha_after=sha256(lower_path),
          initialization='fresh random with seed+1000; trained lower frozen'))
    write(dest/'complete.json',dict(algorithm=kind,seed=seed,pilot=pilot,wall_seconds=time.perf_counter()-start,
          lower_best_sha=sha256(lower_path),upper_best_sha=sha256(upper_dir/('best'+suffix)),
          counters={k:dict(v) for k,v in COUNTS.items()},protocol_sha=None if pilot else sha256(OUT/'protocol.json')))


def pilot():
    freeze_data()
    for kind in ('proposed','d3qn'):
        COUNTS.clear();restore=install()
        try:train(kind,7,pilot=True)
        finally:restore()


def freeze_protocol():
    data=freeze_data();path=OUT/'protocol.json'
    if path.exists():return read(path)
    pilots={k:read(OUT/f'pilot_{k}/complete.json') for k in ('proposed','d3qn')}
    if not all(read(OUT/f'pilot_{k}/{layer}/audit.json')['updated'] for k in pilots for layer in ('lower','upper')):
        raise ValueError('Pilot must really update all four networks')
    cfg=dict(version='p4-c04-f0-rp3-aligned-1',base_commit=BASE,seeds=SEEDS,lower_event_budget=6000,
             lower_validate_every=1000,lower_update_event_interval=200,upper_episodes=240,upper_validate_every=48,
             upper_update_episodes=12,lower_capacity=256,upper_capacity=3,lower_ppo=LOWER_CONFIG,upper_ppo=UPPER_CONFIG,d3qn=Q_CONFIG,
             initialization='all fresh random; lower seed, upper seed+1000; pilot and historical weights never loaded',
             primary_budget='successful EventEnv START/WAIT, complete local episodes; at most one episode overshoot; raw station choices also recorded',
             lower_sampling='same frozen local bank, same cyclic order, stop only after common physical-event budget',
             selection='same six validation originals, raw mean global Cmax; lower uses same round-robin assignments, upper uses own frozen lower; strict minimum earliest tie including initial',
             upper_sampling='same12 raw instances cyclically, each20 episodes',
             evaluation='test execution blocked until all six complete.json audits and checkpoint hashes verified',
             diagnostic='round_robin, seeded_uniform, actual PPO and actual D3QN assignments; both trained lowers on every assignment, no score substitution',
             DE='historical only; no new search or mixed DE column',pilot_timing={k:v['wall_seconds'] for k,v in pilots.items()},
             budget_reason='small CPU pilots verified runtime and gradient updates; fixed6000 physical steps and240 upper episodes, one run, no extension based on validation/test performance; static candidate maximum228 fits256 (pilot used conservative512), network parameters unchanged',
             data_manifest_sha=sha256(OUT/'data_manifest.json'))
    write(path,cfg);return cfg


def claimed_train(kind,seed):
    """Idempotent process coordination; never restart/overwrite a live seed job."""
    folder=OUT/f'{kind}_seed_{seed}'
    if folder.exists():
        start=time.perf_counter()
        while not (folder/'complete.json').exists():
            if (folder/'failure.json').exists():raise RuntimeError('Existing seed job failed; retain its records')
            if time.perf_counter()-start>3600:raise TimeoutError('Existing seed job did not complete; no automatic restart')
            time.sleep(2)
        done=read(folder/'complete.json');suffix='.json' if kind=='proposed' else '.pt'
        if done['protocol_sha']!=sha256(OUT/'protocol.json') or any(
                sha256(folder/layer/('best'+suffix))!=done[layer+'_best_sha'] for layer in ('lower','upper')):
            raise ValueError('Existing seed receipt changed')
        print('verified existing complete job',kind,seed,flush=True);return
    try:train(kind,seed)
    except Exception as error:
        write(folder/'failure.json',dict(error=repr(error),no_automatic_retry=True));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--freeze',action='store_true')
    p.add_argument('--algorithm',choices=['proposed','d3qn']);p.add_argument('--seed',type=int);p.add_argument('--evaluate',action='store_true');a=p.parse_args()
    if a.pilot:pilot()
    elif a.freeze:freeze_protocol()
    elif a.algorithm:
        install();claimed_train(a.algorithm,a.seed)
    elif a.evaluate:
        from .aligned_evaluate import evaluate
        install();evaluate()
    else:
        pilot();freeze_protocol()
        for kind in ('proposed','d3qn'):
            for seed in SEEDS:
                COUNTS.clear();restore=install()
                try:train(kind,seed)
                finally:restore()
        from .aligned_evaluate import evaluate
        install();evaluate()
