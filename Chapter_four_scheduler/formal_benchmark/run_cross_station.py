"""RP4 lower-only training, unchanged RP3 budget and validation selection."""
import argparse
from collections import Counter
import time
import numpy as np
import torch
from lower.cross_station import CrossStationEnv,CrossMAPPO,CrossMemory,VERSION
from lower.cross_station_io import parameters,save_policy,load_policy
from lower.train import run_episode
from lower.quality import QualityStationEnv
from lower.quality_io import load_policy as old_load
from upper.io import seed_everything
from .aligned_counts import COUNTS,install,phase,snapshot
from .run_aligned_training import compact_update
from .run_unified_evaluation import parameters_hash
from .common import execute_assignment,export_feedback
from .unified import read,write,append,sha256,check_result
from .cross_data import ROOT,OUT,RP3,SEEDS,BASE,prepare,local_bank,dataset,assignment


def fixed_system(instance,policy,a,*,cross=True):
    def run(p):
        env=(CrossStationEnv if cross else QualityStationEnv)(p)
        result=run_episode(env,policy,sample=False)
        return dict(_env=env.event_env,decisions=result['decisions'],reward=result['reward'])
    result=export_feedback(execute_assignment(instance,a,run));check_result(instance,result);return result


def validation(policy,bank,path,point):
    values=[]
    with phase('validation'):
        for name,i in bank.items():
            r=fixed_system(i,policy,assignment(i,'round_robin'));values.append(r['Cmax'])
            append(path,dict(point=point,instance=name,result=r))
    return float(np.mean(values))


def parameter_counts(policy):
    return {part:sum(p.numel() for p in getattr(policy,part).parameters()) for part in ('actor','critic')}


def freeze():
    data=prepare();path=OUT/'protocol.json'
    sources=['lower/cross_station.py','lower/cross_station_io.py','formal_benchmark/cross_data.py',
             'formal_benchmark/run_cross_station.py']
    source_sha={p:sha256(ROOT/p) for p in sources}
    if path.exists():
        cfg=read(path)
        if cfg['source_sha']!=source_sha or cfg['data_manifest_sha']!=sha256(OUT/'data_manifest.json'):raise ValueError('Frozen implementation/protocol changed')
        return cfg
    old=read(RP3/'protocol.json')
    cfg=dict(base_commit=BASE,feature_version=VERSION,seeds=SEEDS,
             lower_event_budget=old['lower_event_budget'],lower_validate_every=old['lower_validate_every'],
             lower_update_event_interval=old['lower_update_event_interval'],lower_ppo=old['lower_ppo'],
             initialization='fresh random, identical seed values; no old weights or pilot initialization',
             selection='raw mean global Cmax on exact6 RP3 validation originals, round_robin; strict improvement, earliest ties inclinitial',
             diagnostics='same3 frozen allocations, all9 new tests x3seeds; best main, initial/final diagnostic only',
             old_models='RP3 proposed lower/best.json and d3qn lower/best.pt, all3seeds; never retrain or select on RP4',
             source_sha=source_sha,data_manifest_sha=sha256(OUT/'data_manifest.json'),
             budget='6000 physical START/WAIT, complete episode overshoot, cyclic identical58 bank, update200, validate1000',
             no_upper_training=True,no_test_tuning=True)
    write(path,cfg);return cfg


def logprob_error(agent,memory):
    padded=memory.padded();errors=[]
    with torch.no_grad():
        for at in range(0,len(padded.rewards),64):
            obs=torch.stack(padded.observations[at:at+64]);mask=torch.stack(padded.masks[at:at+64])
            actions=torch.tensor(padded.action_indexes[at:at+64]);lp,_,_=agent.policy_old.evaluate(obs,mask,actions)
            errors.extend((lp-torch.tensor(padded.logprobs[at:at+64])).abs().tolist())
    maximum=max(errors,default=0)
    if maximum>2e-5:raise ValueError('Saved log-prob does not match evaluate input')
    return maximum


def train(seed,pilot=False):
    cfg=freeze();seed_everything(seed);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    bank=local_bank();val=dataset('validation')
    if pilot:bank=dict(list(bank.items())[:2]);val=dataset('train');val=dict(list(val.items())[:2])
    dest=OUT/('pilot' if pilot else f'seed_{seed}')
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir(parents=True);started=time.perf_counter()
    agent=CrossMAPPO(parameters(),cfg['lower_ppo']);memory=CrossMemory();digests=[i.digest for i in bank.values()]
    save=lambda name:save_policy(dest/(name+'.json'),agent.policy,parameters(),digests)
    initial=parameters_hash(agent.policy);save('initial');save('best')
    best=validation(agent.policy,val,dest/'validation.jsonl.gz',0);best_point=0
    checkpoints=[dict(point=0,mean_Cmax=best,accepted=True)];ep=0;last_update=0;freq=Counter();updates=[]
    limit=120 if pilot else cfg['lower_event_budget'];next_val=limit if pilot else cfg['lower_validate_every']
    train_start=time.perf_counter()
    while COUNTS['train']['successful_event_steps']<limit:
        name=list(bank)[ep%len(bank)];i=bank[name];ep+=1;freq[name]+=1
        before=COUNTS['train']['successful_event_steps']
        with phase('train'):
            env=CrossStationEnv(i);result=run_episode(env,agent.policy_old,memory=memory,episode_id=ep)
        steps=COUNTS['train']['successful_event_steps']
        append(dest/'episodes.jsonl.gz',dict(episode=ep,instance=name,event_steps_before=before,event_steps_after=steps,
              native_decisions=result['decision_count'],result=result))
        final=steps>=limit;validate=steps>=next_val or final
        if steps-last_update>=cfg['lower_update_event_interval'] or validate:
            error=logprob_error(agent,memory);stats=agent.update(memory.padded());memory=CrossMemory();last_update=steps
            stats['old_logprob_max_error']=error
            append(dest/'updates_full.jsonl.gz',dict(point=steps,**stats));updates.append(dict(point=steps,**compact_update(stats)))
        if validate:
            score=validation(agent.policy,val,dest/'validation.jsonl.gz',steps);accepted=score<best
            if accepted:best=score;best_point=steps;save('best')
            checkpoints.append(dict(point=steps,mean_Cmax=score,accepted=accepted));next_val+=cfg['lower_validate_every']
            print('cross',seed,steps,'validation',score,'best',best,flush=True)
    save('final')
    audit=dict(initial_hash=initial,final_hash=parameters_hash(agent.policy),updated=initial!=parameters_hash(agent.policy),
               parameters=parameter_counts(agent.policy),successful_event_steps=COUNTS['train']['successful_event_steps'],
               episodes=ep,frequency=freq,bank_order=list(bank),best_point=best_point,best_validation=best,
               checkpoints=checkpoints,updates=updates,counters_train=snapshot('train'),counters_validation=snapshot('validation'),
               seconds=time.perf_counter()-train_start,wall_seconds=time.perf_counter()-started,
               initialization=cfg['initialization'],pilot=pilot)
    write(dest/'audit.json',audit)
    write(dest/'complete.json',dict(seed=seed,pilot=pilot,best_sha=sha256(dest/'best.json'),
             initial_sha=sha256(dest/'initial.json'),final_sha=sha256(dest/'final.json'),protocol_sha=sha256(OUT/'protocol.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--pilot',action='store_true')
    p.add_argument('--seed',type=int);p.add_argument('--evaluate',action='store_true');a=p.parse_args()
    if a.prepare:print(freeze()['feature_version'])
    elif a.seed is not None or a.pilot:
        install();train(7 if a.pilot else a.seed,a.pilot)
    elif a.evaluate:
        from .cross_evaluate import evaluate
        install();evaluate()
    else:
        freeze()
        for seed in SEEDS:
            COUNTS.clear();restore=install()
            try:train(seed)
            finally:restore()
        from .cross_evaluate import evaluate
        install();evaluate()
