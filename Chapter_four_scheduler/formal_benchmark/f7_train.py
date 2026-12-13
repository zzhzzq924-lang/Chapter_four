"""Budget-preserving F7 lower/BC/upper training and safe update-boundary resume."""
import copy,gzip,json,random,shutil,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from upper.io import seed_everything
from upper.f7_gae import F7Memory
from .f7_data import OUT,bank,prepare,write,freeze_protocol,source_lower
from .f7_runtime import (initialize,load_agent,save_agent,tensor_hash,rng_state,restore_rng,preserve_rng,
                        local_rollout,FactoryCache,upper_rollout)
from .common import execute_assignment,export_feedback
from .unified import sha256

def gzwrite(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'wt',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)

def checkpoint(a,d,layer,point,values,kind='periodic'):
    save_agent(a,d/f'{kind}_{point:06d}.pt',layer,point=point,validation_mean=float(np.mean(values)))

def recovery(a,path,state):
    if state.get('buffer_size',0):raise ValueError('Recovery only at empty-buffer update boundary')
    obj=dict(state=state,policy=a.policy.state_dict(),policy_old=a.policy_old.state_dict(),optimizer=a.optimizer.state_dict(),
             rng=rng_state(),protocol_sha=sha256(OUT/'protocol.json'))
    tmp=path.with_suffix('.part');torch.save(obj,tmp);tmp.replace(path)

def resume(a,path):
    raw=torch.load(path,map_location='cpu',weights_only=False)
    if raw['protocol_sha']!=sha256(OUT/'protocol.json'):raise ValueError('Resume protocol mismatch')
    a.policy.load_state_dict(raw['policy']);a.policy_old.load_state_dict(raw['policy_old']);a.optimizer.load_state_dict(raw['optimizer'])
    restore_rng(raw['rng']);return raw['state']

def validate_lower(a,point,d):
    rows=[];parents=bank('validation');manifest=prepare();start=time.perf_counter()
    with preserve_rng():
        for key,inst in parents.items():
            refs=[r for r in manifest['validation_local'] if r['parent']==key]
            from model import FactoryAssignment
            ass=FactoryAssignment(tuple(tuple(x) for x in refs[0]['assignment']))
            result=export_feedback(execute_assignment(inst,ass,lambda p:local_rollout(a,p)))
            rows.append(dict(instance=key,**result))
    gzwrite(d/'validation'/f'{point:06d}.json.gz',rows)
    return dict(point=point,mean=float(np.mean([r['Cmax'] for r in rows])),scores=[r['Cmax'] for r in rows],seconds=time.perf_counter()-start)

def train_lower(seed,budget=18000):
    d=OUT/'lower'/str(seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists():return json.loads((d/'complete.json').read_text(encoding='utf8'))
    seed_everything(seed);a,initialization=initialize('lower',seed)
    keys=list(bank('local_train'));pool=bank('local_train');rng=random.Random(seed+7100)
    state=dict(seed=seed,point=0,episode=0,order=[],cursor=0,cycle=0,coverage={},logs=[],updates=[],validation=[],
               best_score=float('inf'),best_point=0,next_update=200,next_validation=1500,seconds=0.,buffer_size=0,
               initialization=initialization,order_rng=rng.getstate())
    if (d/'resume.pt').exists():state=resume(a,d/'resume.pt');rng.setstate(state['order_rng'])
    else:
        save_agent(a,d/'initial.pt','lower',point=0)
        val=validate_lower(a,0,d);state['validation'].append(val);state['best_score']=val['mean']
        save_agent(a,d/'best.pt','lower',point=0);recovery(a,d/'resume.pt',state)
    memory=F7Memory();start=time.perf_counter()
    while state['point']<budget or len(state['coverage'])<len(keys):
        if state['cursor']==len(state['order']):
            state['order']=keys.copy();rng.shuffle(state['order']);state['cursor']=0;state['cycle']+=1
        key=state['order'][state['cursor']];state['cursor']+=1;state['episode']+=1
        result=local_rollout(a,pool[key],True,memory,state['episode']);cnt=result['counts'];state['point']+=cnt['physical']
        state['coverage'][key]=state['coverage'].get(key,0)+1
        log=dict(episode=state['episode'],instance=key,point=state['point'],Cmax=result['_env'].now,counts=cnt,reward_audit=result['reward_audit'])
        state['logs'].append(log)
        gzwrite(d/'episodes'/f'{state["episode"]:06d}.json.gz',dict(**log,schedule=result['_env'].get_schedule().to_dict(),decisions=result['decisions']))
        final=state['point']>=budget and len(state['coverage'])==len(keys)
        validation_due=state['point']>=state['next_validation'] or final
        if state['point']>=state['next_update'] or validation_due or final:
            update=a.update(memory);state['updates'].append(dict(point=state['point'],**update));memory=F7Memory()
            state['next_update']=(state['point']//200+1)*200
            if validation_due:
                val=validate_lower(a,state['point'],d);state['validation'].append(val)
                checkpoint(a,d,'lower',state['point'],val['scores'])
                if val['mean']<state['best_score']:
                    state['best_score']=val['mean'];state['best_point']=state['point'];save_agent(a,d/'best.pt','lower',point=state['point'])
                state['next_validation']=(state['point']//1500+1)*1500
                print('LOWER',seed,'point',state['point'],'coverage',len(state['coverage']),'val',val['mean'],flush=True)
            state['order_rng']=rng.getstate();state['seconds']+=time.perf_counter()-start;start=time.perf_counter()
            recovery(a,d/'resume.pt',state)
            write(d/'progress.json',dict(point=state['point'],coverage=len(state['coverage']),updates=len(state['updates']),episodes=state['episode']))
    save_agent(a,d/'final.pt','lower',point=state['point']);state['seconds']+=time.perf_counter()-start
    state.update(best_sha=sha256(d/'best.pt'),final_sha=sha256(d/'final.pt'),actual_physical=state['point'],updates_count=len(state['updates']))
    write(d/'complete.json',state);return state

def validate_upper(a,lo,lower_sha,cache,point,d,tag):
    rows=[];start=time.perf_counter()
    with preserve_rng():
        for key,inst in bank('validation').items():rows.append(dict(instance=key,**upper_rollout(a,lo,inst,lower_sha,cache=cache)))
    gzwrite(d/'validation'/f'{tag}_{point:06d}.json.gz',rows)
    return dict(point=point,mean=float(np.mean([r['Cmax'] for r in rows])),scores=[r['Cmax'] for r in rows],seconds=time.perf_counter()-start)

def pretrain_upper(seed):
    d=OUT/'upper'/str(seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'pretrain_complete.json').exists():return json.loads((d/'pretrain_complete.json').read_text(encoding='utf8'))
    lp=OUT/'lower'/str(seed)/'best.pt';lower_sha=sha256(lp);lo=load_agent(lp,'lower');before=tensor_hash(lo.policy)
    seed_everything(seed);a,init=initialize('upper',seed);cache=FactoryCache(lo,lower_sha)
    save_agent(a,d/'initial.pt','upper',point=0,lower_sha=lower_sha)
    initial=validate_upper(a,lo,lower_sha,cache,0,d,'bc');best=initial['mean'];best_point=0
    save_agent(a,d/'pretrain_best.pt','upper',point=0,lower_sha=lower_sha)
    expert_path=d/'expert.json.gz';start=time.perf_counter()
    if expert_path.exists():
        with gzip.open(expert_path,'rt',encoding='utf8') as f:experts=json.load(f)
    else:
        experts=[]
        for key,inst in bank('train').items():experts.append(dict(instance=key,**upper_rollout(a,lo,inst,lower_sha,cache=cache,expert=True)))
        gzwrite(expert_path,experts)
    if len(experts)!=60 or any(r['lower_sha']!=lower_sha for r in experts):raise ValueError('Expert dataset mismatch')
    examples=[row for r in experts for row in r['expert_rows']]
    obs=torch.tensor([r['obs'] for r in examples],dtype=torch.float32);mask=torch.tensor([r['mask'] for r in examples],dtype=torch.bool)
    actions=torch.tensor([r['action'] for r in examples]);target=torch.tensor([r['target'] for r in examples],dtype=torch.float32)
    optimizer=torch.optim.Adam(a.policy.parameters(),lr=.0003);logs=[];validation=[initial];first_epoch=1
    bc_resume=d/'bc_resume.pt'
    if bc_resume.exists():
        raw=torch.load(bc_resume,map_location='cpu',weights_only=False)
        if raw['lower_sha']!=lower_sha or raw['expert_sha']!=sha256(expert_path) or raw['protocol_sha']!=sha256(OUT/'protocol.json'):raise ValueError('BC resume mismatch')
        a.policy.load_state_dict(raw['weights']);optimizer.load_state_dict(raw['optimizer']);restore_rng(raw['rng'])
        logs=raw['logs'];validation=raw['validation'];best=raw['best'];best_point=raw['best_point'];first_epoch=raw['epoch']+1
    for epoch in range(first_epoch,11):
        order=torch.randperm(len(examples));batches=[]
        for offset in range(0,len(order),64):
            ix=order[offset:offset+64];valid=mask[ix].sum(1)>1
            lpv,value,_=a.policy.evaluate(obs[ix],mask[ix],actions[ix]);actor=-lpv[valid].mean() if valid.any() else lpv.sum()*0
            critic=torch.nn.functional.mse_loss(value,target[ix]);loss=actor+.5*critic
            optimizer.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(a.policy.parameters(),.5);optimizer.step()
            with torch.no_grad():pred=a.policy.distribution(obs[ix],mask[ix]).probs.argmax(1)
            batches.append(dict(actor_loss=float(actor.detach()),critic_loss=float(critic.detach()),grad_norm=float(grad),accuracy=float((pred[valid]==actions[ix][valid]).float().mean()) if valid.any() else 1.))
        a.policy_old.load_state_dict(a.policy.state_dict());logs.append(dict(epoch=epoch,**{k:float(np.mean([r[k] for r in batches])) for k in batches[0]}))
        save_agent(a,d/f'bc_epoch_{epoch:02d}.pt','upper',point=epoch,lower_sha=lower_sha)
        if epoch in (5,10):
            val=validate_upper(a,lo,lower_sha,cache,epoch,d,'bc');validation.append(val)
            if val['mean']<best:best=val['mean'];best_point=epoch;save_agent(a,d/'pretrain_best.pt','upper',point=epoch,lower_sha=lower_sha)
            print('BC',seed,epoch,val['mean'],flush=True)
        torch.save(dict(weights=a.policy.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(),epoch=epoch,logs=logs,validation=validation,best=best,best_point=best_point,
                        lower_sha=lower_sha,expert_sha=sha256(expert_path),protocol_sha=sha256(OUT/'protocol.json')),bc_resume)
    if tensor_hash(lo.policy)!=before or sha256(lp)!=lower_sha:raise ValueError('Frozen lower changed during BC')
    data=dict(seed=seed,initialization=init,epochs=10,examples=len(examples),active_examples=int((mask.sum(1)>1).sum()),coverage=60,logs=logs,validation=validation,
              best_score=best,best_epoch=best_point,seconds=time.perf_counter()-start,lower_sha=lower_sha,lower_tensor_before=before,lower_tensor_after=tensor_hash(lo.policy))
    write(d/'expert_manifest.json',dict(path=expert_path.name,sha256=sha256(expert_path),parents=60,examples=len(examples),lower_sha=lower_sha,source='ECF using this seed frozen F7 MAPPO; training parents only'))
    write(d/'pretrain_complete.json',data);return data

def train_upper(seed):
    d=OUT/'upper'/str(seed)
    if (d/'complete.json').exists():return json.loads((d/'complete.json').read_text(encoding='utf8'))
    pretrain_upper(seed);lp=OUT/'lower'/str(seed)/'best.pt';lower_sha=sha256(lp);lo=load_agent(lp,'lower');lower_tensor=tensor_hash(lo.policy)
    seed_everything(seed);a=load_agent(d/'pretrain_best.pt','upper');cache=FactoryCache(lo,lower_sha);pool=bank('train');keys=list(pool)
    rng=random.Random(seed+7200);state=dict(seed=seed,episode=0,order=[],cursor=0,coverage={},logs=[],updates=[],validation=[],best_score=float('inf'),best_point=0,seconds=0.,buffer_size=0,order_rng=rng.getstate())
    if (d/'rl_resume.pt').exists():state=resume(a,d/'rl_resume.pt');rng.setstate(state['order_rng'])
    else:
        save_agent(a,d/'rl_initial.pt','upper',point=0,lower_sha=lower_sha)
        val=validate_upper(a,lo,lower_sha,cache,0,d,'rl');state['validation'].append(val);state['best_score']=val['mean'];save_agent(a,d/'rl_best.pt','upper',point=0,lower_sha=lower_sha)
        recovery(a,d/'rl_resume.pt',state)
    memory=F7Memory();start=time.perf_counter()
    while state['episode']<600:
        if state['cursor']==len(state['order']):state['order']=keys.copy();rng.shuffle(state['order']);state['cursor']=0
        key=state['order'][state['cursor']];state['cursor']+=1;state['episode']+=1
        result=upper_rollout(a,lo,pool[key],lower_sha,True,memory,state['episode'],cache)
        state['coverage'][key]=state['coverage'].get(key,0)+1
        state['logs'].append(dict(episode=state['episode'],instance=key,Cmax=result['Cmax'],reward_audit=result['reward_audit'],cache_hits=cache.hits,trial_executions=cache.executions))
        gzwrite(d/'episodes'/f'{state["episode"]:06d}.json.gz',dict(instance=key,episode=state['episode'],**result))
        if state['episode']%12==0:
            update=a.update(memory);state['updates'].append(dict(episode=state['episode'],**update));memory=F7Memory()
            if state['episode']%60==0:
                val=validate_upper(a,lo,lower_sha,cache,state['episode'],d,'rl');state['validation'].append(val)
                checkpoint(a,d,'upper',state['episode'],val['scores'])
                if val['mean']<state['best_score']:state['best_score']=val['mean'];state['best_point']=state['episode'];save_agent(a,d/'rl_best.pt','upper',point=state['episode'],lower_sha=lower_sha)
                print('UPPER',seed,state['episode'],val['mean'],flush=True)
            state['order_rng']=rng.getstate();state['seconds']+=time.perf_counter()-start;start=time.perf_counter();recovery(a,d/'rl_resume.pt',state)
            write(d/'progress.json',dict(episode=state['episode'],coverage=len(state['coverage']),updates=len(state['updates'])))
    save_agent(a,d/'final.pt','upper',point=600,lower_sha=lower_sha)
    if tensor_hash(lo.policy)!=lower_tensor or sha256(lp)!=lower_sha:raise ValueError('Lower changed in upper RL')
    if set(state['coverage'].values())!={10} or len(state['coverage'])!=60:raise ValueError('600 episodes did not cover 60 parents ten times')
    state.update(lower_sha=lower_sha,lower_tensor_before=lower_tensor,lower_tensor_after=tensor_hash(lo.policy),cache_hits=cache.hits,trial_executions=cache.executions,best_sha=sha256(d/'rl_best.pt'))
    write(d/'complete.json',state);return state
