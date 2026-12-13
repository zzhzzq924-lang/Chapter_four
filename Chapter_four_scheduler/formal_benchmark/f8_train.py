"""F8 training: F7 on-policy loop semantics, independent data and checkpoints."""
from pathlib import Path
import json, random, time, shutil
import numpy as np
import torch
from upper.io import seed_everything
from upper.f7_gae import F7Memory
from .f7_data import config as f7_config, write
from .f7_runtime import (initialize, load_agent, save_agent, tensor_hash,
    local_rollout, upper_rollout, FactoryCache, rng_state, restore_rng, preserve_rng)
from .f7_train import gzwrite
from .unified import sha256
from .f8_config import LOWER_LEARNING_RATE
from .f8_critic_pretrain import actor_hash, atomic_save, rebuild_joint_optimizer

def lower_train_config():
    return dict(f7_config("lower"),lr=LOWER_LEARNING_RATE)

def _best_file(d,point):
    return d/f"selected_{point:06d}.pt"

def _select(a,d,layer,state,point,score,**meta):
    if score < state["best_score"]:
        path=_best_file(d,point)
        save_agent(a,path,layer,point=point,validation_mean=score,**meta)
        state.update(best_score=score,best_point=point,best_sha=sha256(path))

def _verify_selected(d,state):
    path=_best_file(d,state["best_point"])
    if sha256(path)!=state["best_sha"]:raise ValueError("Best checkpoint changed")
    return path

def _publish_best(d,state,name):
    source=_verify_selected(d,state)
    dest=d/name;tmp=dest.with_suffix(".part")
    shutil.copyfile(source,tmp);tmp.replace(dest)
    return sha256(dest)

def _save_resume(agent,path,state,protocol_sha,stage):
    atomic_save(dict(format="f8-resume-v2",stage=stage,state=state,
        policy=agent.policy.state_dict(),policy_old=agent.policy_old.state_dict(),
        optimizer=agent.optimizer.state_dict(),rng=rng_state(),
        protocol_sha=protocol_sha),path)

def _restore_resume(agent,path,protocol_sha,stage):
    raw=torch.load(path,map_location="cpu",weights_only=False)
    if raw.get("format")!="f8-resume-v2" or raw.get("protocol_sha")!=protocol_sha or raw.get("stage")!=stage:
        raise ValueError("F8 resume protocol/stage mismatch")
    agent.policy.load_state_dict(raw["policy"]);agent.policy_old.load_state_dict(raw["policy_old"])
    agent.optimizer.load_state_dict(raw["optimizer"]);restore_rng(raw["rng"])
    _verify_selected(Path(path).parent,raw["state"])
    return raw["state"]

def _read_complete(d,name,best_name,protocol_sha):
    path=d/name
    if not path.exists():return None
    state=json.loads(path.read_text(encoding="utf8"))
    if state["protocol_sha"]!=protocol_sha or sha256(d/best_name)!=state["best_sha"]:
        raise ValueError("Completed phase protocol/selected weight mismatch")
    return state

def _freeze(lower):
    lower.policy.requires_grad_(False);lower.policy.eval()
    lower.policy_old.requires_grad_(False);lower.policy_old.eval()
    return tensor_hash(lower.policy)

def _validate(fn,*args):
    with preserve_rng():
        value=float(fn(*args))
    if not np.isfinite(value):raise ValueError("Nonfinite validation score")
    return value

def train_lower_f8(seed,training_instances,*,output_dir,validation_fn,calibration_path,
                   calibration_receipt,protocol_sha,budget=18000,update_interval=200,
                   validation_interval=1500,fixture=False,agent=None):
    """F7 complete-episode update cadence; no Critic recalibration here."""
    if not fixture and (len(training_instances)!=180 or budget!=18000 or update_interval!=200 or validation_interval!=1500):
        raise ValueError("Invalid formal lower budget")
    d=Path(output_dir);d.mkdir(parents=True,exist_ok=True)
    complete=_read_complete(d,"complete.json","best.pt",protocol_sha)
    if complete:return complete
    seed_everything(seed)
    if agent is None:agent,init=initialize("lower",seed)
    else:init={"fixture":True}
    cal=torch.load(calibration_path,map_location="cpu",weights_only=True)
    before=actor_hash(agent.policy)
    if (calibration_receipt["epochs"]!=10 and not fixture) or not calibration_receipt["selected_best_loaded"]:
        raise ValueError("Critic calibration incomplete")
    if sha256(calibration_path)!=calibration_receipt["best_sha"] or cal["actor_sha"]!=before:
        raise ValueError("Wrong calibrated model")
    if cal["epoch"]!=calibration_receipt["best_epoch"]:
        raise ValueError("Calibration selected epoch mismatch")
    agent.policy.load_state_dict(cal["weights"],strict=True)
    if actor_hash(agent.policy)!=before:raise ValueError("Calibration modified Actor")
    rebuild_joint_optimizer(agent,lr=LOWER_LEARNING_RATE,betas=tuple(f7_config("lower")["betas"]))
    rng=random.Random(seed+8100);resume_path=d/"resume.pt"
    state=dict(seed=seed,point=0,episode=0,order=[],cursor=0,coverage={},logs=[],updates=[],
               validation=[],best_score=float("inf"),best_point=0,next_update=update_interval,
               next_validation=validation_interval,seconds=0.,order_rng=rng.getstate(),
               protocol_sha=protocol_sha,calibration_sha=sha256(calibration_path),initialization=init)
    if resume_path.exists():
        state=_restore_resume(agent,resume_path,protocol_sha,"lower")
        if state["calibration_sha"]!=sha256(calibration_path):raise ValueError("Calibration changed")
        rng.setstate(state["order_rng"])
    else:
        if (d/"initial.pt").exists():raise ValueError("Initial lower checkpoint without resume receipt")
        save_agent(agent,d/"initial.pt","lower",point=0,calibration_sha=state["calibration_sha"])
        score=_validate(validation_fn,agent);state["validation"].append(dict(point=0,mean=score))
        _select(agent,d,"lower",state,0,score)
        _save_resume(agent,resume_path,state,protocol_sha,"lower")
    memory=F7Memory();start=time.perf_counter()
    while state["point"]<budget or len(state["coverage"])<len(training_instances):
        if state["cursor"]==len(state["order"]):
            state["order"]=list(range(len(training_instances)));rng.shuffle(state["order"]);state["cursor"]=0
        idx=state["order"][state["cursor"]];state["cursor"]+=1;state["episode"]+=1
        instance=training_instances[idx]
        result=local_rollout(agent,instance,True,memory,state["episode"])
        count=result["counts"];state["point"]+=count["physical"]
        key=instance.id;state["coverage"][key]=state["coverage"].get(key,0)+1
        log=dict(episode=state["episode"],instance=key,point=state["point"],
                 Cmax=result["_env"].now,counts=count,reward_audit=result["reward_audit"])
        state["logs"].append(log)
        gzwrite(d/"episodes"/f'{state["episode"]:06d}.json.gz',
                dict(**log,schedule=result["_env"].get_schedule().to_dict(),decisions=result["decisions"]))
        final=state["point"]>=budget and len(state["coverage"])==len(training_instances)
        due=state["point"]>=state["next_validation"] or final
        if state["point"]>=state["next_update"] or due:
            state["updates"].append(dict(point=state["point"],**agent.update(memory)));memory=F7Memory()
            state["next_update"]=(state["point"]//update_interval+1)*update_interval
            if due:
                score=_validate(validation_fn,agent);state["validation"].append(dict(point=state["point"],mean=score))
                save_agent(agent,d/f'periodic_{state["point"]:06d}.pt',"lower",point=state["point"],validation_mean=score)
                _select(agent,d,"lower",state,state["point"],score)
                state["next_validation"]=(state["point"]//validation_interval+1)*validation_interval
            state["order_rng"]=rng.getstate();state["seconds"]+=time.perf_counter()-start;start=time.perf_counter()
            _save_resume(agent,resume_path,state,protocol_sha,"lower")
    save_agent(agent,d/"final.pt","lower",point=state["point"])
    state.update(actual_physical=state["point"],updates_count=len(state["updates"]),
                 learning_rate=agent.optimizer.param_groups[0]["lr"],
                 best_sha=_publish_best(d,state,"best.pt"),final_sha=sha256(d/"final.pt"))
    write(d/"complete.json",state);return state

def pretrain_upper_f8(seed,parents,lower,lower_sha,*,output_dir,validation_fn,
                      examples,expert_sha,protocol_sha,epochs=10,fixture=False,agent=None):
    """Read frozen, already collected expert examples; never regenerate them."""
    if not fixture and (len(parents)!=60 or epochs!=10 or sum(sum(x["mask"])>1 for x in examples)<=364):
        raise ValueError("Invalid formal BC budget/data")
    d=Path(output_dir);d.mkdir(parents=True,exist_ok=True)
    done=_read_complete(d,"pretrain_complete.json","pretrain_best.pt",protocol_sha)
    if done:
        if done["lower_sha"]!=lower_sha or done["expert_sha"]!=expert_sha:raise ValueError("BC source changed")
        return done
    lower_tensor=_freeze(lower);seed_everything(seed)
    if agent is None:agent,init=initialize("upper",seed)
    else:init={"fixture":True}
    for row in examples:
        action=row["teacher_action"]
        if row.get("random_prefix") or not row.get("after_ecf") or row["action"]!=action or not row["mask"][action] or row["lower_sha"]!=lower_sha:
            raise ValueError("Invalid ECF training row")
    obs=torch.tensor(np.asarray([r["obs"] for r in examples]),dtype=torch.float32)
    mask=torch.tensor(np.asarray([r["mask"] for r in examples]),dtype=torch.bool)
    actions=torch.tensor([r["teacher_action"] for r in examples],dtype=torch.long)
    target=torch.tensor([r["target"] for r in examples],dtype=torch.float32)
    agent.optimizer=torch.optim.Adam(agent.policy.parameters(),lr=.0003)
    state=dict(seed=seed,epoch=0,best_score=float("inf"),best_point=0,validation=[],logs=[],
               lower_sha=lower_sha,lower_tensor=lower_tensor,expert_sha=expert_sha,
               protocol_sha=protocol_sha,initialization=init)
    resume_path=d/"bc_resume.pt"
    # BC and RL use distinct selected checkpoint names/directories.
    if resume_path.exists():
        state=_restore_resume(agent,resume_path,protocol_sha,"bc")
        if (state["lower_sha"],state["lower_tensor"],state["expert_sha"])!=(lower_sha,lower_tensor,expert_sha):
            raise ValueError("BC resume inputs changed")
    else:
        if (d/"initial.pt").exists():raise ValueError("BC initial exists without resume")
        save_agent(agent,d/"initial.pt","upper",point=0,lower_sha=lower_sha)
        score=_validate(validation_fn,agent,lower,lower_sha);state["validation"].append(dict(epoch=0,mean=score))
        _select(agent,d,"upper",state,0,score,lower_sha=lower_sha)
        _save_resume(agent,resume_path,state,protocol_sha,"bc")
    for epoch in range(state["epoch"]+1,epochs+1):
        order=torch.randperm(len(actions));logs=[]
        for start in range(0,len(order),64):
            ix=order[start:start+64];lp,value,_=agent.policy.evaluate(obs[ix],mask[ix],actions[ix])
            active=mask[ix].sum(1)>1
            actor=-lp[active].mean() if active.any() else lp.sum()*0
            critic=torch.nn.functional.mse_loss(value,target[ix])
            loss=actor+.5*critic
            agent.optimizer.zero_grad();loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(agent.policy.parameters(),.5);agent.optimizer.step()
            logs.append(dict(actor_loss=float(actor.detach()),critic_loss=float(critic.detach()),grad_norm=float(grad)))
        agent.policy_old.load_state_dict(agent.policy.state_dict())
        state["epoch"]=epoch
        state["logs"].append(dict(epoch=epoch,**{k:float(np.mean([x[k] for x in logs])) for k in logs[0]}))
        if epoch in (5,10,epochs):
            score=_validate(validation_fn,agent,lower,lower_sha);state["validation"].append(dict(epoch=epoch,mean=score))
            _select(agent,d,"upper",state,epoch,score,lower_sha=lower_sha)
        save_agent(agent,d/f"bc_epoch_{epoch:02d}.pt","upper",point=epoch,lower_sha=lower_sha)
        _save_resume(agent,resume_path,state,protocol_sha,"bc")
    if tensor_hash(lower.policy)!=lower_tensor:raise ValueError("Frozen lower changed during BC")
    state.update(epochs=epochs,examples=len(examples),best_epoch=state["best_point"],
                 best_sha=_publish_best(d,state,"pretrain_best.pt"))
    write(d/"pretrain_complete.json",state);return state

def train_upper_f8(seed,parents,lower,lower_sha,*,output_dir,validation_fn,bc_path,
                   bc_receipt,protocol_sha,episodes=600,update_interval=12,
                   validation_interval=60,fixture=False):
    if not fixture and (episodes!=600 or len(parents)!=60 or update_interval!=12 or validation_interval!=60):
        raise ValueError("Invalid formal upper budget")
    d=Path(output_dir);d.mkdir(parents=True,exist_ok=True)
    done=_read_complete(d,"complete.json","rl_best.pt",protocol_sha)
    if done:
        if done["lower_sha"]!=lower_sha or done["bc_sha"]!=sha256(bc_path):raise ValueError("Upper source changed")
        return done
    if sha256(bc_path)!=bc_receipt["best_sha"] or bc_receipt["lower_sha"]!=lower_sha or (bc_receipt["epochs"]!=10 and not fixture):
        raise ValueError("BC receipt mismatch")
    lower_tensor=_freeze(lower);seed_everything(seed)
    agent=load_agent(bc_path,"upper") # fresh original PPO Adam
    cache=FactoryCache(lower,lower_sha);rng=random.Random(seed+8200)
    state=dict(seed=seed,episode=0,order=[],cursor=0,coverage={},logs=[],updates=[],validation=[],
               best_score=float("inf"),best_point=0,seconds=0.,order_rng=rng.getstate(),
               lower_sha=lower_sha,lower_tensor=lower_tensor,bc_sha=sha256(bc_path),protocol_sha=protocol_sha)
    resume_path=d/"rl_resume.pt"
    if resume_path.exists():
        state=_restore_resume(agent,resume_path,protocol_sha,"upper")
        if (state["lower_sha"],state["lower_tensor"],state["bc_sha"])!=(lower_sha,lower_tensor,sha256(bc_path)):
            raise ValueError("Upper resume sources changed")
        rng.setstate(state["order_rng"])
    else:
        if (d/"rl_initial.pt").exists():raise ValueError("Upper initial exists without resume")
        save_agent(agent,d/"rl_initial.pt","upper",point=0,lower_sha=lower_sha)
        score=_validate(validation_fn,agent,lower,lower_sha);state["validation"].append(dict(episode=0,mean=score))
        _select(agent,d,"upper",state,0,score,lower_sha=lower_sha)
        _save_resume(agent,resume_path,state,protocol_sha,"upper")
    memory=F7Memory();start=time.perf_counter()
    while state["episode"]<episodes:
        if state["cursor"]==len(state["order"]):
            state["order"]=list(range(len(parents)));rng.shuffle(state["order"]);state["cursor"]=0
        idx=state["order"][state["cursor"]];state["cursor"]+=1;state["episode"]+=1
        episode=state["episode"];parent=parents[idx]
        result=upper_rollout(agent,lower,parent,lower_sha,True,memory,episode,cache)
        state["coverage"][parent.id]=state["coverage"].get(parent.id,0)+1
        state["logs"].append(dict(episode=episode,instance=parent.id,Cmax=result["Cmax"],reward_audit=result["reward_audit"]))
        gzwrite(d/"episodes"/f"{episode:06d}.json.gz",dict(instance=parent.id,episode=episode,**result))
        if episode%update_interval==0 or episode==episodes:
            state["updates"].append(dict(episode=episode,**agent.update(memory)));memory=F7Memory()
            if episode%validation_interval==0 or episode==episodes:
                score=_validate(validation_fn,agent,lower,lower_sha);state["validation"].append(dict(episode=episode,mean=score))
                save_agent(agent,d/f"periodic_{episode:06d}.pt","upper",point=episode,validation_mean=score,lower_sha=lower_sha)
                _select(agent,d,"upper",state,episode,score,lower_sha=lower_sha)
            state["order_rng"]=rng.getstate();state["seconds"]+=time.perf_counter()-start;start=time.perf_counter()
            _save_resume(agent,resume_path,state,protocol_sha,"upper")
    if not fixture and (len(state["coverage"])!=60 or set(state["coverage"].values())!={10}):
        raise ValueError("Upper coverage incomplete")
    if tensor_hash(lower.policy)!=lower_tensor:raise ValueError("Frozen lower changed during upper RL")
    save_agent(agent,d/"final.pt","upper",point=episodes,lower_sha=lower_sha)
    state.update(episodes=episodes,best_episode=state["best_point"],best_sha=_publish_best(d,state,"rl_best.pt"),
                 final_sha=sha256(d/"final.pt"),cache_hits=cache.hits,trial_executions=cache.executions)
    write(d/"complete.json",state);return state
