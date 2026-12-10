"""Controlled A/B/C alternating optimization using existing PPO and MAPPO."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from model import load_instance, FactoryAssignment
from allocation.coordinator import project_factory
from upper.h2 import FeedbackEnv, FeedbackPolicy, FeedbackMemory, parameters, load, save
from upper.ppo import PPO
from upper.io import seed_everything
from lower.quality import QualityMAPPO, QualityMemory, QualityStationEnv
from lower.quality_io import load_policy, save_policy, parameters as lower_parameters, sha256
from lower.train import run_episode
from evaluation.h2_train import ROOT as H2, LOWERS, episode, write

ROOT=Path('reports/P4_C03_H3')
PPO_CONFIG=dict(lr=.0003,betas=[.9,.999],gamma=1.,eps_clip=.2,K_epochs=4,A_coeff=1.,vf_coeff=.5,
                entropy_coeff=.01,minibatch_size=64,advantage_mode='fixed_active_normalized')

def splits(): return json.loads((H2/'splits.json').read_text())
def inst(name): return load_instance(H2/'instances'/(name+'.json'))
def delta(before,policy):
    return float(torch.sqrt(sum(((v-before[k])**2).sum() for k,v in policy.state_dict().items())))
def snapshot(policy): return {k:v.detach().clone() for k,v in policy.state_dict().items()}

def run_system(policy,lower,names):
    previous=LOWERS[51]; LOWERS[51]=str(lower)
    try: return {n:episode(inst(n),51,policy) for n in names}
    finally: LOWERS[51]=previous

def score(policy,lower):
    results=run_system(policy,lower,splits()['validation'])
    return float(np.mean([r['Cmax'] for r in results.values()])),results

def diagnostics():
    old=json.loads((H2/'feedback_probes.json').read_text())
    write(ROOT/'h2_probe_audit.json',dict(rows=len(old),note='H2 fixed O1/F1,O2/F2 probes have identical feedback across lower51/52/53; zeroing sensitivity alone does not prove lower identification.'))
    policy=load(H2/'seed_20261311/best.json'); rows=[]
    for name in splits()['train']:
        i=inst(name)
        for prefix in [(0,0),(1,1),(0,0,0),(1,1,1),(0,1,0)]:
            states=[]
            for lower in [51,52,53]:
                env=FeedbackEnv(i,lower_policy='mappo',lower_checkpoint=LOWERS[lower]); env.reset()
                for action in prefix: env.step(action)
                obs,mask=env.observation(),env.action_mask()
                with torch.no_grad(): prob=policy.distribution(torch.tensor(obs)[None],torch.tensor(mask)[None]).probs[0].tolist()
                states.append(dict(lower=lower,partial=env.partial,probabilities=prob,
                                   schedule=env.prefix_feedback[-1]['schedule']))
            rows.append(dict(instance=name,prefix=list(prefix),different_feedback=len({json.dumps(s['partial'],sort_keys=True) for s in states})>1,states=states))
    write(ROOT/'prefix_diagnostics.json',rows)
    print('different prefix probes',sum(r['different_feedback'] for r in rows),'/',len(rows),flush=True)
    return rows

def upper_stage(out,upper_path,lower_path,seed,count):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); seed_everything(seed)
    frozen=sha256(lower_path); agent=PPO(parameters(),PPO_CONFIG,policy_class=FeedbackPolicy)
    policy=load(upper_path); agent.policy.load_state_dict(policy.state_dict()); agent.policy_old.load_state_dict(policy.state_dict())
    before=snapshot(agent.policy); best,_=score(agent.policy,lower_path); save(out/'best.json',agent.policy)
    memory=FeedbackMemory(); updates=[]
    for ep in range(1,count+1):
        name=splits()['train'][(ep-1)%3]; previous=LOWERS[51]; LOWERS[51]=str(lower_path)
        try: result=episode(inst(name),51,agent.policy_old,True,memory)
        finally: LOWERS[51]=previous
        with (out/'episodes.jsonl').open('a',encoding='utf-8') as stream: stream.write(json.dumps(dict(episode=ep,instance=name,**result),separators=(',',':'))+'\n')
        if ep%12==0 or ep==count:
            stats=agent.update(memory.padded()); memory=FeedbackMemory(); value,runs=score(agent.policy,lower_path)
            stats.update(episode=ep,validation_global_Cmax=value); updates.append(stats)
            write(out/f'validation_{ep}.json',runs)
            if value<best: best=value; save(out/'best.json',agent.policy)
    save(out/'final.json',agent.policy)
    if frozen!=sha256(lower_path): raise RuntimeError('Lower changed in upper stage')
    write(out/'updates.json',updates); write(out/'audit.json',dict(seed=seed,episodes=count,frozen_lower_before=frozen,
          frozen_lower_after=sha256(lower_path),upper_delta=delta(before,agent.policy),best_validation=best))
    return out/'best.json',out/'final.json'

def lower_stage(out,upper_path,lower_path,seed,count):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); seed_everything(seed)
    frozen=sha256(upper_path); upper=load(upper_path)
    first=inst(splits()['train'][0]); assignment=run_system(upper,lower_path,[splits()['train'][0]])[splits()['train'][0]]['assignments']
    projected=next(project_factory(first,FactoryAssignment(tuple(assignment.items())),f.id) for f in first.factories if f.id in assignment.values())
    agent=QualityMAPPO(lower_parameters(),PPO_CONFIG); restored=load_policy(lower_path,QualityStationEnv(projected))
    agent.policy.load_state_dict(restored.state_dict()); agent.policy_old.load_state_dict(restored.state_dict()); before=snapshot(agent.policy)
    save_lower=lambda path:save_policy(path,agent.policy,lower_parameters(),[inst(n).digest for n in splits()['train']])
    save_lower(out/'current.json'); best,_=score(upper,out/'current.json'); save_lower(out/'best.json')
    memory=QualityMemory(); updates=[]; pending=[]
    for ep in range(1,count+1):
        if not pending:
            name=splits()['train'][((ep-1)//2)%3]; i=inst(name)
            # Frozen upper actually assigns orders with current lower feedback.
            assignments=run_system(upper,out/'current.json',[name])[name]['assignments']
            a=FactoryAssignment(tuple(assignments.items()))
            pending=[(name,project_factory(i,a,f.id),assignments) for f in i.factories if f.id in assignments.values()]
        name,sub,assignments=pending.pop(0)
        result=run_episode(QualityStationEnv(sub),agent.policy_old,memory=memory,episode_id=ep)
        with (out/'episodes.jsonl').open('a',encoding='utf-8') as stream: stream.write(json.dumps(dict(episode=ep,instance=name,assignments=assignments,subinstance=sub.to_dict(),**result),separators=(',',':'))+'\n')
        if ep%12==0 or ep==count:
            stats=agent.update(memory.padded()); memory=QualityMemory(); save_lower(out/'current.json')
            value,runs=score(upper,out/'current.json'); stats.update(episode=ep,validation_global_Cmax=value); updates.append(stats)
            write(out/f'validation_{ep}.json',runs)
            if value<best: best=value; save_lower(out/'best.json')
            pending=[] # Rebuild allocations under the newly frozen lower version.
    save_lower(out/'final.json')
    if frozen!=sha256(upper_path): raise RuntimeError('Upper changed in lower stage')
    write(out/'updates.json',updates); write(out/'audit.json',dict(seed=seed,episodes=count,frozen_upper_before=frozen,
          frozen_upper_after=sha256(upper_path),lower_delta=delta(before,agent.policy),best_validation=best))
    return out/'best.json',out/'final.json'

def train(seed,count=24):
    out=ROOT/f'seed_{seed}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists(): raise ValueError('Output already exists')
    index=seed-20261411; upper=H2/f'seed_{20261311+index}/best.json'; lower=Path(LOWERS[51])
    hashes={str(p):sha256(p) for p in [upper,lower]}
    write(out/'protocol.json',dict(seed=seed,rounds=1,stage_episodes=count,upper_initial=str(upper),lower_initial=str(lower),
          selection='Each stage retains initial plus updated checkpoints; select strict minimum mean validation global Cmax, earliest tie. Test evaluated after all stages.',
          optimizer='Fresh Adam per stage; loaded parameters only; inherited PPO.update unchanged',hashes=hashes))
    a,af=upper_stage(out/'A',upper,lower,seed,count)
    b,bf=lower_stage(out/'B',a,lower,seed+100,count)
    b0,b0f=lower_stage(out/'B_control',upper,lower,seed+100,count)
    c,cf=upper_stage(out/'C',a,b,seed+200,count)
    arms={'initial':(upper,lower),'upper_best':(a,lower),'upper_final':(af,lower),
          'lower_only_best':(upper,b0),'lower_only_final':(upper,b0f),'AB_best':(a,b),'AB_final':(a,bf),
          'alternating_best':(c,b),'alternating_final':(cf,b),'all_last_diagnostic':(cf,bf)}
    names=sum(splits().values(),[]); summaries={}
    for name,(up,lo) in arms.items():
        result=run_system(load(up),lo,names); write(out/'evaluation'/(name+'.json'),result)
        summaries[name]={split:float(np.mean([result[n]['Cmax'] for n in members])) for split,members in splits().items()}
    if any(sha256(p)!=h for p,h in hashes.items()): raise RuntimeError('Initial weights changed')
    write(out/'summary.json',dict(seed=seed,arms=summaries,initial_hashes=hashes,initial_hashes_after={p:sha256(p) for p in hashes}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--seed',type=int); parser.add_argument('--episodes',type=int,default=24); parser.add_argument('--diagnose',action='store_true')
    args=parser.parse_args()
    if args.diagnose: diagnostics()
    else: train(args.seed,args.episodes)
