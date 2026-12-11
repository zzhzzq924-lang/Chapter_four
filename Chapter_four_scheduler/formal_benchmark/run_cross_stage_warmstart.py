"""RP5 controlled continued training; native PPO update and fresh Adam."""
import argparse,copy,time
from collections import Counter
import numpy as np
import torch
from lower.quality import QualityStationEnv,QualityMAPPO,QualityMemory,quality_pack
from lower import quality_io as oldio
from lower.cross_warmstart import WarmStationEnv,WarmMAPPO,WarmMemory,inherit,pack
from lower import cross_warmstart_io as newio
from lower.train import run_episode
from upper.io import seed_everything
from .cross_stage_data import ROOT,OUT,RP3,SEEDS,BASE,prepare,local_bank,dataset,assignment
from .run_cross_station import logprob_error,parameter_counts
from .run_aligned_training import compact_update
from .run_unified_evaluation import parameters_hash
from .common import execute_assignment,export_feedback
from .unified import read,write,append,sha256,check_result,same_archive_value
from .aligned_counts import COUNTS,install,phase,snapshot

ARMS=('quality_continue','cross_warmstart')
def fixed_system(i,policy,a,arm):
    def runner(p):
        env=(QualityStationEnv if arm==ARMS[0] else WarmStationEnv)(p)
        r=run_episode(env,policy,sample=False)
        return dict(_env=env.event_env,decisions=r['decisions'],reward=r['reward'])
    r=export_feedback(execute_assignment(i,a,runner));check_result(i,r);return r

def validation(policy,bank,path,point,arm):
    scores=[]
    with phase('validation'):
        for name,i in bank.items():
            r=fixed_system(i,policy,assignment(i,'round_robin'),arm)
            append(path,dict(point=point,instance=name,result=r));scores.append(r['Cmax'])
    return float(np.mean(scores))

def freeze():
    prepare();p=OUT/'protocol.json'
    sources=['lower/cross_stage_features.py','lower/cross_warmstart.py','lower/cross_warmstart_io.py',
             'formal_benchmark/cross_stage_data.py','formal_benchmark/run_cross_stage_warmstart.py']
    hashes={s:sha256(ROOT/s) for s in sources}
    if p.exists():
        c=read(p)
        if c['sources']!=hashes:raise ValueError('RP5 frozen source changed')
        return c
    cfg=read(RP3/'protocol.json')
    c=dict(base_commit=BASE,seeds=SEEDS,arms=ARMS,lower_ppo=cfg['lower_ppo'],budget=6000,update_every=200,validate_every=1000,
           selection='strict lower raw mean Cmax on same6 validation, fixed round_robin, earliest tie including initial',
           test='new12 x same3 assignments, best primary, final diagnostic; only after6 jobs',sources=hashes,
           data_sha=sha256(OUT/'data_manifest.json'),optimizer='new Adam empty state in both arms',
           rng='reset all sampling RNG after model construction/copy; same seed in A/B',no_upper=True)
    write(p,c);return c

def zero_equivalence():
    freeze();rows=[];torch.set_num_threads(1)
    bank=list(local_bank().values())
    cases=[]
    for count in (1,2,3):cases.append(next(i for i in bank if len(i.stations)==count))
    for seed in SEEDS:
        for i in cases:
            a=QualityStationEnv(i);b=WarmStationEnv(i);old=oldio.load_policy(RP3/f'proposed_seed_{seed}/lower/best.json',a)
            new=__import__('lower.cross_warmstart',fromlist=['WarmPolicy']).WarmPolicy(newio.parameters());inherit(new,old)
            errors=[0.,0.,0.];n=0
            while not a.terminated:
                la,ca,ma=a.observe();lb,cb,mb=b.observe()
                assert np.array_equal(la,lb[:,:31]) and np.array_equal(ma,mb)
                assert np.array_equal(ca.tokens,cb.tokens) and np.array_equal(ca.context,cb.context)
                with torch.no_grad():
                    logits_a=old.actor(torch.tensor(la)[None]).squeeze();logits_b=new.actor(torch.tensor(lb)[None]).squeeze()
                    pa=old.distribution(torch.tensor(la)[None],torch.tensor(ma)[None]).probs
                    pb=new.distribution(torch.tensor(lb)[None],torch.tensor(mb)[None]).probs
                    oa,mm=quality_pack(la,ca,ma);ob,mn=pack(lb,cb,mb);act=torch.tensor([int(pa.argmax())])
                    va=old.evaluate(torch.tensor(oa)[None],torch.tensor(mm)[None],act)[1]
                    vb=new.evaluate(torch.tensor(ob)[None],torch.tensor(mn)[None],act)[1]
                es=[float((logits_a[ma]-logits_b[mb]).abs().max()),float((pa-pb).abs().max()),float((va-vb).abs().max())]
                errors=[max(x,y) for x,y in zip(errors,es)];assert max(errors)<=1e-6
                assert pa.argmax()==pb.argmax();action=int(pa.argmax());a.step(action);b.step(action);n+=1
            assert same_archive_value(a.result()['schedule'],b.result()['schedule'])
            rows.append(dict(seed=seed,instance=i.id,stations=len(i.stations),decisions=n,max_errors=errors,Cmax=a.result()['Cmax']))
    write(OUT/'zero_equivalence.json',dict(passed=True,cases=rows))

def train(arm,seed):
    cfg=freeze()
    if not read(OUT/'zero_equivalence.json')['passed']:raise ValueError('Zero step gate required')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    bank=local_bank();val=dataset('validation');dest=OUT/f'{arm}_{seed}'
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir(parents=True);t=time.perf_counter()
    isnew=arm==ARMS[1];io=newio if isnew else oldio;envclass=WarmStationEnv if isnew else QualityStationEnv
    memclass=WarmMemory if isnew else QualityMemory
    source=RP3/f'proposed_seed_{seed}/lower/best.json';source_sha=sha256(source)
    src=oldio.load_policy(source,QualityStationEnv(next(iter(bank.values()))))
    with torch.random.fork_rng(devices=[]):agent=(WarmMAPPO if isnew else QualityMAPPO)(io.parameters(),cfg['lower_ppo'])
    if isnew:inherit(agent.policy,src)
    else:agent.policy.load_state_dict(src.state_dict(),strict=True)
    agent.policy_old.load_state_dict(agent.policy.state_dict(),strict=True)
    assert len(agent.optimizer.state)==0
    seed_everything(seed) # network construction cannot consume sampling RNG
    save=lambda name:io.save_policy(dest/(name+'.json'),agent.policy,io.parameters(),[i.digest for i in bank.values()])
    save('initial');save('best');initial=parameters_hash(agent.policy)
    best=validation(agent.policy,val,dest/'validation.jsonl.gz',0,arm);bestpoint=0
    cps=[dict(point=0,mean_Cmax=best,accepted=True)];memory=memclass();ep=last=0;nextval=1000;freq=Counter();updates=[]
    start=time.perf_counter()
    while COUNTS['train']['successful_event_steps']<cfg['budget']:
        name=list(bank)[ep%len(bank)];ep+=1;freq[name]+=1;before=COUNTS['train']['successful_event_steps']
        with phase('train'):r=run_episode(envclass(bank[name]),agent.policy_old,memory=memory,episode_id=ep)
        steps=COUNTS['train']['successful_event_steps'];append(dest/'episodes.jsonl.gz',dict(episode=ep,instance=name,before=before,steps=steps,result=r))
        check=steps>=nextval or steps>=cfg['budget']
        if steps-last>=200 or check:
            error=logprob_error(agent,memory)
            # Observe actual gradients with a hook; do not alter PPO.update.
            grads=[];handle=None
            if isnew:handle=agent.policy.actor.linears[0].weight.register_hook(lambda g:grads.append(float(g[:,31:].norm())))
            stats=agent.update(memory.padded())
            if handle:handle.remove()
            stats.update(old_logprob_error=error,new_column_grad_max=max(grads,default=0),
                new_column_norm=float(agent.policy.actor.linears[0].weight[:,31:].detach().norm()) if isnew else 0)
            append(dest/'updates.jsonl.gz',dict(point=steps,**stats));updates.append(dict(point=steps,**compact_update(stats)))
            memory=memclass();last=steps
        if check:
            score=validation(agent.policy,val,dest/'validation.jsonl.gz',steps,arm);accepted=score<best
            if accepted:best=score;bestpoint=steps;save('best')
            cps.append(dict(point=steps,mean_Cmax=score,accepted=accepted));nextval+=1000
            print(arm,seed,steps,'val',score,'best',best,flush=True)
    save('final');torch.save(agent.optimizer.state_dict(),dest/'optimizer_final.pt')
    assert sha256(source)==source_sha
    write(dest/'audit.json',dict(arm=arm,seed=seed,source_sha=source_sha,optimizer_initial_state_entries=0,
       initial_hash=initial,final_hash=parameters_hash(agent.policy),steps=steps,episodes=ep,frequency=freq,
       checkpoints=cps,best_point=bestpoint,best_validation=best,updates=updates,
       parameters=parameter_counts(agent.policy),seconds=time.perf_counter()-start,wall_seconds=time.perf_counter()-t,
       train_counts=snapshot('train'),validation_counts=snapshot('validation')))
    write(dest/'complete.json',dict(protocol_sha=sha256(OUT/'protocol.json'),source_sha=source_sha,
         **{n+'_sha':sha256(dest/(n+'.json')) for n in ('initial','best','final')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int);p.add_argument('--evaluate',action='store_true');a=p.parse_args()
    if a.prepare:freeze()
    elif a.smoke:zero_equivalence()
    elif a.arm:install();train(a.arm,a.seed)
    elif a.evaluate:
        from .cross_stage_evaluate import evaluate
        evaluate()
