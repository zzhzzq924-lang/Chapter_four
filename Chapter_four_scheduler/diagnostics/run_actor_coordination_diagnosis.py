"""Frozen validation-only actor diagnosis. No training/update/test-bank calls."""
from pathlib import Path
from collections import Counter
from itertools import product
import argparse,csv,gzip,hashlib,json,time,traceback
import numpy as np
import torch
from model import load_instance,FactoryAssignment
from allocation.coordinator import project_factory
from formal_benchmark import f7_runtime as rt
from formal_benchmark.f7_data import ROOT,OUT as F7,semantic,write
from formal_benchmark.f8_config import SEEDS
from formal_benchmark.common import execute_assignment,export_feedback,schedule_from_dict
from formal_benchmark.unified import sha256,check_result
from formal_benchmark.run_f4_three_comparison import load_upper as load_f4_upper
from formal_benchmark.f4_adapters import load_frozen_lower,run_system as f4_system
from lower.f3_release_policy import FEATURE_VERSION as LV
from upper.f3_trial_policy import FEATURE_VERSION as UV
from evaluation.metrics import compute_metrics,technical_ready_time

OUT=ROOT/'reports/P4_C04_F8_ACTOR_COORDINATION_DIAGNOSIS'
VERSIONS=('F4','F8','RP3')


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def dump(p,value):write(p,value)
def csvwrite(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(p,'wt',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,allow_nan=False)


def prepare():
    manifest=read(F7/'data_manifest.json');rows=[r for r in manifest['parents'] if r['split']=='validation']
    if len(rows)!=12:raise ValueError('Require exactly twelve frozen validation parents')
    train={r['semantic'] for r in manifest['parents'] if r['split']=='train'}
    bank=[];inventory=[]
    for r in rows:
        path=F7/r['path'];instance=load_instance(path)
        if sha256(path)!=r['sha256'] or semantic(instance)!=r['semantic'] or r['semantic'] in train:raise ValueError('Validation source/isolation mismatch')
        bank.append(instance);inventory.append(dict(id=instance.id,path=path.relative_to(ROOT).as_posix(),sha256=sha256(path),semantic=r['semantic']))
    return bank,inventory


def models(seed):
    f4=ROOT/f'reports/P4_C04_F4_THREE_COMPARISON/training/{seed}/best.pt'
    rp4=ROOT/f'reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training/{seed}/best.pt'
    upper={'F4':load_f4_upper(f4)};lower={'F4':load_frozen_lower(rp4)}
    entries=[dict(seed=seed,layer='upper',name='F4',path=f4.relative_to(ROOT).as_posix()),dict(seed=seed,layer='lower',name='F4',path=rp4.relative_to(ROOT).as_posix())]
    # Verify F4/RP4 identity against the initialization inventory frozen by F8.
    original=read(ROOT/'reports/P4_C04_F8_GAE_DENSE_REWARD/protocol.json')
    for p in (f4,rp4):
        match=[r for r in original['models'] if r['seed']==seed and ROOT/r['path']==p]
        if len(match)!=1 or sha256(p)!=match[0]['sha256']:raise ValueError('F4/RP4 model provenance mismatch')
    for name,folder in [('F8','P4_C04_F8_GAE_DENSE_REWARD'),('RP3','P4_C04_F8_RP3_FORMAL_TRAINING')]:
        root=ROOT/'reports'/folder
        for layer,rel in [('upper',f'upper/{seed}/rl/rl_best.pt'),('lower',f'lower/{seed}/best.pt')]:
            p=root/rel;receipt=read(p.parent/'complete.json')
            if sha256(p)!=receipt['best_sha']:raise ValueError('Best SHA mismatch')
            (upper if layer=='upper' else lower)[name]=rt.load_agent(p,layer)
            entries.append(dict(seed=seed,layer=layer,name=name,path=p.relative_to(ROOT).as_posix()))
        for suffix,rel,layer in [('preBC',f'upper/{seed}/bc/initial.pt','upper'),('BC',f'upper/{seed}/bc/pretrain_best.pt','upper'),('initial',f'lower/{seed}/initial.pt','lower')]:
            p=root/rel
            if suffix=='BC' and sha256(p)!=read(p.parent/'pretrain_complete.json')['best_sha']:raise ValueError('BC best mismatch')
            (upper if layer=='upper' else lower)[name+'_'+suffix]=rt.load_agent(p,layer)
            entries.append(dict(seed=seed,layer=layer,name=name+'_'+suffix,path=p.relative_to(ROOT).as_posix()))
    for layer,agents in [('upper',upper),('lower',lower)]:
        for name,a in agents.items():
            a.policy.requires_grad_(False);a.policy_old.requires_grad_(False);a.policy.eval();a.policy_old.eval()
            for r in entries:
                if r['layer']==layer and r['name']==name:
                    p=ROOT/r['path'];raw=torch.load(p,map_location='cpu',weights_only=True)
                    if raw['feature_version']!=(UV if layer=='upper' else LV):raise ValueError('Incompatible feature semantics')
                    r.update(sha256=sha256(p),feature_version=raw['feature_version'],actor_sha=rt.tensor_hash(a.policy,'actor.'))
    return upper,lower,entries


def probabilities(policy,obs,mask):
    with torch.inference_mode():
        d=policy.distribution(torch.as_tensor(obs,dtype=torch.float32)[None],torch.as_tensor(mask,dtype=torch.bool)[None])
        return d.probs[0].cpu().numpy()


def behavior(policy,peers,obs,mask):
    p=probabilities(policy,obs,mask);legal=np.flatnonzero(mask);choice=int(np.argmax(p))
    others={};epsilon=1e-12
    for name,other in peers.items():
        q=probabilities(other.policy,obs,mask)
        others[name]=dict(action=int(np.argmax(q)),changed=bool(np.argmax(q)!=choice),
                         KL=float(np.sum(p[legal]*np.log((p[legal]+epsilon)/(q[legal]+epsilon)))))
    return dict(action=choice,probabilities=p.tolist(),mask=np.asarray(mask).tolist(),legal_count=len(legal),
                entropy=float(-np.sum(p[legal]*np.log(p[legal]+epsilon))),max_probability=float(p.max()),peers=others,
                observation_sha=hashlib.sha256(np.asarray(obs,dtype=np.float32).tobytes()+np.asarray(mask,dtype=bool).tobytes()).hexdigest())


class Capture:
    def __init__(self,policy):self.original=policy;self.rows=[]
    def __getattr__(self,key):return getattr(self.original,key)
    def act(self,obs,mask,sample=False):
        if sample:raise ValueError('Frozen diagnosis cannot sample')
        action,lp=self.original.act(obs,mask,sample=False)
        self.rows.append(dict(action=action,sha=hashlib.sha256(np.asarray(obs,dtype=np.float32).tobytes()+np.asarray(mask,dtype=bool).tobytes()).hexdigest()))
        return action,lp


def system(upper,lower,instance,lower_sha,upper_peers):
    cache=rt.FactoryCache(lower,lower_sha);env=rt.make_upper_env(instance,cache);obs=env.observe();steps=[]
    while not env.terminated:
        row=behavior(upper.policy,upper_peers,obs['obs'],obs['mask'])
        action,_=upper.policy.act(obs['obs'],obs['mask'],sample=False)
        if action!=row['action']:raise ValueError('Diagnostic scoring changed action')
        candidates=[]
        for index,fid in enumerate(env.factory_ids):
            if obs['mask'][index]:
                proposed=dict(env.assignments);proposed[env.orders[env.index].id]=fid
                fb=env._trial_feedback(fid,proposed)
                candidates.append((fb.Cmax,fb.factory_runs[fid]['Cmax'],fid,index))
        row.update(order=env.orders[env.index].id,factory=env.factory_ids[action],factory_ids=list(env.factory_ids),
                   ecf_action=min(candidates)[-1],ecf_agree=action==min(candidates)[-1],ecf_scores=candidates)
        obs,_,_,_=env.step(action);steps.append(row)
    result=export_feedback(env.feedback);check_result(instance,result)
    return result,steps


def lower_replay(instance,assignment,agent,peers):
    traces=[]
    def local(projected):
        from lower.f7_release_env import F7ReleaseStationEnv
        env=F7ReleaseStationEnv(projected)
        for _ in range(len(env.station_ids)*(3*len(projected.stages)+len(projected.orders)+5)):
            obs,_,mask=env.observe();row=behavior(agent.policy,peers,obs,mask)
            action,_=agent.policy.act(obs,mask,sample=False)
            if action!=row['action']:raise ValueError('Lower action mismatch')
            _,done,info=env.step(action);row.update({k:info[k] for k in ('agent_id','time','next_time','action_kind','stage_id','alternative_id')})
            traces.append(row)
            if done:break
        if not env.terminated:raise ValueError('Incomplete frozen replay')
        return dict(_env=env.event_env,decisions=env.decisions)
    result=export_feedback(execute_assignment(instance,assignment,local));check_result(instance,result)
    return result,traces


def schedule_signature(result):
    s=result['schedule'];return dict(Cmax=result['Cmax'],assignments=s['assignments'],records=sorted(s['records'],key=lambda r:r['stage_id']))


def schedule_analysis(instance,result):
    schedule=schedule_from_dict(result['schedule']);m=compute_metrics(instance,schedule)
    stages={s.id:s for s in instance.stages};alts={q.id:q for q in instance.alternatives};orders={o.id:o for o in instance.orders}
    byid={r.stage_id:r for r in schedule.records};rows=[];resources={};chain={};totals={}
    for r in sorted(schedule.records,key=lambda r:(r.start,r.end,r.stage_id)):
        s=stages[r.stage_id];q=alts[r.chosen_alternative_id]
        keys=[('station',q.station_id)]+[('object',g) for g in s.object_ids]
        if q.worker_id:keys.append(('worker',q.worker_id))
        if q.robot_id:keys.append(('robot',q.robot_id))
        preds=set(s.predecessors)
        for key in keys:
            prior=resources.get(key)
            if prior:preds.add(prior)
            resources[key]=s.id
        ready=technical_ready_time(s,instance,schedule.records)
        # Resource blockage of the chosen HR combination during technical-ready wait.
        intervals=[]
        if q.mode=='HR':
            for run in result['factory_runs'].values():
                for occupation in run.get('occupations',[]):
                    typ={'WORKER':'worker','ROBOT':'robot','STATION':'station','OBJECT':'object'}[occupation['resource']['kind']]
                    if (typ,occupation['resource']['id']) in keys and occupation['stage_id']!=s.id:
                        a=max(ready,occupation['start']);b=min(r.start,occupation['end'])
                        if a<b:intervals.append((a,b))
        blocked=0;end=-1
        for a,b in sorted(intervals):blocked+=max(0,b-max(a,end));end=max(end,b)
        parent=max(preds,key=lambda p:(byid[p].end,p)) if preds else None
        earliest=max([orders[s.order_id].release_time]+[byid[p].end for p in preds])
        slack=r.start-earliest
        if slack<0:raise ValueError('Negative critical graph slack')
        chain[s.id]=(chain[parent] if parent and byid[parent].end>orders[s.order_id].release_time
                     else [dict(order_release=orders[s.order_id].release_time)])+[dict(stage=s.id,duration=q.duration,explicit_idle=slack)]
        totals[s.id]=r.end
        rows.append(dict(stage=s.id,mode=q.mode,start=r.start,end=r.end,technical_ready=ready,wait=r.start-ready,
                         HR_resource_blocked=blocked,critical_predecessor=parent,explicit_idle=slack))
    last=max(byid,key=lambda sid:(byid[sid].end,sid))
    return dict(HR_wait=m.W_HR,worker_utilization=m.U_H,robot_utilization=m.U_R,
                total_stage_wait=sum(x['wait'] for x in rows),HR_resource_blocked=sum(x['HR_resource_blocked'] for x in rows),
                critical_chain=chain[last],stages=rows)


def run():
    OUT.mkdir(parents=True,exist_ok=True);bank,inventory=prepare();all_models=[];cases=[];equivalence=[]
    start=time.perf_counter()
    for seed in SEEDS:
        upper,lower,entries=models(seed);all_models.extend(entries)
        # Verify same weights through native F4 vs canonical F7 executors first.
        for inst in bank:
            original_policy=upper['F4'].policy;capture=Capture(original_policy);upper['F4'].policy=capture
            try:
                native=f4_system(upper['F4'],lower['F4'],inst,lower_sha=rt.tensor_hash(lower['F4'].policy));native_obs=list(capture.rows);capture.rows=[]
                canonical,_=system(upper['F4'],lower['F4'],inst,rt.tensor_hash(lower['F4'].policy),{})
                common_obs=list(capture.rows)
            finally:upper['F4'].policy=original_policy
            check_result(inst,native)
            equal=schedule_signature(native)==schedule_signature(canonical) and native_obs==common_obs
            row=dict(seed=seed,instance=inst.id,equivalent=equal,native_Cmax=native['Cmax'],canonical_Cmax=canonical['Cmax'],observations_actions_equal=native_obs==common_obs)
            equivalence.append(row)
            save(OUT/f'equivalence/{seed}/{inst.id}.json.gz',dict(audit=row,native=native,canonical=canonical,native_observations=native_obs,canonical_observations=common_obs))
            dump(OUT/'executor_equivalence.json',equivalence)
            if not equal:raise ValueError('Executor incompatibility: stop actor attribution')
        combinations=[('grid',u,l) for u,l in product(VERSIONS,repeat=2)]
        combinations += [('upper_stage',u,'F4') for u in upper if '_' in u]
        combinations += [('lower_initial','F4',l) for l in lower if '_' in l]
        for kind,u,l in combinations:
            for inst in bank:
                result,utrace=system(upper[u],lower[l],inst,rt.tensor_hash(lower[l].policy),{k:upper[k] for k in VERSIONS})
                replay,ltrace=lower_replay(inst,schedule_from_dict(result['schedule']).assignments,lower[l],{k:lower[k] for k in VERSIONS})
                if schedule_signature(result)!=schedule_signature(replay):raise ValueError('Final-factory replay differs; stop attribution')
                analysis=schedule_analysis(inst,result)
                row=dict(kind=kind,seed=seed,upper=u,lower=l,instance=inst.id,Cmax=result['Cmax'],legal=True,
                    START=sum(r['action']!=0 for r in ltrace),PASS=sum(r['action']==0 for r in ltrace),
                    WAIT=sum(r['next_time']>r['time'] for r in ltrace),
                    ECF_agreement=sum(r['ecf_agree'] for r in utrace)/len(utrace),
                    ECF_ambiguous_agreement=sum(r['ecf_agree'] for r in utrace if r['legal_count']>1)/max(1,sum(r['legal_count']>1 for r in utrace)),
                    **{k:v for k,v in analysis.items() if k not in ('critical_chain','stages')})
                for layer,trace in [('upper',utrace),('lower',ltrace)]:
                    active=[r for r in trace if r['legal_count']>1]
                    row[layer+'_active_states']=len(active)
                    row[layer+'_entropy']=float(np.mean([r['entropy'] for r in active])) if active else 0.
                    row[layer+'_maxprob']=float(np.mean([r['max_probability'] for r in active])) if active else 1.
                    for name in VERSIONS:
                        row[layer+'_change_vs_'+name]=float(np.mean([r['peers'][name]['changed'] for r in active])) if active else 0.
                chosen=Counter(r['factory'] for r in utrace)
                row['largest_factory_share']=max(chosen.values())/len(utrace)
                cases.append(row)
                save(OUT/f'cases/{kind}/{seed}/{u}__{l}/{inst.id}.json.gz',dict(summary=row,result=result,upper_behavior=utrace,lower_behavior=ltrace,analysis=analysis))
                csvwrite(OUT/'per_instance_results.csv',cases)
            print(f'COMPLETE {seed} {kind} {u}/{l}',flush=True)
    for r in all_models:
        if sha256(ROOT/r['path'])!=r['sha256']:raise ValueError('Model file changed')
    for r in inventory:
        if sha256(ROOT/r['path'])!=r['sha256']:raise ValueError('Validation changed')
    dump(OUT/'models_sha.json',all_models);dump(OUT/'validation_sources.json',inventory)
    dump(OUT/'execution_complete.json',dict(cases=len(cases),legal=len(cases),equivalence=len(equivalence),all_equivalent=True,
         seconds=time.perf_counter()-start,models_unchanged=True,validation_unchanged=True,formal_test_used=False,training_performed=False))


if __name__=='__main__':
    try:
        with torch.inference_mode():run()
    except BaseException:
        OUT.mkdir(parents=True,exist_ok=True);dump(OUT/'error.json',dict(traceback=traceback.format_exc()));raise
