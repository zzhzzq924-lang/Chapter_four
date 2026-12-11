"""RP5 blind tests only after six independent validation selections."""
import time
import torch
from model import FactoryAssignment
from .cross_stage_data import ROOT,OUT,RP3,SEEDS,prepare,test_bank
from .run_cross_stage_warmstart import ARMS,freeze,fixed_system
from .unified import read,write,append,sha256,check_result
from lower import quality_io as oldio,cross_warmstart_io as newio
from lower.quality import QualityStationEnv
from lower.cross_warmstart import WarmStationEnv
from allocation.coordinator import project_factory

def gate():
    cfg=freeze();models=[]
    for arm in ARMS:
        for seed in SEEDS:
            p=OUT/f'{arm}_{seed}';done=read(p/'complete.json');a=read(p/'audit.json')
            assert done['protocol_sha']==sha256(OUT/'protocol.json') and a['steps']>=6000
            assert a['optimizer_initial_state_entries']==0 and a['initial_hash']!=a['final_hash']
            assert min(a['checkpoints'],key=lambda r:r['mean_Cmax'])['point']==a['best_point']
            assert any(u['actor_delta']>0 and u['critic_delta']>0 for u in a['updates'])
            if arm==ARMS[1]:assert any(u['new_column_grad_max']>0 and u['new_column_norm']>0 for u in a['updates'])
            for n in ('initial','best','final'):assert sha256(p/(n+'.json'))==done[n+'_sha']
            models.append(dict(arm=arm,seed=seed,point=a['best_point'],sha=done['best_sha']))
    for seed in SEEDS:
        a=read(OUT/f'{ARMS[0]}_{seed}/audit.json');b=read(OUT/f'{ARMS[1]}_{seed}/audit.json')
        assert a['source_sha']==b['source_sha'] and a['checkpoints'][0]['mean_Cmax']==b['checkpoints'][0]['mean_Cmax']
    write(OUT/'selection_complete.json',dict(models=models,all6_complete=True,no_test_selection=True))

def evaluate():
    torch.set_num_threads(1);gate();data=prepare();bank=test_bank(evaluation=True)
    if (OUT/'test_runs.jsonl.gz').exists():raise FileExistsError('RP5 results already exist')
    t=time.perf_counter();hashes={};count=0
    for seed in SEEDS:
        for arm in ARMS:
            io=oldio if arm==ARMS[0] else newio;envclass=QualityStationEnv if arm==ARMS[0] else WarmStationEnv
            for which in ('best','final'):
                path=OUT/f'{arm}_{seed}/{which}.json';hashes[path.relative_to(ROOT).as_posix()]=sha256(path)
                policy=None
                for name,i in bank.items():
                    item=next(r for r in data['tests'] if r['id']==name)
                    for label,pairs in item['assignments'].items():
                        a=FactoryAssignment(tuple(tuple(v) for v in pairs))
                        if policy is None:
                            projected=next(project_factory(i,a,f.id) for f in i.factories if project_factory(i,a,f.id) is not None)
                            policy=io.load_policy(path,envclass(projected))
                        start=time.perf_counter();result=fixed_system(i,policy,a,arm);seconds=time.perf_counter()-start
                        check_result(i,result)
                        append(OUT/'test_runs.jsonl.gz',dict(arm=arm,seed=seed,checkpoint=which,instance=name,allocation=label,
                            seconds=seconds,Cmax=result['Cmax'],result=result));count+=1
                print(seed,arm,which,'complete',flush=True)
    prepare();assert all(sha256(ROOT/p)==h for p,h in hashes.items())
    write(OUT/'evaluation_audit.json',dict(systems=count,primary_systems=count//2,seconds=time.perf_counter()-t,
        SHA_before=hashes,SHA_after={p:sha256(ROOT/p) for p in hashes},illegal=0,incomplete=0,conflicts=0))
    feature_probe()
    from .cross_stage_report import build
    build()

def feature_probe():
    from .cross_stage_data import dataset,assignment
    result=[]
    for seed in SEEDS:
        vals=[];changes=0;count=0
        for name,i in dataset('validation').items():
            a=assignment(i,'round_robin')
            for f in i.factories:
                p=project_factory(i,a,f.id)
                if p is None:continue
                env=WarmStationEnv(p);policy=newio.load_policy(OUT/f'{ARMS[1]}_{seed}/best.json',env)
                while not env.terminated:
                    local,_,mask=env.observe();zero=local.copy();zero[:,31:]=0
                    with torch.no_grad():
                        pa=policy.distribution(torch.tensor(local)[None],torch.tensor(mask)[None]).probs
                        pb=policy.distribution(torch.tensor(zero)[None],torch.tensor(mask)[None]).probs
                    if mask.sum()>1:vals.append(float((pa-pb).abs().sum()));changes+=int(pa.argmax()!=pb.argmax());count+=1
                    env.step(int(pa.argmax()))
                env.result()
        result.append(dict(seed=seed,active=count,mean_probability_L1=sum(vals)/max(1,len(vals)),changed_argmax=changes,
                           interpretation='validation input sensitivity only, no ablated schedule score or model reselection'))
    write(OUT/'feature_use.json',result)
