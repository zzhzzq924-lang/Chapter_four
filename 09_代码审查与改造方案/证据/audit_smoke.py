from __future__ import annotations

import importlib.metadata as md
import importlib.util
import json
import os
import random
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
os.environ['MPLBACKEND'] = 'Agg'
BASE=Path(r'D:\河海研究生\大论文\第四章\代码\参考代码')
WORK=Path(__file__).resolve().parent
kind=sys.argv[1]
root=BASE/f'{kind}-main'/f'{kind}-main'
sys.path.insert(0,str(root))
results=[]

def record(name, fn):
    try:
        result=fn()
        results.append({'test':name,'status':'EXECUTED','result':result})
    except Exception as exc:
        results.append({'test':name,'status':'ERROR','exception':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})

def flex_tests():
    from hrcStation import Human,Robot,Productt,HrcStation
    def station(times,pred):
        p=Productt('tiny');p.set_jobs({i:1 for i in range(len(times))},pred)
        s=HrcStation();s.set_operator_product_Time([Human('H')],[Robot('R')],[p],[times]);return s
    def schedule():
        s=station([[4,9999,9999],[9999,9999,3],[9999,5,9999],[2,3,9999]],[[],[0],[1],[]])
        rows,t=s.decoding_MSOS([0,2,1,0],[0,1,2,3])
        return {'schedule':rows,'cmax':s.calculate_fitness([0,2,1,0],[0,1,2,3]),'joint_same_interval':t[0][0][1]==t[0][1][1] and t[1][0][1]==t[1][1][1]}
    record('Flex_four_modes_and_stage_release',schedule)
    def dag():
        s=station([[2,9999,9999],[9999,3,9999],[9999,9999,1]],[[],[],[0,1]])
        random.seed(0);ms,order=s.random_MSOS();rows,_=s.decoding_MSOS(ms,order)
        end={r[0]:r[5] for r in rows};start={r[0]:r[4] for r in rows}
        return {'order':order,'schedule':rows,'join_after_all':start[2]>=max(end[0],end[1])}
    record('Flex_DAG_join',dag)
    def tiny_ga():
        s=station([[4,9999,9999],[9999,9999,3],[9999,5,9999],[2,3,9999]],[[],[0],[1],[]])
        random.seed(7)
        best,chs,fitness,log=s.GA(pop_size=8,p_crossover=0.5,p_cross_machine=0.5,p_mutation=0.2,p_mutation_machine=0.5,max_iteration=2,tSize=2)
        return {'best':best,'iterations':len(log),'population_memory':len(chs)}
    record('Flex_GA_2_iterations',tiny_ga)
    s=station([[1,9999,9999]],[[]])
    record('Flex_gap_insertion',lambda:{'actual':s.insert_operator([0,10],[2,12],3,2),'expected_earliest_start':2})
    def bad_order():
        s=station([[4,9999,9999],[9999,2,9999]],[[],[0]])
        rows,_=s.decoding_MSOS([0,1],[1,0]);byid={r[0]:r for r in rows}
        return {'schedule':rows,'precedence_satisfied':byid[1][4]>=byid[0][5]}
    record('Flex_decoder_invalid_OS',bad_order)
    record('Flex_horizon_9999',lambda:s.insert_operator([0],[2],9999,2))
    sys.path.insert(0,str(root/'comparison'/'ortools'))
    from flexhrc import flexhrc
    record('Flex_CP_single_alternative_joint',lambda:flexhrc([[[(3,2)]],[[(3,2)]]],1,1))

def fjsp_tests():
    import torch
    from env.fjsp_env import FJSPEnv
    import PPO_model
    torch.set_num_threads(1)
    class Tiny:
        def get_case(self,i=0):return ['2 2\n','2 1 1 3 1 2 2\n','1 2 1 2 2 4\n','\n'],2,2
    config=json.loads((root/'config.json').read_text())
    ep=config['env_paras']|{'batch_size':1,'num_jobs':2,'num_mas':2,'device':torch.device('cpu')}
    mp=config['model_paras']|{'device':torch.device('cpu')}
    mp['actor_in_dim']=2*(mp['out_size_ma']+mp['out_size_ope']);mp['critic_in_dim']=mp['out_size_ma']+mp['out_size_ope']
    def rollout():
        random.seed(1);torch.manual_seed(1);env=FJSPEnv(Tiny(),ep);model=PPO_model.HGNNScheduler(mp);mem=PPO_model.Memory();rewards=[];events=[]
        with torch.no_grad():
            for i in range(20):
                a=model.act(env.state,mem,env.done_batch,flag_sample=False,flag_train=False)
                state,reward,done,_=env.step(a);rewards.append(reward.tolist());events.append(env.time.tolist())
                if done.all():break
        return {'steps':i+1,'done':done.tolist(),'makespan':env.makespan_batch.tolist(),'gantt_valid':env.validate_gantt()[0],'times':events,'rewards':rewards,'schedule':env.schedules_batch.tolist(),'loaded_checkpoint':False,'training_updates':0}
    record('FJSP_HGNN_PPO_policy_random_weight_rollout',rollout)

def jsl_tests():
    from job_shop_lib import JobShopInstance,Operation
    from job_shop_lib.constraint_programming import ORToolsSolver
    from job_shop_lib.dispatching.rules import DispatchingRuleSolver
    from job_shop_lib.visualization.gantt import plot_gantt_chart
    def cp():
        instance=JobShopInstance([[Operation(0,3),Operation(1,2)],[Operation(1,2),Operation(0,1)]],name='tiny')
        sol=ORToolsSolver(max_time_in_seconds=3)(instance);fig,ax=plot_gantt_chart(sol);fig.savefig(WORK/'jsl_smoke_gantt.png');return {'makespan':sol.makespan(),'metadata':sol.metadata,'complete':sol.is_complete()}
    record('JSL_CP_classic_and_Gantt',cp)
    record('JSL_CP_flexible_machine',lambda:ORToolsSolver(max_time_in_seconds=2)(JobShopInstance([[Operation([0,1],3)]])))
    def dispatch():
        instance=JobShopInstance([[Operation([0,1],3)],[Operation(1,2)]])
        sol=DispatchingRuleSolver()(instance);return {'makespan':sol.makespan(),'complete':sol.is_complete()}
    record('JSL_dispatch_flexible',dispatch)
    def envroll():
        from job_shop_lib.graphs import build_resource_task_graph
        from job_shop_lib.reinforcement_learning import SingleJobShopGraphEnv
        ins=JobShopInstance([[Operation([0,1],3)],[Operation(1,2)]])
        env=SingleJobShopGraphEnv(build_resource_task_graph(ins),['duration','is_ready'],ready_operations_filter=None)
        obs,info=env.reset(seed=0);rew=0;count=0
        while info['available_operations_with_ids']:
            op,m,j=info['available_operations_with_ids'][0];obs,r,done,truncated,info=env.step((j,m));rew+=r;count+=1
            if done:break
        return {'steps':count,'done':done,'reward_sum':rew,'makespan':env.current_makespan(),'keys':list(obs)}
    record('JSL_Gymnasium_graph_rollout',envroll)

record('imports_and_tests',{'FlexHRCA':flex_tests,'FJSP-GNN-DRL':fjsp_tests,'job_shop_lib':jsl_tests}[kind])
versions={}
for name in ['torch','numpy','scipy','matplotlib','pandas','gym','gymnasium','ortools','pytest','rl4co']:
    try:versions[name]=md.version(name)
    except md.PackageNotFoundError:versions[name]='MISSING'
report={'project':kind,'root':str(root),'python':sys.version,'versions':versions,'results':results}
(WORK/f'smoke_{kind}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True,indent=2,default=str))
