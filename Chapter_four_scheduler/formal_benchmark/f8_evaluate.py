"""F8 five-method evaluation: sealed two-seed selections, no baseline reruns."""
from pathlib import Path
import csv,json,time
import numpy as np
from .f7_data import ROOT,OUT as F7_OUT,write
from .f7_report import f6
from .f7_runtime import upper_rollout,FactoryCache,tensor_hash
from .f8_config import SEEDS
from .f8_pipeline import freeze_protocol,selected_system
from .unified import sha256,check_result
from .common import schedule_from_dict
from evaluation.metrics import compute_metrics

METHODS=("GA","DE","CDR3","F4 PPO-MAPPO","F8 PPO-MAPPO")
def case_path(root,a,s,key):
    return Path(root)/"test/cases"/a/(str(s) if s is not None else "deterministic")/(key+".json.gz")

def _historical_hashes():
    old=json.loads((F7_OUT/"protocol.json").read_text(encoding="utf8"))
    return {k.replace(chr(92),"/"):v for k,v in old["historical_integrity"].items()}

def _check_identity(obj,a,s,key,protocol_sha):
    if (obj["algorithm"],obj["seed"],obj["instance"],obj["protocol_sha"])!=(a,s,key,protocol_sha):
        raise ValueError("F8 case identity/protocol mismatch")

def evaluate_f8(root):
    root=Path(root);protocol_sha=freeze_protocol(root)
    systems={s:selected_system(root,s,protocol_sha) for s in SEEDS}
    # Only after both selections are frozen may the test bank be opened.
    bank=f6.f5.test_bank();start=time.perf_counter();history=_historical_hashes();total=0;new=0;case_hashes={}
    if len(bank)!=18:raise ValueError("Expected 18 frozen test instances")
    for a in METHODS:
        for seed in ((None,) if a=="CDR3" else SEEDS):
            for key,instance in bank.items():
                p=case_path(root,a,seed,key)
                if a!=METHODS[-1]:
                    source=f6.dest(a,seed,key)
                    digest=sha256(source)
                    if history.get(source.relative_to(ROOT).as_posix())!=digest:
                        raise ValueError("Historical source changed: "+str(source))
                    obj=f6.read(source);f6.validate(obj,instance,a,seed)
                    expected=dict(algorithm=a,seed=seed,instance=key,protocol_sha=protocol_sha,
                        result=obj["result"],seconds=obj["solve_seconds"],timing_source=obj["timing_source"],
                        source_sha=digest)
                    if p.exists():
                        saved=f6.read(p);_check_identity(saved,a,seed,key,protocol_sha)
                        if saved!=expected:raise ValueError("Reused record changed")
                    else:f6.save(p,expected)
                else:
                    lower,upper,lower_sha,upper_sha=systems[seed]
                    if p.exists():
                        saved=f6.read(p);_check_identity(saved,a,seed,key,protocol_sha)
                        if (saved["lower_sha"],saved["upper_sha"])!=(lower_sha,upper_sha):
                            raise ValueError("F8 test model mismatch")
                        check_result(instance,saved["result"])
                    else:
                        before=tensor_hash(lower.policy);begin=time.perf_counter()
                        result=upper_rollout(upper,lower,instance,lower_sha,cache=FactoryCache(lower,lower_sha))
                        check_result(instance,result)
                        if tensor_hash(lower.policy)!=before:raise ValueError("Frozen lower changed")
                        f6.save(p,dict(algorithm=a,seed=seed,instance=key,protocol_sha=protocol_sha,
                            result=result,seconds=time.perf_counter()-begin,timing_source="F8 current",
                            lower_sha=lower_sha,upper_sha=upper_sha))
                    new+=1
                case_hashes[p.relative_to(root).as_posix()]=sha256(p)
                total+=1
    if total!=162 or new!=36:raise ValueError("Incomplete five-method evaluation")
    receipt=dict(protocol_sha=protocol_sha,total=total,new=new,historical=126,legal=total,
                 models={str(s):list(systems[s][2:]) for s in SEEDS},case_hashes=case_hashes,
                 seconds=time.perf_counter()-start)
    write(root/"evaluation_complete.json",receipt);return receipt

def csvwrite(path,rows):
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def report_f8(root):
    root=Path(root);protocol_sha=freeze_protocol(root)
    receipt=json.loads((root/"evaluation_complete.json").read_text(encoding="utf8"))
    systems={s:selected_system(root,s,protocol_sha) for s in SEEDS}
    if (receipt["protocol_sha"]!=protocol_sha or receipt["total"]!=162 or receipt["new"]!=36 or
        receipt["models"]!={str(s):list(systems[s][2:]) for s in SEEDS}):
        raise ValueError("Invalid evaluation receipt")
    bank=f6.f5.test_bank();rows=[]
    for a in METHODS:
        for s in ((None,) if a=="CDR3" else SEEDS):
            for key,inst in bank.items():
                p=case_path(root,a,s,key)
                if receipt['case_hashes'].get(p.relative_to(root).as_posix())!=sha256(p):raise ValueError('Evaluation case changed')
                obj=f6.read(p);_check_identity(obj,a,s,key,protocol_sha)
                r=obj["result"];c=check_result(inst,r);m=compute_metrics(inst,schedule_from_dict(r["schedule"]))
                rows.append(dict(algorithm=a,seed=s if s is not None else "deterministic",instance=key,
                    size="4-5" if len(inst.orders)<=5 else "6" if len(inst.orders)==6 else "7-8",
                    Cmax=c,HR_wait=m.W_HR,worker_utilization=m.U_H,robot_utilization=m.U_R,
                    seconds=obj["seconds"],timing_source=obj["timing_source"],legal=True))
    if len(rows)!=162:raise ValueError("Wrong report record count")
    csvwrite(root/"per_instance_seed_results.csv",rows)
    metrics=("Cmax","HR_wait","worker_utilization","robot_utilization","seconds")
    means=[dict(algorithm=a,instance=key,size=next(r["size"] for r in rows if r["instance"]==key),
                **{m:float(np.mean([r[m] for r in rows if r["algorithm"]==a and r["instance"]==key])) for m in metrics})
           for a in METHODS for key in bank]
    csvwrite(root/"per_instance_mean.csv",means)
    def summarise(a,rs):
        return dict(algorithm=a,n_instances=len(rs),mean_Cmax=float(np.mean([r["Cmax"] for r in rs])),
                    std_Cmax=float(np.std([r["Cmax"] for r in rs])),
                    **{m:float(np.mean([r[m] for r in rs])) for m in metrics[1:]},legal_rate=1.)
    main=[summarise(a,[r for r in means if r["algorithm"]==a]) for a in METHODS]
    csvwrite(root/"main_five_comparison.csv",main)
    csvwrite(root/"by_size.csv",[dict(size=z,**summarise(a,[r for r in means if r["algorithm"]==a and r["size"]==z])) for z in ("4-5","6","7-8") for a in METHODS])
    csvwrite(root/"per_seed.csv",[dict(seed=s,**summarise(a,[r for r in rows if r["algorithm"]==a and r["seed"]==s])) for a in METHODS if a!="CDR3" for s in SEEDS])
    lookup={(r["algorithm"],r["instance"]):r["Cmax"] for r in means};pairs=[]
    for ref in METHODS[:-1]:
        diffs=[lookup[METHODS[-1],k]-lookup[ref,k] for k in bank]
        old=next(r["mean_Cmax"] for r in main if r["algorithm"]==ref)
        pairs.append(dict(reference=ref,improvement_pct=(old-main[-1]["mean_Cmax"])/old*100,
                          wins=sum(x<0 for x in diffs),ties=sum(x==0 for x in diffs),losses=sum(x>0 for x in diffs)))
    csvwrite(root/"pairwise_comparison.csv",pairs)
    csvwrite(root/'F4_vs_F8.csv',[dict(instance=k,F4=lookup['F4 PPO-MAPPO',k],F8=lookup[METHODS[-1],k],
        improvement_pct=(lookup['F4 PPO-MAPPO',k]-lookup[METHODS[-1],k])/lookup['F4 PPO-MAPPO',k]*100) for k in bank])
    csvwrite(root/'timing.csv',[dict(algorithm=a,mean_seconds=float(np.mean([r['seconds'] for r in rows if r['algorithm']==a])),
        source=next(r['timing_source'] for r in rows if r['algorithm']==a)) for a in METHODS])
    lower={s:json.loads((root/"lower"/str(s)/"complete.json").read_text(encoding="utf8")) for s in SEEDS}
    upper={s:json.loads((root/"upper"/str(s)/"rl/complete.json").read_text(encoding="utf8")) for s in SEEDS}
    bc={s:json.loads((root/"upper"/str(s)/"bc/pretrain_complete.json").read_text(encoding="utf8")) for s in SEEDS}
    critic={s:json.loads((root/"critic"/str(s)/"complete.json").read_text(encoding="utf8")) for s in SEEDS}
    rewards=[];audits=[]
    for s in SEEDS:
        for layer,state in (("lower",lower[s]),("upper",upper[s])):
            rewards.append(dict(seed=s,layer=layer,episodes=len(state["logs"]),
                max_telescope_error=max(r["reward_audit"]["error"] for r in state["logs"])))
            audits.append(dict(seed=s,layer=layer,updates=state["updates"]))
    write(root/"reward_telescoping_audit.json",rewards);write(root/"gae_audit.json",audits)
    plots(root,means,main,lower,upper,bc,critic,list(bank))
    summary=dict(main=main,pairwise=pairs,records=162,legal=162)
    write(root/"summary.json",summary)
    lines=["# F8 五算法完整对比报告","","|算法|平均Cmax|18实例标准差|合法率|","|---|---:|---:|---:|"]
    for row in main:lines.append(f"|{row['algorithm']}|{row['mean_Cmax']:.3f}|{row['std_Cmax']:.3f}|100%|")
    for row in pairs:lines.append(f"- F8相对{row['reference']}：改善{row['improvement_pct']:.2f}%，胜/平/负{row['wins']}/{row['ties']}/{row['losses']}。")
    for s in SEEDS:
        lines.append(f"- Seed {s}: Critic best epoch={critic[s]['best_epoch']}; 下层物理步={lower[s]['actual_physical']}，更新={len(lower[s]['updates'])}，最佳点={lower[s]['best_point']}；BC最佳轮={bc[s]['best_epoch']}；上层回合={upper[s]['episodes']}，最佳点={upper[s]['best_point']}。")
    lines.append("126条历史记录仅复核复用，36条F8新排程。原F2测试集已查看，仅作阶段性比较；历史计时来源不同，不声称精确加速比。")
    (root/"F8_完整实验报告.md").write_text(chr(10).join(lines)+chr(10),encoding="utf8")
    return summary

def plots(root,means,main,lower,upper,bc,critic,keys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=root/"figures";dest.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(dest/(name+".svg"));fig.savefig(dest/(name+".png"),dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));ax.bar(METHODS,[r["mean_Cmax"] for r in main]);ax.tick_params(axis="x",rotation=20);ax.set_ylabel("Mean Cmax");save(fig,"five_cmax")
    fig,ax=plt.subplots(figsize=(12,5))
    for a in METHODS:ax.plot(range(18),[next(r["Cmax"] for r in means if r["algorithm"]==a and r["instance"]==k) for k in keys],label=a)
    ax.set_xticks(range(18),keys,rotation=65,fontsize=7);ax.legend();save(fig,"per_instance")
    fig,ax=plt.subplots()
    for a in METHODS:ax.plot(["4-5","6","7-8"],[np.mean([r["Cmax"] for r in means if r["algorithm"]==a and r["size"]==z]) for z in ("4-5","6","7-8")],marker="o",label=a)
    ax.legend();save(fig,"by_size")
    for name,states,x,y in (("lower",lower,"point","mean"),("upper",upper,"episode","mean"),("upper_bc",bc,"epoch","mean"),("critic",critic,"epoch","mse")):
        fig,ax=plt.subplots(figsize=(8,4))
        for s in SEEDS:ax.plot([r[x] for r in states[s]["validation"]],[r[y] for r in states[s]["validation"]],marker="o",label=str(s))
        ax.legend();ax.set_xlabel(x);ax.set_ylabel("MSE" if name=="critic" else "Validation Cmax");save(fig,name+"_convergence")
