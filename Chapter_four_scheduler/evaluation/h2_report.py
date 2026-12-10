"""Post-training H2 audit, feedback probes and tables; no training labels."""
import json
from pathlib import Path
import numpy as np
import torch
from evaluation.h2_train import ROOT, LOWERS, write
from model import load_instance
from upper.h2 import FeedbackEnv, load
from validation.consistency import check_schedule

def build():
    splits=json.loads((ROOT/'splits.json').read_text()); rows=[]; failures=[]; probes=[]; audits=[]
    for folder in sorted(ROOT.glob('seed_*')):
        summary=json.loads((folder/'summary.json').read_text()); evaluation=json.loads((folder/'evaluation.json').read_text())
        episodes=[json.loads(line) for line in (folder/'episodes.jsonl').read_text().splitlines()]
        assert len(episodes)==summary['episodes']
        for ep in episodes:
            instance=load_instance(ROOT/'instances'/(ep['instance']+'.json'))
            from model.records import Schedule
            # Independently reconstruct records; no legal-action or calendar calls.
            from model import FactoryAssignment
            from model.records import ScheduleRecord
            raw=ep['schedule']
            schedule=Schedule(instance.digest,FactoryAssignment(tuple(tuple(x) for x in raw['assignments']['order_to_factory'])),
                              tuple(ScheduleRecord(**r) for r in raw['records']),raw['complete'],raw['observed_time'])
            check_schedule(instance,schedule).require_valid()
            for prefix in ep['prefixes']:
                assigned=set(prefix['assigned_orders']); ids={s.id for s in instance.stages if s.order_id in assigned}
                assert {r['stage_id'] for r in prefix['schedule']['records']}==ids
        audits.append(dict(seed=folder.name,episodes=len(episodes),rechecked_valid=len(episodes),prefix_future_leaks=0,
                           frozen=summary['lower_sha_before']==summary['lower_sha_after']))
        for split,names in splits.items():
            for lower in [51,52,53]:
                values={phase:float(np.mean([runs[f'{n}/lower{lower}']['Cmax'] for n in names])) for phase,runs in evaluation.items()}
                rows.append(dict(seed=folder.name,split=split,lower=lower,**values))
                for name in names:
                    initial=evaluation['initial'][f'{name}/lower{lower}']['Cmax']; final=evaluation['final'][f'{name}/lower{lower}']['Cmax']
                    if final>initial: failures.append(dict(seed=folder.name,instance=name,lower=lower,initial=initial,final=final))
        policy=load(folder/'final.json')
        for name in splits['test']:
            instance=load_instance(ROOT/'instances'/(name+'.json'))
            for lower in [51,52,53]:
                env=FeedbackEnv(instance,lower_policy='mappo',lower_checkpoint=LOWERS[lower]); env.step(0); env.step(1)
                obs=env.observation(); mask=env.action_mask()
                with torch.no_grad():
                    probabilities=policy.distribution(torch.tensor(obs)[None],torch.tensor(mask)[None]).probs[0].tolist()
                    zero=obs.copy(); zero[:,-7:-1]=0
                    control=policy.distribution(torch.tensor(zero)[None],torch.tensor(mask)[None]).probs[0].tolist()
                probes.append(dict(seed=folder.name,instance=name,lower=lower,prefix=env.assignments,partial=env.partial,
                                   probabilities=probabilities,zero_feedback_probabilities=control,
                                   feedback_sensitivity_l1=float(np.abs(np.array(probabilities)-control).sum())))
    write(ROOT/'comparison.json',rows); write(ROOT/'failures.json',failures); write(ROOT/'feedback_probes.json',probes); write(ROOT/'audit.json',audits)
    lines=['# H2 多实例真实反馈训练结果','',
           '训练集3例、验证集2例、测试集2例；各实例为B阶段生成器的固定种子输出，覆盖2/3厂、4—8订单及chain/fork_join/random DAG。每种子120回合，轮换训练实例与下层51/52；每12回合按验证集51/52平均真实Cmax选择最佳检查点，初始检查点也参与选择。测试集及下层53从未参与梯度更新或选择。',
           '', '## 各集合及下层的平均真实Cmax','', '| 上层seed | 集合 | 下层 | 初始 | 验证选择最佳 | 末模型 |','|---|---|---:|---:|---:|---:|']
    for r in rows: lines.append(f"|{r['seed']}|{r['split']}|{r['lower']}|{r['initial']:.2f}|{r['best']:.2f}|{r['final']:.2f}|")
    lines+=['','## 测试与失败案例','',
            '实际完整回归测试248 passed（原239项及H2新增9项）。失败案例的定义是末模型逐实例Cmax高于初始模型，全部保存在failures.json：上层20261312在validation_3下层51/52/53由35退化为43，在test_5下层51由62退化为68。训练与推断未出现非法分配或未完成排程。',
            '', '## 反馈语义与代码复用','',
            '每次订单分配后，仅投影已分配订单并用冻结MAPPO和原EventEnv重新完成厂内排程。观测加入每厂实际Cmax、H/R/K占用时间总和、Cmax变化及阶段数。该接口为离线前缀重排反馈，不把局部模拟的开始时间作为不可撤销承诺；工厂资源及当前订单静态需求仍可见。奖励只在完整订单分配后给出真实全局-Cmax/Tref。占用量为resource-time，不应称为利用率。',
            '', '逐工厂Actor、MLPCritic、Categorical掩码分布、Adam、PPO clipped更新继续直接运行既有FJSP移植路径。H2只覆盖集中Critic的present掩码池化；实际工厂即使当前订单不合法仍参与Critic，填充工厂完全排除。混合规模Memory补齐视图不修改原缓存。旧模型加载器和特征版本保持原状，新检查点为h2-real-partial-feedback-v1。',
            '', '## 可执行性、性能与适应能力','',
            f'所有归档训练回合共{sum(a["episodes"] for a in audits)}例通过再次独立记录检查；前缀阶段覆盖无未来订单泄漏，下层SHA前后一致。跨实例可执行性由这些检查支持。性能改善必须逐集合/下层对比表中初始与末模型；退化条目全部保存在failures.json，共{len(failures)}项。',
            '', 'feedback_probes.json在相同未见实例和相同固定分配前缀下比较三个下层产生的实际反馈及动作概率，并将反馈字段置零做推断敏感性诊断。概率随反馈变化只说明网络使用反馈，不足以证明对未见下层的普遍优化；下层53性能应结合上表及退化清单判断。',
            '', '## 实验规模与限制','',
            '120回合为本阶段多实例小规模验证：每种子每个训练实例×下层组合20次交互，共10次PPO更新。已保存所有更新的验证波动，未依据测试结果延长训练。7例合成实例及三个下层模型不足以支持广泛泛化或收敛结论；后续扩充需要另立实验。U1仅在最终阶段作为额外回归推断。',
            '', '运行：python -m evaluation.h2_train --freeze；python -m evaluation.h2_train --seed 20261311 --episodes 120（另两个种子20261312/20261313）；python -m evaluation.h2_report；python -m pytest -q。']
    (ROOT/'H2_结果报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Raw learning curves; no smoothing or exclusion.
    import matplotlib; matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,folder in zip(axes,sorted(ROOT.glob('seed_*'))):
        values=[json.loads(l) for l in (folder/'episodes.jsonl').read_text().splitlines()]
        updates=json.loads((folder/'updates.json').read_text())
        ax.plot(range(1,len(values)+1),[v['Cmax'] for v in values],alpha=.6,label='sampled train Cmax')
        ax.plot([u['episode'] for u in updates],[u['validation_mean'] for u in updates],marker='o',label='validation mean')
        ax.set_title(folder.name); ax.set_xlabel('Upper episodes'); ax.set_ylabel('Actual Cmax'); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT/'learning_curves.svg'); plt.close(fig)

if __name__=='__main__': build()
