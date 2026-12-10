"""Independent record audit and unfiltered H3 comparisons."""
import json
from pathlib import Path
import numpy as np
from evaluation.h3 import ROOT, inst, splits
from evaluation.h2_train import write
from model import Instance, FactoryAssignment
from model.records import Schedule, ScheduleRecord
from validation.consistency import check_schedule

def check(instance,record):
    raw=record['schedule']
    schedule=Schedule(raw['instance_digest'],FactoryAssignment(tuple(tuple(p) for p in raw['assignments']['order_to_factory'])),
                      tuple(ScheduleRecord(**r) for r in raw['records']),raw['complete'],raw['observed_time'])
    checked=check_schedule(instance,schedule).require_valid()
    assert checked.Cmax==record['Cmax']

def build():
    rows=[]; failures=[]; audited=[]
    for folder in sorted(ROOT.glob('seed_*')):
        summary=json.loads((folder/'summary.json').read_text()); count=0; frozen=[]
        for stage in ['A','B','B_control','C']:
            stage_dir=folder/stage; audit=json.loads((stage_dir/'audit.json').read_text())
            key='lower' if stage in ['A','C'] else 'upper'
            assert audit[f'frozen_{key}_before']==audit[f'frozen_{key}_after']; frozen.append(audit)
            for line in (stage_dir/'episodes.jsonl').read_text().splitlines():
                record=json.loads(line); instance=Instance.from_dict(record['subinstance']) if stage.startswith('B') else inst(record['instance'])
                check(instance,record); count+=1
        protocol=json.loads((folder/'protocol.json').read_text())
        def weight_delta(left,right):
            a=json.loads(Path(left).read_text())['state_dict']; b=json.loads(Path(right).read_text())['state_dict']
            return float(np.sqrt(sum(np.square(np.asarray(a[k])-np.asarray(b[k])).sum() for k in a)))
        for stage,audit in zip(['A','B','B_control','C'],frozen):
            start=protocol['upper_initial'] if stage=='A' else (folder/'A/best.json' if stage=='C' else protocol['lower_initial'])
            audit['selected_parameter_delta']=weight_delta(start,folder/stage/'best.json')
            audit['final_parameter_delta']=weight_delta(start,folder/stage/'final.json')
        initial=json.loads((folder/'evaluation/initial.json').read_text())
        for path in sorted((folder/'evaluation').glob('*.json')):
            runs=json.loads(path.read_text()); arm=path.stem
            for name,record in runs.items():
                check(inst(name),record)
                if record['Cmax']>initial[name]['Cmax']: failures.append(dict(seed=folder.name,arm=arm,instance=name,initial=initial[name]['Cmax'],Cmax=record['Cmax']))
            for split,names in splits().items():
                rows.append(dict(seed=folder.name,arm=arm,split=split,mean_Cmax=float(np.mean([runs[n]['Cmax'] for n in names]))))
        audited.append(dict(seed=folder.name,training_episodes_rechecked=count,stage_audits=frozen,
                            evaluations_rechecked=10*7,initial_hashes_unchanged=summary['initial_hashes']==summary['initial_hashes_after']))
    write(ROOT/'comparison.json',rows); write(ROOT/'failures.json',failures); write(ROOT/'audit.json',audited)
    lines=['# H3 上下层受控交替优化','',
           '基于H2固定划分：3训练/2验证/2测试实例。三个随机种子20261411/12/13分别从对应H2验证选择的上层best模型开始，统一下层初始为RP1 seed51。不是分别给三个下层编号训练三套上层。每个种子执行一轮A24上层回合→B24厂内下层回合→C24上层回合；另有B_control24厂内回合作为仅更新下层对照，共288个训练回合。厂内回合和完整分配回合不能等量解释为相同算力预算。',
           '', '## 真实反馈差异诊断','',
           'H2原固定O1/F1、O2/F2探针在三个下层上反馈一致，置零敏感性不能证明识别下层能力。H3在训练实例扫描15个共同分配前缀，12个有真实反馈差异。train_0将前两个订单都分到F2时，51/52/53的F2 Cmax分别为70/62/62，工人占用36/42/40，机器人42/44/44，工作站76/84/82；同一上层模型选择F1的概率为0.51179/0.51482/0.51390。差异存在但概率响应很小。完整阶段依据见prefix_diagnostics.json。没有必要输入seed或新增模型身份特征。',
           '', '## 冻结与模型切换','',
           'A冻结原下层，只更新上层；B冻结A验证最佳上层，使用该上层与当前冻结下层真实执行的订单分配投影厂内实例，更新QualityMAPPO；C冻结B验证最佳下层，再更新A最佳上层。每次PPO update完毕后才切换权重。B_control独立从原下层开始，以初始上层分配训练，避免把A产生的数据称为独立下层对照。',
           '', '沿用既有PPO.update、Adam、FJSP MLPActor/MLPCritic、反馈环境与事件内核。每阶段新建Adam并加载策略参数，未恢复H2优化器状态；所有更新均是既有裁剪PPO路径。每12回合验证一次，阶段初始模型也参与选择，按2个验证实例平均全局Cmax严格下降选择、同分保留最早。正式测试使用这套预定选择规则，测试在全部阶段结束后运行。',
           '', '## 全局Cmax比较（平均）','', '|种子|系统|训练集|验证集|测试集|','|---|---|---:|---:|---:|']
    for seed in sorted({r['seed'] for r in rows}):
        for arm in ['initial','upper_best','upper_final','lower_only_best','lower_only_final','AB_best','AB_final','alternating_best','alternating_final','all_last_diagnostic']:
            vals={r['split']:r['mean_Cmax'] for r in rows if r['seed']==seed and r['arm']==arm}
            lines.append(f"|{seed}|{arm}|{vals['train']:.2f}|{vals['validation']:.2f}|{vals['test']:.2f}|")
    lines+=['', '## 本轮是否证明交替收益','',
            '按事先固定的验证选择规则，三个种子的alternating_best测试均值分别为108/102/101，与initial完全相同；本轮未证明额外的正式交替优化收益。A阶段三个最佳模型都回退到初始，因此B与B_control使用相同上层和相同随机种子，结果一致。只有中间种子的B最佳权重发生切换，验证均值54.5降到53.5，测试仍为102；C最佳仍回退到阶段初始。',
            '', '末模型诊断测试均值为92/101.5/91，虽低于初始，但种子1和3验证退化，不能事后依据测试把末模型改称正式选择结果。可见机制已执行、参数确实更新，选择规则却未支持双层交替带来稳定收益。需要更充分的训练或更合适的验证覆盖才能继续判断，当前不扩大到第二轮追逐测试结果。',
            '', '## 验证选择的参数切换','', '|种子|阶段|最佳模型相对阶段起点参数变化L2|末模型变化L2|','|---|---|---:|---:|']
    for row in audited:
        for stage,a in zip(['A','B','B_control','C'],row['stage_audits']):
            lines.append(f"|{row['seed']}|{stage}|{a['selected_parameter_delta']:.6f}|{a['final_parameter_delta']:.6f}|")
    lines+=['', 'alternating_final表示C末上层+B验证选择下层，这是C实际训练的反馈环境。all_last_diagnostic表示C末上层+B末下层的额外组合诊断，不是C实际训练环境，也不用于模型选择。AB表示B结束后尚未进行C的系统。',
            '', '## 约束与失败分析','', '完整回归测试252 passed（H2已有248项+H3新增4项），原始输出在pytest.txt。',
            f'独立重建并检查全部288个训练阶段记录及210个最终评估排程，未发现非法归属、未完成、DAG或资源冲突；每个冻结阶段的SHA校验通过。相对初始系统的逐实例退化共{len(failures)}条（包含不同系统臂的重复实例），全部在failures.json，不能只报平均改善。下层训练终局奖励仍为厂内-Cmax/Tref，各阶段选择和完整系统评价统一用真实全局Cmax；局部奖励未直接针对瓶颈工厂优化，因此下层局部变化可能不转化成系统收益。',
            '', '一轮24回合/阶段只支持受控交替机制与短程收益的诊断，不能作为收敛或普遍优于单独更新的证明。best与final都完整归档，最佳检查点可能保留初始模型；应结合stage_audits中的真实参数变化及比较表判断是否有实质切换和收益。',
            '', '## 运行入口','',
            'python -m evaluation.h3 --diagnose；python -m evaluation.h3 --seed 20261411 --episodes 24（另两个种子20261412/13）；python -m evaluation.h3_report；python -m pytest -q。输出目录必须不存在已用protocol.json，以防追加混淆原始训练记录。']
    (ROOT/'H3_交替优化报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib; matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,folder in zip(axes,sorted(ROOT.glob('seed_*'))):
        for stage in ['A','B','B_control','C']:
            updates=json.loads((folder/stage/'updates.json').read_text())
            ax.plot([u['episode'] for u in updates],[u['validation_global_Cmax'] for u in updates],marker='o',label=stage)
        ax.set_title(folder.name); ax.set_xlabel('Stage-local training episodes'); ax.set_ylabel('Validation global Cmax'); ax.legend()
    fig.tight_layout();fig.savefig(ROOT/'stage_curves.svg');plt.close(fig)

if __name__=='__main__': build()
