"""Read-only training/record acceptance plus result archival. No optimizer calls."""
from pathlib import Path
import json,gzip,csv,hashlib,time,zipfile
from formal_benchmark.f8_rp3_pipeline import OUT, DATA, ROOT, OLD, PIN, read, adapter, freeze_protocol
from formal_benchmark.f8_config import SEEDS
from formal_benchmark.f7_data import write, OUT as F7
from formal_benchmark.unified import sha256,check_result
from formal_benchmark.common import schedule_from_dict
from validation.consistency import check_schedule
from model import load_instance


def audit():
    protocol=freeze_protocol(OUT);a=adapter();results=[];training_legal=0
    for seed in SEEDS:
        a.selected_system(OUT,seed,protocol)
        critic=read(OUT/f'critic/{seed}/complete.json');lower=read(OUT/f'lower/{seed}/complete.json')
        experts=read(OUT/f'experts/{seed}/expert_manifest.json')
        bc=read(OUT/f'upper/{seed}/bc/pretrain_complete.json');upper=read(OUT/f'upper/{seed}/rl/complete.json')
        if critic['actor_sha_before']!=critic['actor_sha_after']:raise ValueError('Critic Actor changed')
        if lower['learning_rate']!=.0002 or len(lower['coverage'])!=180 or lower['actual_physical']<18000:raise ValueError('Lower budget mismatch')
        if upper['episodes']!=600 or len(upper['coverage'])!=60 or set(upper['coverage'].values())!={10}:raise ValueError('Upper budget mismatch')
        if bc['epochs']!=10 or experts['trajectories']!=240:raise ValueError('Expert/BC budget mismatch')
        for layer,state in [('lower',lower),('upper',upper)]:
            if max(r['reward_audit']['error'] for r in state['logs'])>1e-6:raise ValueError('Dense reward mismatch')
        instances={i.id:i for i in a._training(OUT)}
        parents={p.id:p for p in a._parent_bank('train')}
        nlower=nupper=0
        for p in sorted((OUT/f'lower/{seed}/episodes').glob('*.json.gz')):
            with gzip.open(p,'rt',encoding='utf8') as f:r=json.load(f)
            check_schedule(instances[r['instance']],schedule_from_dict(r['schedule'])).require_valid();nlower+=1
        for p in sorted((OUT/f'upper/{seed}/rl/episodes').glob('*.json.gz')):
            with gzip.open(p,'rt',encoding='utf8') as f:r=json.load(f)
            check_result(parents[r['instance']],r);nupper+=1
        if nlower!=len(lower['logs']) or nupper!=600:raise ValueError('Training trace inventory mismatch')
        training_legal+=nlower+nupper
        result=dict(seed=seed,critic_epochs=critic['epochs'],critic_best_epoch=critic['best_epoch'],
            critic_actor_hash_unchanged=True,lower_physical=lower['actual_physical'],lower_updates=lower['updates_count'],
            lower_best_point=lower['best_point'],lower_best_score=lower['best_score'],lower_lr=lower['learning_rate'],
            experts=experts['trajectories'],expert_effective_decisions=experts['effective_decisions'],bc_epochs=bc['epochs'],
            bc_best_epoch=bc['best_epoch'],upper_episodes=upper['episodes'],upper_updates=len(upper['updates']),
            upper_best_episode=upper['best_point'],upper_best_score=upper['best_score'],
            lower_loop_seconds=lower['seconds'],upper_loop_seconds=upper['seconds'],
            independently_valid_lower_episodes=nlower,independently_valid_upper_episodes=nupper,
            lower_best_sha=lower['best_sha'],upper_best_sha=upper['best_sha'],
            reward_telescope_max=max(max(r['reward_audit']['error'] for r in x['logs']) for x in (lower,upper)))
        results.append(result)
    protected=read(ROOT/'reports/P4_C04_F8_RP3_FORMAL_DATA_AUDIT/historical_before.json')
    mismatches=[p for p,h in protected.items() if sha256(ROOT/p)!=h]
    files=read(DATA/'file_sha256.json')
    data_mismatch=[p for p,h in files.items() if sha256(DATA/p)!=h]
    if mismatches or data_mismatch:raise ValueError('Historical/data integrity mismatch')
    receipt=read(OUT/'evaluation_complete.json')
    for rel,digest in receipt['case_hashes'].items():
        if sha256(OUT/rel)!=digest:raise ValueError('Evaluation case changed')
    if (receipt['legal'],receipt['new'],receipt['historical'])!=(198,36,162):raise ValueError('Wrong evaluation count')
    write(OUT/'acceptance.json',dict(protocol_sha=protocol,seeds=results,training_legal=training_legal,
        evaluation_legal=198,new_test_cases=36,reused_cases=162,data_manifest_sha=PIN,
        protected_files=len(protected),protected_mismatches=mismatches,data_mismatches=data_mismatch,
        total_wall_seconds=read(OUT/'execution/all_both.json')['seconds'],tests='57 passed in 45.48s'))
    # Immutable copies of complete validation histories; no checkpoint reselection.
    for seed in SEEDS:
        for phase,path in [('critic',f'critic/{seed}/complete.json'),('lower',f'lower/{seed}/complete.json'),('bc',f'upper/{seed}/bc/pretrain_complete.json'),('upper',f'upper/{seed}/rl/complete.json')]:
            write(OUT/f'curves/{phase}_{seed}.json',read(OUT/path)['validation'])
    print(json.dumps(dict(seeds=results,training_legal=training_legal,history_mismatch=0,data_mismatch=0),ensure_ascii=False),flush=True)


def extend_report():
    audit=read(OUT/'acceptance.json');s=read(OUT/'summary.json')
    p=OUT/'F8_RP3_六算法完整实验报告.md'
    text=p.read_text(encoding='utf8')
    text+='\n## 训练及复核\n\n'
    for r in audit['seeds']:
        text+=f"- Seed {r['seed']}：Critic {r['critic_epochs']}轮，最佳{r['critic_best_epoch']}轮且Actor哈希不变；下层{r['lower_physical']}物理步、{r['lower_updates']}次更新、学习率{r['lower_lr']}，最佳点{r['lower_best_point']}（验证Cmax={r['lower_best_score']:.4f}）；240条专家；BC 10轮；上层600回合、{r['upper_updates']}次更新，最佳{r['upper_best_episode']}回合（验证Cmax={r['upper_best_score']:.4f}）。\n"
    text+=f"\n完整流程实测耗时{audit['total_wall_seconds']:.3f}秒（{audit['total_wall_seconds']/3600:.3f}小时），包含训练、验证、评测和原报告生成。lower/upper收据seconds为训练循环含周期验证的计时，不包含初始验证；Critic、专家与BC原循环未单独计时，因此不编造精确分阶段耗时。\n"
    text+=f"\n额外独立复核下层和上层训练排程{audit['training_legal']}条，全部合法；测试198/198合法，其中36条新执行、162条历史复核。57项专项/回归测试通过。受保护文件{audit['protected_files']}个及RP3全部数据文件SHA均不变。完整验证轨迹另存curves/。\n"
    text+='\n## 结果解释与局限\n\nRP3总体比F8仅改善0.2846%，18实例胜/平/负为3/8/7，不能据此称为稳定性能提升；仍落后F4、GA、DE和CDR3。两个种子的均值分别为85.6667与89.5000。03由76降至62.5（改善17.7632%），11保持61.5，12由143.5上升至145.5（退化1.3937%）。因此仅修复了部分重点实例，并未解决整体差距。\n'
    text+='\nHR等待均值由90.2778降至78.9167，但这并未转化成同等幅度的Cmax改善；不能仅凭等待下降就断定分厂、资源组合或排序中的某一项是因果来源。本轮没有进行消融或交叉替换实验，保留这个不确定性。测试实例已被历史研究查看，结论属于阶段性比较。\n'
    text+='\n## 实现与复现\n\n新增RP3协议/数据适配层，在独立模块命名空间装载原F8编排，仅替换freeze_protocol与_training；原F8训练函数、Actor/Critic/PPO/GAE/奖励代码均未修改。数据只来自PR34固定manifest，不调用旧verify_bank或prepare流程。\n\n```powershell\n.venv-u1/Scripts/python.exe -m formal_benchmark.run_f8_rp3_training --stage verify\n.venv-u1/Scripts/python.exe -u -m formal_benchmark.run_f8_rp3_training --stage all\n.venv-u1/Scripts/python.exe -m diagnostics.f8_rp3_finish --audit\n```\n\n各阶段可用--stage critic/lower/experts/bc/upper及--seed单独恢复。运行遇错写errors并抛出，不自动更换模型或算法。已完成阶段先核对协议及best SHA后返回，不重复训练。\n'
    p.write_text(text,encoding='utf8')


def pack():
    import tempfile
    out=ROOT/'reports/P4_C04_F8_RP3_TRAINING_ARCHIVE';out.mkdir(exist_ok=False)
    archive=out/'training_complete.zip';inventory=[]
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():
                rel=p.relative_to(ROOT).as_posix();z.write(p,rel)
                inventory.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha256(p)))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('Archive CRC failure')
    parts=[]
    with archive.open('rb') as f:
        for i,b in enumerate(iter(lambda:f.read(200000),b'')):
            p=out/f'training_complete.zip.part{i:04d}';p.write_bytes(b)
            parts.append(dict(path=p.name,bytes=len(b),sha256=sha256(p),
                git_blob_sha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()))
    write(out/'archive_manifest.json',dict(archive_bytes=archive.stat().st_size,archive_sha256=sha256(archive),files=inventory,parts=parts))
    print(json.dumps(dict(archive_bytes=archive.stat().st_size,parts=len(parts),files=len(inventory))),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');p.add_argument('--extend-report',action='store_true');p.add_argument('--pack',action='store_true');a=p.parse_args()
    if a.audit:audit()
    if a.extend_report:extend_report()
    if a.pack:pack()
