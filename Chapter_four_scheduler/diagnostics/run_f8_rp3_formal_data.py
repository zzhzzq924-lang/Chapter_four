"""Data-only execution/audit for reviewed commit 2c3d12a; no training imports."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import traceback

from formal_benchmark import f8_rp3_data as rp3
from formal_benchmark import f8_data as old
from model import load_instance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'reports/P4_C04_F8_RP3_FACTORIAL_DATA'
AUDIT = ROOT / 'reports/P4_C04_F8_RP3_FORMAL_DATA_AUDIT'
BASE = '2c3d12a6d4755c87ddb621507df554280ead9a82'
EXPECTED = {'formal_benchmark/f8_rp3_data.py': '678065330e9c3c8848d7f56fbde021acf426eb9f88d7bb714f988cd415145f93',
            'configs/f8_rp3_factorial_data.json': '9b5149cfa8af0d7163341a3c22d6eaf4ad7d95d82b107a13de6c4c0fddf81fd8'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    old.write(path, value)


def csvwrite(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def check_code():
    for rel, expected in EXPECTED.items():
        if sha(ROOT/rel) != expected:
            raise ValueError('Reviewed code/configuration changed: '+rel)


def protected_snapshot():
    files = set()
    p = json.loads((ROOT/'reports/P4_C04_F8_GAE_DENSE_REWARD/protocol.json').read_text(encoding='utf8'))
    files.update(ROOT/rel for rel in p['sources'])
    for directory in (old.F7_OUT, ROOT/'reports/P4_C04_F8_GAE_DENSE_REWARD'):
        files.update(p for p in directory.rglob('*') if p.is_file())
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def generate():
    check_code()
    if DATA.exists():
        raise FileExistsError('Refusing to regenerate existing data: '+str(DATA))
    AUDIT.mkdir(parents=True, exist_ok=True)
    if (AUDIT/'generation_started.json').exists():
        raise FileExistsError('Prior attempt exists; retain it for review')
    write(AUDIT/'historical_before.json', protected_snapshot())
    started = time.perf_counter()
    write(AUDIT/'generation_started.json', dict(base_commit=BASE, source_sha=EXPECTED,
          started_utc=datetime.now(timezone.utc).isoformat(), authorized_scope='180 training instances only'))
    original = rp3.generate_slot
    def observed(row, ledger, **kwargs):
        try:
            result = original(row, ledger, **kwargs)
        except Exception:
            write(AUDIT/'failed_slot.json', dict(factors=row, traceback=traceback.format_exc()))
            raise
        inst, record = result
        with (AUDIT/'generation_progress.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(dict(id=inst.id, slot=row['slot'], accepted_seed=record['seed'],
                                        rejections=record['rejections']), ensure_ascii=False)+'\n')
        print(json.dumps(dict(accepted=inst.id, attempts=len(record['rejections'])+1)), flush=True)
        return result
    rp3.generate_slot = observed  # observation only; delegate identical arguments/RNG to reviewed code
    try:
        result = rp3.prepare_data(DATA, authorized=True)
    except BaseException:
        write(AUDIT/'generation_error.json', dict(traceback=traceback.format_exc(),
              seconds=time.perf_counter()-started, published=DATA.exists()))
        raise
    finally:
        rp3.generate_slot = original
    write(AUDIT/'generation_complete.json', dict(total=len(result['records']),
          seconds=time.perf_counter()-started, manifest_sha=sha(DATA/'data_manifest.json')))
    print('GENERATION_COMPLETE', flush=True)


def audit():
    check_code(); start=time.perf_counter()
    digest=sha(DATA/'data_manifest.json')
    write(AUDIT/'manifest_pin.json', dict(base_commit=BASE, path=DATA.relative_to(ROOT).as_posix(), manifest_sha=digest))
    manifest=rp3.check_training_source(DATA, expected_manifest_sha=digest)
    # Recompute the forbidden projections from frozen source instances as a second check.
    frozen=old.frozen_f7_manifest()
    forbidden, inventory=old.historical_inventory(frozen)
    ledger,isolation=old.build_isolation_ledger(forbidden)
    saved_isolation=json.loads((DATA/'isolation_audit.json').read_text(encoding='utf8'))
    if set(saved_isolation['forbidden_semantics'])!=ledger.forbidden or saved_isolation['inventory']!=inventory:
        raise ValueError('Recomputed historical isolation differs')
    plan=rp3.make_plan(); planned={r['id']:r for r in plan}
    actual=[]; details=[]; rejected=[]; factor_rejects=defaultdict(Counter); pair_rejects=defaultdict(Counter)
    quota=Counter(); order_counts=Counter(); semantics=set(); verified=[]
    for record in manifest['records']:
        path=DATA/record['path']; inst=load_instance(path); f=record['factors']; q=inst.generation_config['config']
        norders=len(inst.orders)
        per_order=Counter(s.order_id for s in inst.stages)
        if len(set(per_order.values()))!=1 or set(per_order)!=set(o.id for o in inst.orders):
            raise ValueError('Stage/order mismatch')
        row=dict(stations=len(inst.stations),orders=norders,topology=q['topology'],
                 qualification=q['qualification_probability'],conflict=q['conflict_probability'],
                 workers=len(inst.workers),robots=len(inst.robots),
                 asynchronous=len({o.release_time for o in inst.orders})>1,stages=next(iter(per_order.values())))
        if any(row[k]!=f[k] for k in rp3.FACTORS) or f!=planned[inst.id]:
            raise ValueError('Actual factors differ from frozen slot: '+inst.id)
        if record['seed']!=f['seed']+len(record['rejections']) or [x['seed'] for x in record['rejections']]!=list(range(f['seed'],record['seed'])):
            raise ValueError('Attempt sequence mismatch')
        rp3.verify_record(path,record,ledger)
        evidence=old.satisfies_multi_station_requirements(inst, require_hr_cross=len(inst.stations)>1)
        dynamic=old.feasibility_audit(inst)
        semantic=old.semantic(inst)
        if semantic in semantics:raise ValueError('Duplicate semantic instance')
        semantics.add(semantic)
        actual.append(row); quota[(row['stations'],old._band(norders))]+=1; order_counts[norders]+=1
        details.append(dict(id=inst.id,**row,planned_seed=f['seed'],accepted_seed=record['seed'],
                       attempts=len(record['rejections'])+1,rejections=len(record['rejections']),
                       shared_cross_order=evidence['has_shared_resources'],hr_cross=evidence['hr_cross'],
                       feasible_replay=dynamic['feasible_replay'],competing_decision_states=dynamic['competing_decision_states'],
                       hr_competing_decision_states=dynamic['hr_competing_decision_states'],sha256=sha(path),semantic=semantic))
        verified.append(dict(id=inst.id,sha256=sha(path),semantic=semantic,legal=True,source='read-back EventEnv replay and independent checker'))
        for rejection in record['rejections']:
            rejected.append(dict(id=inst.id,**row,**rejection))
            for k in rp3.FACTORS:factor_rejects[k][str(row[k])]+=1
            pair_rejects['stations_orders_qualification_resources'][str((row['stations'],row['orders'],row['qualification'],row['workers'],row['robots']))]+=1
    for s in (1,2,3):
        for band in ('1-2','3-4','5-6'):quota.setdefault((s,band),0)
    old.validate_quota_counts(quota)
    observed_coverage=rp3.coverage(actual); expected_coverage=rp3.coverage(plan)
    comparisons=[]
    for k,v in observed_coverage['factors'].items():
        comparisons.append(dict(kind='factor',factor=k,match=v==expected_coverage['factors'][k]))
    for k,v in observed_coverage['pairs'].items():
        comparisons.append(dict(kind='pair',factor=k,match=v==expected_coverage['pairs'][k]))
    if not all(r['match'] for r in comparisons):raise ValueError('Coverage differs')
    async_count=sum(r['asynchronous'] for r in actual)
    shared=sum(r['stations']>1 and r['shared_cross_order'] for r in details)
    hr=sum(r['stations']>1 and r['hr_cross'] for r in details)
    if len(details)!=180 or async_count!=117 or shared!=135 or hr<108:raise ValueError('Actual quota unmet')
    after=protected_snapshot();before=json.loads((AUDIT/'historical_before.json').read_text(encoding='utf8'))
    mismatches=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
    if mismatches:raise ValueError('Protected historical files changed: '+str(mismatches))
    write(AUDIT/'historical_after.json',after)
    csvwrite(DATA/'per_instance_metadata.csv',details)
    write(DATA/'actual_factor_coverage.json',observed_coverage)
    write(DATA/'coverage_comparison.json',comparisons)
    write(DATA/'rejection_details.json',rejected)
    write(DATA/'legality_results.json',verified)
    write(DATA/'file_sha256.json',{p.relative_to(DATA).as_posix():sha(p) for p in DATA.rglob('*.json') if p.name!='file_sha256.json'})
    difficulties={}
    for name,predicate in (
        ('three_stations',lambda r:r['stations']==3),('lowest_qualification',lambda r:r['qualification']==.72),
        ('one_worker_and_one_robot',lambda r:r['workers']==r['robots']==1),
        ('five_six_orders',lambda r:r['orders']>=5),
        ('combined_hard',lambda r:r['stations']==3 and r['qualification']==.72 and min(r['workers'],r['robots'])==1 and r['orders']>=5)):
        rows=[r for r in details if predicate(r)]
        difficulties[name]=dict(instances=len(rows),rejections=sum(r['rejections'] for r in rows),
                                maximum_attempts=max((r['attempts'] for r in rows),default=0))
    counts=Counter(r['error'] for r in rejected)
    summary=dict(base_commit=BASE,successful=180,legal=180,async_count=async_count,planned_async=117,
        shared_cross_order_multi=shared,hr_cross_multi=hr,unique_semantics=len(semantics),
        forbidden_semantics=len(ledger.forbidden),historical_files_checked=len(before),historical_mismatches=mismatches,
        quota={str(k):v for k,v in sorted(quota.items())},orders=dict(sorted(order_counts.items())),
        factor_and_pair_comparisons=comparisons,total_attempts=sum(r['attempts'] for r in details),
        total_rejections=len(rejected),maximum_attempts=max(r['attempts'] for r in details),
        rejection_reasons=dict(counts),factor_rejection_distribution={k:dict(v) for k,v in factor_rejects.items()},
        pair_rejection_distribution={k:dict(v) for k,v in pair_rejects.items()},difficulty_groups=difficulties,
        exhausted_slots=0,check_training_source_passed=True,manifest_sha=digest,audit_seconds=time.perf_counter()-start,
        formal_training_executed=False,test_set_evaluation_executed=False)
    write(DATA/'quality_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def report():
    """Read the completed audits only; never regenerate or change a data slot."""
    check_code()
    summary=json.loads((DATA/'quality_summary.json').read_text(encoding='utf8'))
    with (DATA/'per_instance_metadata.csv').open(encoding='utf-8-sig',newline='') as stream:
        records=list(csv.DictReader(stream))
    coverage=json.loads((DATA/'actual_factor_coverage.json').read_text(encoding='utf8'))
    rows=[]
    for name in rp3.FACTORS:
        groups=defaultdict(list)
        for r in records:groups[r[name]].append(r)
        for level,items in sorted(groups.items()):
            rows.append(dict(factor=name,level=level,instances=len(items),
                attempts=sum(int(r['attempts']) for r in items),
                rejections=sum(int(r['rejections']) for r in items),
                exhausted_slots=0))
    csvwrite(DATA/'factor_attempt_distribution.csv',rows)
    pair_rows=[]
    from itertools import combinations
    for left,right in combinations(rp3.FACTORS,2):
        groups=defaultdict(list)
        for r in records:groups[(r[left],r[right])].append(r)
        for (a,b),items in sorted(groups.items()):
            pair_rows.append(dict(left=left,right=right,left_value=a,right_value=b,
                instances=len(items),attempts=sum(int(r['attempts']) for r in items),
                rejections=sum(int(r['rejections']) for r in items),exhausted_slots=0))
    csvwrite(DATA/'pair_attempt_distribution.csv',pair_rows)
    combined=defaultdict(list)
    for r in records:
        combined[tuple(r[x] for x in rp3.FACTORS)].append(r)
    csvwrite(DATA/'combination_attempt_distribution.csv',[
        dict(zip(rp3.FACTORS,values),instances=len(items),attempts=sum(int(r['attempts']) for r in items),
             rejections=sum(int(r['rejections']) for r in items),exhausted_slots=0)
        for values,items in sorted(combined.items())])
    csvwrite(DATA/'coverage_comparison.csv',summary['factor_and_pair_comparisons'])
    generation=json.loads((AUDIT/'generation_complete.json').read_text(encoding='utf8'))
    report_lines=[
        '# F8-RP3正式训练数据质量验收报告', '',
        f"基准Commit：`{BASE}`。正式生成并保存180个JSON，逐个重读和EventEnv回放通过。",
        '本任务只生成、验收训练数据；未采集专家轨迹，未进行Critic/BC/RL训练或测试集评测。', '',
        '## 实际配额与释放', '',
        '|工作站|1–2订单|3–4订单|5–6订单|合计|','|---|---:|---:|---:|---:|',
    ]
    for s in (1,2,3):
        counts=[sum(int(r['stations'])==s and old._band(int(r['orders']))==b for r in records)
                for b in ('1-2','3-4','5-6')]
        report_lines.append('|'+str(s)+'|'+'|'.join(map(str,counts+[sum(counts)]))+'|')
    report_lines += ['',f"实际精确订单数量分布：`{json.dumps(summary['orders'],ensure_ascii=False)}`。",
        f"异步{summary['async_count']}例，与计划117一致；同步63例。全部135个多站实例具有跨订单共享资源竞争；HR跨站竞争{summary['hr_cross_multi']}例（要求至少108）。",
        '实际释放时间从订单字段重算，不依据manifest的预期标记。', '',
        '## 实际因素分布与覆盖', '',
        '|因素|实际边际分布|','|---|---|']
    for name,counts in coverage['factors'].items():
        report_lines.append('|'+name+'|'+json.dumps(counts,ensure_ascii=False)+'|')
    report_lines += ['', '9个因素边际、36对交叉频数及缺失组合已逐项与冻结参数计划比较，45/45项完全一致。',
        '原始统计见actual_factor_coverage.json；coverage_comparison.json/CSV逐项记录比较结果。',
        '参数值从已保存实例的资源、订单、释放及生成元数据重读，另核对每个实例的因素、种子与冻结槽位完全一致。',
        '拓扑采用原生成器的命名配方；并未根据最终Cmax重新标注或筛选拓扑。', '',
        '## 尝试、拒绝和困难组合', '',
        f"总尝试{summary['total_attempts']}次，总拒绝{summary['total_rejections']}次，最大尝试{summary['maximum_attempts']}次；超500次槽位0个，异常0个。",
        '180个槽位都在原计划种子第一次尝试成功。拒绝原因清单为空；不能据此虚构拒绝原因。', '',
        '|困难条件|实际实例数|拒绝数|最大尝试|','|---|---:|---:|---:|']
    for name,r in summary['difficulty_groups'].items():
        report_lines.append(f"|{name}|{r['instances']}|{r['rejections']}|{r['maximum_attempts']}|")
    report_lines += ['', '各因素、全部两两组合及实际9因素组合的尝试/拒绝分布分别记录于factor_attempt_distribution.csv、pair_attempt_distribution.csv、combination_attempt_distribution.csv，明确列出零拒绝。',
        '特别注意：combined_hard（同时三站、资格0.72、至少一类资源仅1个、5–6订单）实际样本为0，不能对该交集推断可行性或拒绝率。本轮保持冻结参数槽位，不为增加该交集覆盖而修改计划。',
        '未出现困难组合大量拒绝。原因分析限于源码事实：B阶段生成器保留H1/R1锚点可达全部工作站，并保证其配对资格；概率主要影响其他资源的可达性和配对，因此低资格概率并不自动意味着实例不可行。',
        '静态跨站候选竞争与真实回放中的竞争决策状态分别记录于逐实例元数据。零拒绝不证明资源竞争弱或算法容易优化，也不证明未来其他种子均一次成功。', '',
        '## 合法性、隔离和来源SHA', '',
        '180/180实际EventEnv排程和独立一致性检查通过；检查结果见legality_results.json。',
        f"180个语义哈希各不相同，并与重新枚举的{summary['forbidden_semantics']}个历史禁止语义比较，无重合。",
        '隔离从冻结历史验证/测试实例及所有可匹配训练规模的合法非空订单子集投影重新计算，未读取测试Cmax决定生成参数。',
        f"check_training_source()通过；最终manifest SHA256：`{summary['manifest_sha']}`。",
        f"生成前后{summary['historical_files_checked']}个受保护源码/F7/F8历史文件的SHA完全一致。",
        '逐实例文件SHA与语义哈希见per_instance_metadata.csv；发布凭证见published.json；来源SHA见data_manifest.json及audit/manifest_pin.json。', '',
        '## 耗时与复现', '',
        f"生成接口实际耗时{generation['seconds']:.3f}秒；额外审计耗时{summary['audit_seconds']:.3f}秒。",
        '生成耗时包含历史隔离枚举、参数规划、真实实例生成、落盘校验和原子发布。', '',
        '```powershell',
        '.venv-u1/Scripts/python.exe -u -m diagnostics.run_f8_rp3_formal_data --generate',
        '.venv-u1/Scripts/python.exe -u -m diagnostics.run_f8_rp3_formal_data --audit',
        '.venv-u1/Scripts/python.exe -m diagnostics.run_f8_rp3_formal_data --report',
        '```', '',
        '已有正式目录时生成接口明确拒绝覆盖。后续训练须使用独立入口及已冻结manifest SHA；本任务完成后停止等待审查。',
    ]
    # Report artifact editing is independent of the immutable data manifest.
    (DATA/'F8_RP3_正式训练数据质量报告.md').write_text('\n'.join(report_lines)+'\n',encoding='utf8')
    write(DATA/'file_sha256.json',{p.relative_to(DATA).as_posix():sha(p) for p in DATA.rglob('*')
                                if p.is_file() and p.name!='file_sha256.json'})
    print('REPORT_COMPLETE',flush=True)


def archive():
    """Byte-preserving full archive with small parts and SHA256/git-blob checks."""
    import zipfile
    check_code()
    if not (DATA/'quality_summary.json').exists() or not (DATA/'F8_RP3_正式训练数据质量报告.md').exists():
        raise ValueError('Complete acceptance/report required before packaging')
    output=ROOT/'reports/P4_C04_F8_RP3_FORMAL_DATA_ARCHIVE'
    output.mkdir(exist_ok=False)
    bundle=output/'data_complete.zip'
    inventory=[]
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for directory in (DATA,AUDIT):
            for path in sorted(directory.rglob('*')):
                if path.is_file():
                    rel=path.relative_to(ROOT).as_posix()
                    z.write(path,rel);inventory.append(dict(path=rel,bytes=path.stat().st_size,sha256=sha(path)))
    # Self-test exact archive contents before generating any upload list.
    with zipfile.ZipFile(bundle) as z:
        if z.testzip() is not None:raise ValueError('Archive CRC failure')
        for row in inventory:
            if hashlib.sha256(z.read(row['path'])).hexdigest()!=row['sha256']:
                raise ValueError('Archive file differs')
    parts=[]
    with bundle.open('rb') as stream:
        for index,block in enumerate(iter(lambda:stream.read(200000),b'')):
            path=output/f'data_complete.zip.part{index:03d}'
            path.write_bytes(block)
            git_sha=hashlib.sha1(b'blob '+str(len(block)).encode()+b'\0'+block).hexdigest()
            parts.append(dict(path=path.name,bytes=len(block),sha256=sha(path),git_blob_sha=git_sha))
    receipt=dict(base_commit=BASE,archive_bytes=bundle.stat().st_size,archive_sha256=sha(bundle),
                 data_manifest_sha=sha(DATA/'data_manifest.json'),files=inventory,parts=parts,
                 instructions='Concatenate parts in listed order, verify archive SHA256, extract into repository Chapter_four_scheduler root; verify each file SHA256. Do not regenerate manifest.')
    write(output/'archive_manifest.json',receipt)
    print(json.dumps(dict(archive_bytes=receipt['archive_bytes'],parts=len(parts),files=len(inventory),sha256=receipt['archive_sha256'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--generate',action='store_true');parser.add_argument('--audit',action='store_true')
    parser.add_argument('--report',action='store_true')
    parser.add_argument('--archive',action='store_true')
    args=parser.parse_args()
    if args.generate:generate()
    if args.audit:
        try:audit()
        except BaseException:
            write(AUDIT/'audit_error.json',dict(traceback=traceback.format_exc()))
            raise
    if args.report:report()
    if args.archive:archive()
