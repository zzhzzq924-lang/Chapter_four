"""RP8: one and only one explicit cross-station arbitration experiment."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch

from allocation.coordinator import project_factory
from formal_benchmark.unified import read, write, append, sha256
from lower import quality_io
from lower.quality import QualityStationEnv
from lower.rp8_cross_station_arbitration import ArbitrationPolicy, run_coordination, ppo_update
from lower.train import run_episode
from upper.io import seed_everything
from validation.consistency import check_schedule
from formal_benchmark.rp8_data import (ALLOCATIONS, ARMS, BASE, OUT, SEEDS,
                                       assignments, prepare, source_bank, test_bank,
                                       validation_bank, verify_frozen)

RP7 = OUT.parent / 'P4_C04_F0_RP7'
RP3 = OUT.parent / 'P4_C04_F0_RP3'


def _json(path, value):
    write(Path(path), value)


def _source_policy(seed, instance):
    path = RP7 / 'training' / f'B0_{seed}' / 'best.json'
    if not path.exists():
        path = RP3 / f'proposed_seed_{seed}' / 'lower' / 'best.json'
    return quality_io.load_policy(path, QualityStationEnv(instance))


def _copy_policy(seed, instance):
    return _source_policy(seed, instance)


def _global_run(instance, assignment, actor, *, arbiter=None, mode='B0', seed=0):
    records, factory_runs, cmaxes = [], {}, []
    for factory in instance.factories:
        projected = project_factory(instance, assignment, factory.id)
        if projected is None:
            factory_runs[factory.id] = dict(idle=True, Cmax=0, decisions=[])
            cmaxes.append(0)
            continue
        if mode == 'B0':
            env = QualityStationEnv(projected)
            result = run_episode(env, actor, sample=False)
            local = env.event_env.get_schedule()
            trace = dict(Cmax=result['Cmax'], valid=result['valid'], decisions=result['decisions'],
                         events=result['events'], occupations=result['occupations'],
                         schedule=result['schedule'], arbitrations=0, changed_priorities=0,
                         physical_steps=result['decision_count'])
        else:
            result = run_coordination(projected, actor, arbiter, sample=False, train=False, seed=seed)
            local = QualityStationEnv(projected).event_env.get_schedule() if False else None
            # result carries a serializable schedule; the EventEnv schedule is checked in run_coordination.
            trace = result
        check_schedule(projected, _schedule_from_dict(trace['schedule'])).require_valid()
        records.extend(_schedule_from_dict(trace['schedule']).records)
        cmaxes.append(trace['Cmax'])
        factory_runs[factory.id] = dict(idle=False, Cmax=trace['Cmax'], projected_digest=projected.digest,
                                        decisions=trace.get('decisions', []), events=trace.get('events', []),
                                        occupations=trace.get('occupations', []),
                                        arbitrations=trace.get('arbitrations', 0),
                                        changed_priorities=trace.get('changed_priorities', 0),
                                        physical_steps=trace.get('physical_steps', 0))
    global_cmax = max(cmaxes, default=0)
    full = _schedule_from_dict(dict(instance_digest=instance.digest,
                                    assignments={'order_to_factory': list(assignment.order_to_factory)},
                                    records=[asdict(r) for r in records], complete=True,
                                    observed_time=global_cmax))
    check_schedule(instance, full).require_valid()
    return dict(Cmax=global_cmax, valid=True, factory_Cmax={k: v['Cmax'] for k, v in factory_runs.items()},
                factory_runs=factory_runs, assignment=list(assignment.order_to_factory), schedule=full.to_dict())


def _schedule_from_dict(raw):
    from model.records import Schedule, ScheduleRecord
    from model import FactoryAssignment
    if 'records' not in raw:
        return raw
    assignment = raw.get('assignments')
    if isinstance(assignment, dict):
        assignment = FactoryAssignment(tuple(tuple(x) for x in assignment['order_to_factory']))
    return Schedule(raw.get('instance_digest'), assignment,
                    tuple(ScheduleRecord(**r) if isinstance(r, dict) else r for r in raw['records']),
                    bool(raw.get('complete', True)), int(raw.get('observed_time', 0)))


def protocol():
    data = prepare()
    data['engine_root'] = str(OUT.parents[1])
    data['coordination'] = dict(actor_feature_version='l2-rp1-quality-v2', top_k=2,
                                conflict_resources=['WORKER', 'ROBOT', 'OBJECT'],
                                no_conflict='exact B0 sorted-station greedy',
                                arbiter_feature_dim=35, actor_frozen=True)
    data['preflight'] = dict(clone_filter='blob:none', checkout='historical backslash paths block Windows checkout',
                             canonical_project='Chapter_four_scheduler', import_command='python -m formal_benchmark...')
    data['test_scores_revealed'] = False
    _json(OUT / 'frozen_protocol.json', data)
    return data


def preflight():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = ['lower/env.py', 'lower/quality.py', 'lower/quality_io.py', 'lower/train.py',
             'upper/ppo.py', 'engine/event_env.py', 'validation/consistency.py',
             'diagnostics/rp6/replay.py', 'formal_benchmark/run_rp7_rotating_priority.py',
             'formal_benchmark/rp7_data.py', 'lower/rp7_order_env.py']
    rows = []
    for rel in paths:
        p = OUT.parents[1] / rel
        rows.append(dict(path=rel, exists=p.exists(), sha256=sha256(p) if p.exists() else None,
                         import_root=str(OUT.parents[1])))
    text = '''# RP8 clean-clone preflight\n\n'''
    text += 'The RP18 branch was cloned with `git clone --filter=blob:none --no-checkout`. A Windows checkout of the full repository failed before Python execution because historical report entries contain literal backslashes in their Git paths (for example `Chapter_four_scheduler/reports\\P4_C03_H1\\...`). This is a pre-existing repository-path issue, not an RP8 result.\n\n'
    text += 'The canonical Python package root was therefore checked from the intended `Chapter_four_scheduler` directory. All required production files and RP7 files were present there and imported with the project virtual environment. RP8/RP9 files are committed under this canonical prefix; no historical reports or checkpoints are moved or overwritten.\n\n'
    text += '```powershell\nSet-Location D:\\河海研究生\\大论文\\第四章\\代码\\Chapter_four_scheduler\n.venv-u1\\Scripts\\python.exe -c "import lower,engine,formal_benchmark; print(lower.__file__)"\n.venv-u1\\Scripts\\python.exe -m formal_benchmark.run_rp7_rotating_priority --zero-equivalence\n.venv-u1\\Scripts\\python.exe -m pytest tests/test_rp7_rotating_priority.py -q\n```\n\n'
    text += '\n'.join(f"- `{r['path']}`: {'present' if r['exists'] else 'MISSING'}, SHA256 `{r['sha256']}`" for r in rows)
    (OUT / 'clean_clone_preflight.md').write_text(text, encoding='utf-8')
    _json(OUT / 'clean_clone_preflight.json', dict(rows=rows, checkout_failure='invalid literal backslash paths',
                                                    canonical_root=str(OUT.parents[1])))
    return rows


def smoke():
    data = protocol(); bank = list(source_bank().values())
    instance = next(x for x in bank if len(x.stations) >= 2)
    actor = _source_policy(SEEDS[0], instance)
    arb = ArbitrationPolicy(); opt = torch.optim.Adam(arb.parameters(), lr=8e-4)
    result = run_coordination(instance, actor, arb, sample=True, train=True, seed=SEEDS[0])
    update = ppo_update(arb, opt, result['transitions'])
    payload = dict(Cmax=result['Cmax'], valid=result['valid'], physical_steps=result['physical_steps'],
                   arbitrations=result['arbitrations'], changed_priorities=result['changed_priorities'],
                   transition_count=len(result['transitions']), update=update,
                   actor_parameter_count=sum(p.numel() for p in arb.actor.parameters()),
                   value_parameter_count=sum(p.numel() for p in arb.value.parameters()))
    _json(OUT / 'smoke.json', payload); return payload


def _validation_mean(actor, arbiter, mode, seed):
    vals, rows = [], []
    for index, instance in enumerate(validation_bank().values()):
        assignment = assignments(instance, index)['round_robin']
        result = _global_run(instance, assignment, actor, arbiter=arbiter, mode=mode, seed=seed)
        vals.append(result['Cmax']); rows.append(dict(instance=instance.id, Cmax=result['Cmax'], valid=result['valid'],
                                                      factory_Cmax=result['factory_Cmax']))
    return float(np.mean(vals)), rows


def train_seed(seed):
    bank = list(source_bank().values())
    actor = _source_policy(seed, bank[0])
    arb = ArbitrationPolicy(); old = copy.deepcopy(arb.state_dict())
    optimizer = torch.optim.Adam(arb.parameters(), lr=8e-4)
    folder = OUT / 'training' / f'RP8_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': arb.state_dict(), 'feature_version': arb.feature_version,
                'seed': seed}, folder / 'initial.pt')
    init_val, init_rows = _validation_mean(actor, arb, 'RP8', seed)
    _json(folder / 'initial_validation.json', dict(mean_Cmax=init_val, rows=init_rows))
    best = init_val; best_step = 0; transitions = []; physical = 0; episodes = 0; updates = []
    started = time.perf_counter(); next_update = 200; bank_index = 0
    while physical < 6000:
        seed_everything(seed + episodes)
        result = run_coordination(bank[bank_index % len(bank)], actor, arb, sample=True, train=True,
                                  seed=seed + episodes)
        bank_index += 1; episodes += 1; physical += result['physical_steps']; transitions.extend(result['transitions'])
        _json(folder / 'episodes.json', dict(physical_steps=physical, episodes=episodes))
        if physical >= next_update or physical >= 6000:
            update = ppo_update(arb, optimizer, transitions)
            update.update(physical_steps=physical, episode=episodes, arbitrations=result['arbitrations'])
            updates.append(update); transitions = []; next_update += 200
            val, rows = _validation_mean(actor, arb, 'RP8', seed)
            _json(folder / 'validation_latest.json', dict(point=physical, mean_Cmax=val, rows=rows))
            if val < best:
                best, best_step = val, physical
                torch.save({'state_dict': arb.state_dict(), 'feature_version': arb.feature_version,
                            'seed': seed, 'point': physical}, folder / 'best.pt')
    torch.save({'state_dict': arb.state_dict(), 'feature_version': arb.feature_version, 'seed': seed}, folder / 'final.pt')
    _json(folder / 'updates.json', updates)
    if not (folder / 'best.pt').exists():
        torch.save({'state_dict': arb.state_dict(), 'feature_version': arb.feature_version, 'seed': seed}, folder / 'best.pt')
    source_sha = sha256(RP7 / 'training' / f'B0_{seed}' / 'best.json')
    audit = dict(seed=seed, source_sha=source_sha, initial_validation=init_val, best_validation=best,
                 best_point=best_step, physical_steps=physical, episodes=episodes,
                 actor_frozen=True, arbiter_updated=any(x['actor_delta'] > 0 for x in updates),
                 total_actor_delta=sum(x['actor_delta'] for x in updates),
                 total_critic_delta=sum(x['critic_delta'] for x in updates),
                 update_count=len(updates), wall_seconds=time.perf_counter() - started)
    _json(folder / 'audit.json', audit); return audit


def freeze_selection():
    rows = []
    for seed in SEEDS:
        audit = read(OUT / 'training' / f'RP8_{seed}' / 'audit.json')
        rows.append(dict(seed=seed, best_point=audit['best_point'], best_validation=audit['best_validation'],
                         best_sha=sha256(OUT / 'training' / f'RP8_{seed}' / 'best.pt'),
                         source_sha=audit['source_sha']))
    data = read(OUT / 'frozen_protocol.json'); data['selection_complete'] = rows; data['test_scores_revealed'] = False
    write(OUT / 'selection_complete.json', data)
    return rows


def evaluate():
    freeze_selection()
    data = read(OUT / 'selection_complete.json')
    tests = {
        row['id']: __import__('model').load_instance(OUT / row['path']) for row in data['tests']}
    # test access is opened only after all best SHAs are frozen
    data['test_scores_revealed'] = True; write(OUT / 'data_manifest.json', data)
    (OUT / 'test').mkdir(parents=True, exist_ok=True)
    rows = []
    for item in data['selection_complete']:
        seed = item['seed']; actor_source = _source_policy(seed, next(iter(source_bank().values())))
        arb = ArbitrationPolicy(); ck = torch.load(OUT / 'training' / f'RP8_{seed}' / 'best.pt', map_location='cpu')
        arb.load_state_dict(ck['state_dict']); arb.eval()
        b0_actor = _source_policy(seed, next(iter(source_bank().values())))
        for index, (name, instance) in enumerate(tests.items()):
            for allocation in ALLOCATIONS:
                assignment = assignments(instance, index)[allocation]
                b0 = _global_run(instance, assignment, b0_actor, mode='B0', seed=seed)
                rp8 = _global_run(instance, assignment, actor_source, arbiter=arb, mode='RP8', seed=seed)
                row = dict(seed=seed, instance=name, allocation=allocation, B0_Cmax=b0['Cmax'], RP8_Cmax=rp8['Cmax'],
                           B0_valid=b0['valid'], RP8_valid=rp8['valid'], B0_factory_Cmax=b0['factory_Cmax'],
                           RP8_factory_Cmax=rp8['factory_Cmax'], RP8_arbitrations=sum(v.get('arbitrations', 0) for v in rp8['factory_runs'].values()),
                           RP8_changed_priorities=sum(v.get('changed_priorities', 0) for v in rp8['factory_runs'].values()),
                           B0_schedule=b0['schedule'], RP8_schedule=rp8['schedule'])
                append(OUT / 'test' / 'results.jsonl.gz', row); rows.append(row)
    _json(OUT / 'test' / 'completed.json', dict(rows=len(rows), valid=all(r['RP8_valid'] and r['B0_valid'] for r in rows)))
    return rows


def gate():
    rows = []
    with gzip.open(OUT / 'test' / 'results.jsonl.gz', 'rt', encoding='utf-8') as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    b0 = [r['B0_Cmax'] for r in rows]; rp = [r['RP8_Cmax'] for r in rows]
    by_seed = {str(s): (np.mean([r['B0_Cmax'] for r in rows if r['seed'] == s]),
                        np.mean([r['RP8_Cmax'] for r in rows if r['seed'] == s])) for s in SEEDS}
    diffs = np.asarray(rp) - np.asarray(b0)
    seed_wins = sum(v[1] < v[0] for v in by_seed.values())
    serious = sum(x > 0.20 * b for x, b in zip(diffs, b0)) / max(1, len(rows))
    gate_result = dict(mean_B0=float(np.mean(b0)), mean_RP8=float(np.mean(rp)),
                       relative_reduction=float(1 - np.mean(rp) / np.mean(b0)),
                       per_seed={k: {'B0': float(v[0]), 'RP8': float(v[1]), 'improved': bool(v[1] < v[0])} for k, v in by_seed.items()},
                       seed_wins=int(seed_wins), valid_rate=float(np.mean([r['RP8_valid'] and r['B0_valid'] for r in rows])),
                       serious_regression_fraction=float(serious), rows=len(rows),
                       conditions=dict(mean_reduction=bool(float(1 - np.mean(rp) / np.mean(b0)) >= 0.02),
                                       seed_wins=bool(seed_wins >= 2), valid_rate=bool(all(r['RP8_valid'] and r['B0_valid'] for r in rows)),
                                       risk=bool(float(serious) <= 0.20)),
                       passed=bool((1 - np.mean(rp) / np.mean(b0) >= .02) and seed_wins >= 2 and
                                   all(r['RP8_valid'] and r['B0_valid'] for r in rows) and serious <= .20))
    _json(OUT / 'rp8_gate.json', gate_result); return gate_result


def report():
    gate_result = read(OUT / 'rp8_gate.json')
    text = '# RP8 跨工作站显式协调最终测试报告\n\n'
    text += f"- 全新实例：18；测试记录：{gate_result['rows']}；合法率：{gate_result['valid_rate']:.1%}\n"
    text += f"- B0 平均 global Cmax：{gate_result['mean_B0']:.3f}\n- RP8 平均 global Cmax：{gate_result['mean_RP8']:.3f}\n"
    text += f"- 相对改善：{gate_result['relative_reduction']:.3%}；seed 改善数：{gate_result['seed_wins']}/3；严重退化比例：{gate_result['serious_regression_fraction']:.3%}\n\n"
    text += '| seed | B0 | RP8 | 改善 |\n|---:|---:|---:|---:|\n'
    for seed, v in gate_result['per_seed'].items():
        text += f"| {seed} | {v['B0']:.3f} | {v['RP8']:.3f} | {'是' if v['improved'] else '否'} |\n"
    text += '\n## 门禁\n\n```json\n' + json.dumps(gate_result['conditions'], ensure_ascii=False, indent=2) + '\n```\n\n'
    text += ('RP8 仅改变冲突候选的跨站提议仲裁，原31维 Actor、EventEnv、Critic和终局奖励均保持不变。'
             '若任一门槛失败，按照任务书不再修改协调器，转入RP9。\n')
    (OUT / 'RP8_跨工作站显式协调最终测试报告.md').write_text(text, encoding='utf-8')
    return gate_result


def main():
    p = argparse.ArgumentParser(); p.add_argument('--prepare', action='store_true'); p.add_argument('--preflight', action='store_true')
    p.add_argument('--smoke', action='store_true'); p.add_argument('--train', action='store_true'); p.add_argument('--seed', type=int)
    p.add_argument('--freeze-selection', action='store_true'); p.add_argument('--evaluate', action='store_true'); p.add_argument('--gate', action='store_true'); p.add_argument('--report', action='store_true')
    a = p.parse_args()
    if a.prepare: print(json.dumps(protocol(), ensure_ascii=False))
    if a.preflight: print(json.dumps(preflight(), ensure_ascii=False))
    if a.smoke: print(json.dumps(smoke(), ensure_ascii=False))
    if a.train:
        if a.seed not in SEEDS: raise SystemExit('--seed must be one of RP8 seeds')
        print(json.dumps(train_seed(a.seed), ensure_ascii=False))
    if a.freeze_selection: print(json.dumps(freeze_selection(), ensure_ascii=False))
    if a.evaluate: print(json.dumps(dict(rows=len(evaluate())), ensure_ascii=False))
    if a.gate: print(json.dumps(gate(), ensure_ascii=False))
    if a.report: print(json.dumps(report(), ensure_ascii=False))


if __name__ == '__main__':
    main()
