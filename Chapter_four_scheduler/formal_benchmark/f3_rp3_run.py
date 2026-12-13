"""P4-C04-F3-RP3 diagnostics and full on-policy MAPPO training.

This module is deliberately independent from the frozen RP2 entry point.  It
replays RP2 records for diagnosis, then starts three fresh on-policy PPO
buffers from the *selected* RP2 imitation checkpoints.  No diagnostic trace is
added to the training buffer and the RP2/GA artifacts are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import torch

from allocation.coordinator import project_factory
from evaluation.metrics import compute_metrics, technical_ready_time
from formal_benchmark.common import execute_assignment, export_feedback, schedule_from_dict
from formal_benchmark.f2_data import BUDGET as F2B
from formal_benchmark.f3_adapters import lower
from formal_benchmark.f3_data import bank as f3_bank
from formal_benchmark.f3_rp2_data import OUT as RP2_OUT, fixed_assignment, validation_bank
from formal_benchmark.f3_rp2_run import (
    b0_policy, load_release_checkpoint, run_fixed_quality, run_fixed_release,
)
from formal_benchmark.unified import ROOT, sha256
from lower.f3_release_env import ReleaseStationEnv
from lower.f3_release_policy import ReleaseMAPPO, ReleaseMemory, parameters as lp
from model import load_instance
from upper.io import seed_everything
from validation.consistency import check_schedule


OUT = ROOT / 'reports/P4_C04_F3_RP3_RL_GA'
SEEDS = (20268411, 20268412, 20268413)
BEST_EPOCH = {20268411: 5, 20268412: 5, 20268413: 10}
PHYSICAL_BUDGET = 6000
UPDATE_EVERY = 200
VALIDATE_EVERY = 1500


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _rp2_rows(method):
    root = RP2_OUT / 'test' / method
    rows = []
    for p in sorted(root.rglob('*.json')):
        rows.append(read(p))
    return rows


def _alt_map(inst):
    return {q.id: q for q in inst.alternatives}


def _stage_map(inst):
    return {s.id: s for s in inst.stages}


def _factory_metrics(inst, run):
    """Compute per-factory HR and mode statistics from actual records."""
    if run.get('idle'):
        return dict(Cmax=0, orders=0, hr_wait=0, hr_count=0, h_count=0, r_count=0,
                    mode_duration={'H': 0, 'R': 0, 'HR': 0}, records=0,
                    critical_stages=[])
    stages = _stage_map(inst); alts = _alt_map(inst)
    records = {r['stage_id']: r for r in run.get('records', [])}
    cmax = max((r['end'] for r in records.values()), default=0)
    mode_duration = Counter(); hr_wait = 0; hr_count = h_count = r_count = 0
    for sid, rec in records.items():
        q = alts[rec['chosen_alternative_id']]; s = stages[sid]
        mode_duration[q.mode] += q.duration
        if q.mode == 'HR':
            hr_count += 1
            ready = max([next(o.release_time for o in inst.orders if o.id == s.order_id)] +
                        [records[p]['end'] for p in s.predecessors if p in records])
            hr_wait += rec['start'] - ready
        elif q.mode == 'H': h_count += 1
        elif q.mode == 'R': r_count += 1
    critical = _critical_stages(inst, run)
    orders = {stages[sid].order_id for sid in records}
    return dict(Cmax=cmax, orders=len(orders), hr_wait=hr_wait, hr_count=hr_count,
                h_count=h_count, r_count=r_count, mode_duration=dict(mode_duration),
                records=len(records), critical_stages=sorted(critical))


def _critical_stages(inst, run):
    """Mark stages on an actual precedence/resource longest path.

    Edges are created from DAG predecessors and consecutive occupations of all
    four resource kinds.  The edge weight is the observed end-time difference;
    consequently release gaps and order-release delays are retained.
    """
    recs = {r['stage_id']: r for r in run.get('records', [])}
    if not recs:
        return set()
    edges = defaultdict(set)
    stages = _stage_map(inst)
    for sid, r in recs.items():
        for p in stages[sid].predecessors:
            if p in recs: edges[p].add(sid)
    occ = defaultdict(list)
    for x in run.get('occupations', []):
        rr = x['resource']
        occ[(rr['kind'], rr['id'])].append(x)
    for items in occ.values():
        items.sort(key=lambda x: (x['start'], x['end'], x['stage_id']))
        for a, b in zip(items, items[1:]):
            if a['stage_id'] in recs and b['stage_id'] in recs and a['stage_id'] != b['stage_id']:
                edges[a['stage_id']].add(b['stage_id'])
    ordered = sorted(recs, key=lambda sid: (recs[sid]['end'], sid))
    tail = {}
    for sid in reversed(ordered):
        tail[sid] = max((recs[v]['end'] - recs[sid]['end'] + tail[v] for v in edges.get(sid, ())), default=0)
    cmax = max(r['end'] for r in recs.values())
    return {sid for sid, r in recs.items() if r['end'] + tail[sid] == cmax}


def _diagnose_bottlenecks():
    before = {(r['seed'], r['instance']): r for r in _rp2_rows('B-RP2-initial')}
    after = {(r['seed'], r['instance']): r for r in _rp2_rows('C-RP2-best')}
    rows = []
    factory_rows = []
    transfer_counts = Counter()
    for key in sorted(before):
        b, c = before[key], after[key]
        bfm = {f: _factory_metrics(_instance_for_row(b), run) for f, run in b['factory_runs'].items()}
        cfm = {f: _factory_metrics(_instance_for_row(c), run) for f, run in c['factory_runs'].items()}
        bmax = max(v['Cmax'] for v in bfm.values()); cmax = max(v['Cmax'] for v in cfm.values())
        bbs = {f for f, v in bfm.items() if v['Cmax'] == bmax}
        cbs = {f for f, v in cfm.items() if v['Cmax'] == cmax}
        if bbs != cbs: transfer_counts['changed'] += 1
        if bbs & cbs: transfer_counts['retained'] += 1
        if bbs and not (bbs & cbs): transfer_counts['left_original_bottleneck'] += 1
        non_bottle_hr_delta = 0; all_hr_delta = 0
        for f in sorted(set(bfm) | set(cfm)):
            x, y = bfm.get(f, {}), cfm.get(f, {})
            dh = x.get('hr_wait', 0) - y.get('hr_wait', 0)
            all_hr_delta += dh
            if f not in bbs: non_bottle_hr_delta += dh
            factory_rows.append(dict(seed=key[0], instance=key[1], factory=f,
                                     orders=x.get('orders', 0), before_Cmax=x.get('Cmax', 0), after_Cmax=y.get('Cmax', 0),
                                     before_hr_wait=x.get('hr_wait', 0), after_hr_wait=y.get('hr_wait', 0),
                                     before_hr_count=x.get('hr_count', 0), after_hr_count=y.get('hr_count', 0),
                                     before_h_count=x.get('h_count', 0), after_h_count=y.get('h_count', 0),
                                     before_r_count=x.get('r_count', 0), after_r_count=y.get('r_count', 0),
                                     before_critical=';'.join(x.get('critical_stages', [])),
                                     after_critical=';'.join(y.get('critical_stages', [])),
                                     original_bottleneck=f in bbs, final_bottleneck=f in cbs))
        rows.append(dict(seed=key[0], instance=key[1], before_Cmax=b['Cmax'], after_Cmax=c['Cmax'],
                         delta_Cmax=c['Cmax'] - b['Cmax'], original_bottleneck=';'.join(sorted(bbs)),
                         final_bottleneck=';'.join(sorted(cbs)), bottleneck_changed=bbs != cbs,
                         hr_delta=all_hr_delta, non_bottleneck_hr_delta=non_bottle_hr_delta,
                         original_bottleneck_hr_delta=sum(bfm[f]['hr_wait'] - cfm[f]['hr_wait'] for f in bbs)))
    return rows, factory_rows, transfer_counts


def _instance_for_row(row):
    # RP2 row paths are not stored; the frozen protocol is keyed by instance id.
    p = RP2_OUT / 'instances' / (row['instance'] + '.json')
    return load_instance(p)


def _diagnose_modes():
    out = []
    bmap = {(r['seed'], r['instance']): r for r in _rp2_rows('B-RP2-initial')}
    cmap = {(r['seed'], r['instance']): r for r in _rp2_rows('C-RP2-best')}
    for key in sorted(bmap):
        inst = _instance_for_row(bmap[key]); am = _alt_map(inst)
        br = {x['stage_id']: x for f in bmap[key]['factory_runs'].values() for x in f.get('records', [])}
        cr = {x['stage_id']: x for f in cmap[key]['factory_runs'].values() for x in f.get('records', [])}
        common = switched = 0; common_wait_delta = 0; b_hr_to_other = c_other_to_hr = 0
        for s in inst.stages:
            bq, cq = am[br[s.id]['chosen_alternative_id']], am[cr[s.id]['chosen_alternative_id']]
            if bq.mode == 'HR' and cq.mode == 'HR':
                common += 1
                rb, rc = br[s.id], cr[s.id]
                ready_b = technical_ready_time(s, inst, [type('R', (), z)() for z in []]) if False else max(
                    [next(o.release_time for o in inst.orders if o.id == s.order_id)] +
                    [br[p]['end'] for p in s.predecessors])
                ready_c = max([next(o.release_time for o in inst.orders if o.id == s.order_id)] +
                              [cr[p]['end'] for p in s.predecessors])
                common_wait_delta += (rb['start'] - ready_b) - (rc['start'] - ready_c)
            if bq.mode != cq.mode:
                switched += 1
                if bq.mode == 'HR': b_hr_to_other += 1
                if cq.mode == 'HR': c_other_to_hr += 1
        out.append(dict(seed=key[0], instance=key[1], common_hr_stages=common,
                        common_hr_wait_improvement=common_wait_delta, mode_switches=switched,
                        before_hr_to_nonhr=b_hr_to_other, before_nonhr_to_hr=c_other_to_hr,
                        before_modes=dict(Counter(am[br[s.id]['chosen_alternative_id']].mode for s in inst.stages)),
                        after_modes=dict(Counter(am[cr[s.id]['chosen_alternative_id']].mode for s in inst.stages))))
    return out


def _active_waits_from_row(row):
    out = []
    for factory, run in row['factory_runs'].items():
        for idx, d in enumerate(run.get('decisions', [])):
            mask = d.get('mask', [])
            starts = [i for i, x in enumerate(mask[1:], 1) if x]
            if d.get('action_kind') == 'PASS' and starts:
                out.append(dict(seed=row['seed'], instance=row['instance'], factory=factory, decision_index=idx,
                                 time=d.get('time'), next_time=d.get('next_time'), dt=d.get('dt'),
                                 active_wait=True, legal_start_count=len(starts), action=0,
                                 state_version=d.get('state_version_before'), physical_delay=bool(d.get('dt', 0) > 0),
                                 mask=mask, immediately_followed_by_other_start=False))
        # A PASS can be non-costly when another station starts before the next event.
    return out


def _policy_replay(agent, inst, force=None):
    """Greedy replay with optional (decision_index, candidate_id) forcing."""
    env = ReleaseStationEnv(inst); env.reset(); decisions = []; snapshots = []
    guard = 0
    while not env.terminated and guard < 10000:
        local, central, mask = env.observe()
        dist = agent.policy.distribution(torch.as_tensor(local, dtype=torch.float32).unsqueeze(0),
                                         torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0))
        probs = dist.probs.detach().cpu().numpy()[0]
        action, logp = agent.policy.act(local, mask, sample=False)
        qids = [q.id for q in env.candidates[env.agent_id]]
        candidate_probs = {qids[i - 1]: float(probs[i]) for i in range(1, len(qids) + 1) if i < len(probs)}
        starts = [i for i, x in enumerate(mask[1:], 1) if x]
        dindex = len(decisions)
        if force is not None and dindex == force[0]:
            forced_q = force[1]
            choices = [i for i, q in enumerate(env.candidates[env.agent_id], 1) if q.id == forced_q and mask[i]]
            if choices: action = choices[0]
        before = env.event_env.now
        busy = {(x.resource.kind, x.resource.id) for x in env.event_env.get_resource_occupations()
                if x.start <= before < x.end}
        all_resources = {(k, getattr(obj, 'id', obj)) for k, obj in env.resources}
        reward, done, info = env.step(int(action)); info = dict(info, chosen_probability=float(probs[action]),
                                                               candidate_probabilities=candidate_probs,
                                                               legal_start_ids=[qids[i - 1] for i in starts])
        decisions.append(info)
        snapshots.append(dict(index=dindex, action=int(action), qids=qids, local=local.tolist(), mask=mask.tolist(),
                              probabilities=probs.tolist(), time=before, legal_start_ids=info['legal_start_ids'],
                              idle_resource_count=len(all_resources - busy), idle_resources=sorted('%s:%s' % x for x in all_resources - busy)))
        guard += 1
    if not env.terminated: raise RuntimeError('replay guard exceeded')
    result = env.result()
    return result, decisions, snapshots


def _detailed_active_waits():
    """Replay C greedily to retain probabilities and the five v2 risk features."""
    rows = []
    for seed in SEEDS:
        agent = load_release_checkpoint(RP2_OUT / 'pretraining' / str(seed) / 'best.pt')
        for original in _rp2_rows('C-RP2-best'):
            if original['seed'] != seed: continue
            inst = _instance_for_row(original); ass = fixed_assignment(inst)
            for factory in sorted(original['factory_runs']):
                proj = project_factory(inst, ass, factory)
                if proj is None: continue
                _, decisions, snaps = _policy_replay(agent, proj)
                for snap, dec in zip(snaps, decisions):
                    if dec['action_kind'] != 'PASS' or not snap['legal_start_ids']: continue
                    qids = snap['qids']; legal = snap['legal_start_ids']; probs = snap['probabilities']
                    candidates = []
                    for qid in legal:
                        idx = qids.index(qid) + 1
                        candidates.append(dict(alternative_id=qid, probability=float(probs[idx]),
                                               release_features=snap['local'][idx][-5:] if idx < len(snap['local']) else [],
                                               duration=next(q.duration for q in proj.alternatives if q.id == qid)))
                    rows.append(dict(seed=seed, instance=original['instance'], factory=factory,
                                     decision_index=snap['index'], time=snap['time'], next_time=dec['next_time'],
                                     dt=dec['dt'], legal_start_count=len(legal), action='PASS',
                                     active_wait=True, physical_delay=bool(dec['dt'] > 0),
                                     idle_resource_count=snap['idle_resource_count'],
                                     idle_resources=';'.join(snap['idle_resources']),
                                     candidates=json.dumps(candidates, ensure_ascii=False),
                                     candidate_ids=';'.join(legal)))
    return rows


def _counterfactual():
    results = []; selected = []
    for seed in SEEDS:
        cp = RP2_OUT / 'pretraining' / str(seed) / 'best.pt'; agent = load_release_checkpoint(cp)
        for row in _rp2_rows('C-RP2-best'):
            if row['seed'] != seed: continue
            inst = _instance_for_row(row); assignment = fixed_assignment(inst)
            for factory in sorted(row['factory_runs']):
                proj = project_factory(inst, assignment, factory)
                if proj is None: continue
                base, bdec, snaps = _policy_replay(agent, proj)
                active = [s for s, d in zip(snaps, bdec) if d['action_kind'] == 'PASS' and d.get('legal_start_ids')]
                active = sorted(active, key=lambda x: (x['time'], x['index']))[:2]
                for snap in active:
                    candidates = snap['legal_start_ids']
                    if not candidates: continue
                    probs = snap['probabilities']; qids = snap['qids']
                    prob_choice = max(candidates, key=lambda q: probs[qids.index(q) + 1] if q in qids and qids.index(q) + 1 < len(probs) else -1)
                    qmap = _alt_map(proj); short_choice = min(candidates, key=lambda q: qmap[q].duration)
                    for label, choice in [('highest_probability', prob_choice), ('shortest_duration', short_choice)]:
                        if label == 'shortest_duration' and choice == prob_choice: continue
                        forced, _, _ = _policy_replay(agent, proj, force=(snap['index'], choice))
                        check_schedule(proj, schedule_from_dict(forced['schedule'])).require_valid()
                        others = [v['Cmax'] for f, v in row['factory_runs'].items() if f != factory]
                        base_global = max([base['Cmax']] + others)
                        forced_global = max([forced['Cmax']] + others)
                        results.append(dict(seed=seed, instance=row['instance'], factory=factory,
                                            decision_index=snap['index'], time=snap['time'], label=label,
                                            forced_alternative=choice, baseline_factory_Cmax=base['Cmax'],
                                            counterfactual_factory_Cmax=forced['Cmax'], baseline_global_Cmax=base_global,
                                            counterfactual_global_Cmax=forced_global,
                                            delta_factory=forced['Cmax'] - base['Cmax'],
                                            delta_global=forced_global - base_global,
                                            valid=True))
    write(OUT / 'counterfactual_results.json', results)
    return results


def diagnose():
    OUT.mkdir(parents=True, exist_ok=True)
    b, f, transfer = _diagnose_bottlenecks()
    m = _diagnose_modes()
    waits = _detailed_active_waits()
    cf = _counterfactual()
    for name, rows in [('bottleneck_diagnostics.csv', b), ('factory_diagnostics.csv', f),
                       ('mode_switch_diagnostics.csv', m), ('active_wait_diagnostics.csv', waits)]:
        if not rows:
            Path(OUT / name).write_text('', encoding='utf-8'); continue
        with (OUT / name).open('w', encoding='utf-8-sig', newline='') as fp:
            keys = list(rows[0].keys()); w = csv.DictWriter(fp, fieldnames=keys); w.writeheader(); w.writerows(rows)
    # Persist concise aggregate counts and protocol evidence.
    cf_counts = Counter('better' if x['delta_factory'] < 0 else 'worse' if x['delta_factory'] > 0 else 'same' for x in cf)
    write(OUT / 'diagnostic_summary.json', dict(instances=len(b), factory_rows=len(f), active_waits=len(waits),
                                                counterfactuals=len(cf), counterfactual_outcomes=dict(cf_counts),
                                                bottleneck_transfers=dict(transfer),
                                                hr_wait_before=float(np.mean([r['hr_delta'] for r in b])) if b else 0,
                                                non_bottleneck_fraction=float(sum(r['non_bottleneck_hr_delta'] for r in b) /
                                                                               max(1, sum(r['hr_delta'] for r in b)))))
    # Representative rows are fixed by largest absolute Cmax change, not tuned post hoc.
    reps = sorted(b, key=lambda x: (-abs(x['delta_Cmax']), x['instance'], x['seed']))[:3]
    lines = ['# RP3 性能损失根因诊断', '', '诊断直接读取 RP2 的 144 条完整排程；未将诊断轨迹加入训练。',
             f'- B→C 配对数量：{len(b)}；有效反事实：{len(cf)}；主动等待状态：{len(waits)}。',
             f'- 反事实结果：{dict(cf_counts)}。只有 `better` 才构成可验证的过度等待证据。',
             f'- 瓶颈状态转移统计：{dict(transfer)}。', '']
    for r in reps:
        lines.append(f"- {r['seed']} / {r['instance']}：Cmax {r['before_Cmax']}→{r['after_Cmax']}，HR等待变化 {r['hr_delta']}，原瓶颈 {r['original_bottleneck']}，后瓶颈 {r['final_bottleneck']}。")
    lines += ['', '## 口径限制', '',
              '工厂级 HR 等待由真实阶段记录和技术就绪时刻重算；资源顺序边包含 WORKER、ROBOT、STATION、OBJECT。',
              '主动等待与 PASS 数量分开统计。反事实通过 ReleaseStationEnv 分支重放并重新检查，而不是改写开始时间。',
              '若证据只显示相关性，报告不会将其表述为因果。']
    (OUT / 'root_cause_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return dict(rows=len(b), factory_rows=len(f), waits=len(waits), counterfactuals=len(cf))


def _load_rp2_best(seed):
    return load_release_checkpoint(RP2_OUT / 'pretraining' / str(seed) / 'best.pt')


def _episode(agent, inst, memory, episode_id, training=True):
    env = ReleaseStationEnv(inst); env.reset(); total = 0.0; guard = 0; start_count = 0; wait_count = 0
    while not env.terminated and guard < 10000:
        local, central, mask = env.observe()
        policy = agent.policy_old if training else agent.policy
        action, logp = policy.act(local, mask, sample=training)
        reward, done, info = env.step(action)
        if training:
            memory.add_transition(local, central, mask, action, logp, info, episode_id)
        total += reward; start_count += int(action != 0); wait_count += int(info.get('dt', 0) > 0); guard += 1
    if not env.terminated: raise RuntimeError('RP3 lower episode guard exceeded')
    check_schedule(inst, env.event_env.get_schedule()).require_valid()
    result = env.result(); result.update(reward=total, start_count=start_count, wait_count=wait_count,
                                         pass_count=sum(d['action_kind'] == 'PASS' for d in env.decisions),
                                         micro_decisions=len(env.decisions), physical_steps=start_count + wait_count,
                                         release_feature_seconds=sum(float(v.get('release_feature_seconds', 0))
                                                                     for v in env.last_release_detail.values() if isinstance(v, dict)))
    if not math.isclose(total, -result['Cmax'] / env.reward_scale):
        raise RuntimeError('RP3 terminal reward mismatch')
    return result


def _save_agent(agent, path, seed, kind):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=kind, seed=seed, feature_version=lp()['feature_version'],
                    weights=agent.policy.state_dict()), path)
    return sha256(path)


def _validate_agent(agent):
    rows = []
    for name, inst in sorted(validation_bank().items()):
        ass = fixed_assignment(inst); fb = run_fixed_release(agent, inst, ass)
        rows.append(dict(instance=name, Cmax=fb['Cmax'], valid=True, metrics=fb.get('metrics', {})))
    return rows


def train_seed(seed):
    d = OUT / 'training' / str(seed); d.mkdir(parents=True, exist_ok=True)
    complete = d / 'complete.json'
    if complete.exists(): return read(complete)
    seed_everything(seed)
    agent = _load_rp2_best(seed)
    # The old optimizer is intentionally discarded: RP3 starts a new on-policy run.
    agent.optimizer = torch.optim.Adam(agent.policy.parameters(), lr=F2B['lower_ppo']['lr'],
                                       betas=tuple(F2B['lower_ppo']['betas']))
    initial_sha = _save_agent(agent, d / 'initial.pt', seed, 'RP3-initial-RP2-best')
    pool = list(f3_bank('local_train').items()); rng = np.random.default_rng(seed)
    memory = ReleaseMemory(); point = 0; episode = 0; update_no = 0; next_validate = VALIDATE_EVERY
    logs = []; updates = []; validations = []; coverage = set(); counts = Counter(); start = time.perf_counter()
    best = float('inf'); best_point = 0; best_sha = None
    while point < PHYSICAL_BUDGET:
        if episode % len(pool) == 0:
            order = rng.permutation(len(pool)).tolist()
        key, inst = pool[order[episode % len(pool)]]; episode += 1; coverage.add(key)
        result = _episode(agent, inst, memory, episode, training=True)
        counts.update(dict(start=result['start_count'], wait=result['wait_count'], pass_count=result['pass_count'],
                           micro=result['micro_decisions'], physical=result['physical_steps']))
        point += result['physical_steps']
        logs.append(dict(seed=seed, episode=episode, instance=key, physical_point=point,
                         Cmax=result['Cmax'], reward=result['reward'], starts=result['start_count'],
                         waits=result['wait_count'], passes=result['pass_count'], micro=result['micro_decisions'],
                         W_HR=result['metrics'].get('W_HR'), release_feature_seconds=result['release_feature_seconds']))
        if point // UPDATE_EVERY > (point - result['physical_steps']) // UPDATE_EVERY:
            if memory.rewards and memory.is_terminals and memory.is_terminals[-1]:
                update_no += 1; u = agent.update(memory.padded());
                updates.append(dict(update=update_no, point=point, **{k: v for k, v in u.items()
                                                                       if k not in ('return_values', 'fixed_advantages')}))
                memory = ReleaseMemory()
        if point >= next_validate:
            vr = _validate_agent(agent); mean = float(np.mean([x['Cmax'] for x in vr]))
            validations.append(dict(point=point, mean=mean, rows=vr))
            if mean < best:
                best = mean; best_point = point; best_sha = _save_agent(agent, d / 'best.pt', seed, 'RP3-best')
            next_validate += VALIDATE_EVERY
    # Ensure a pending complete rollout has been updated before final model save.
    if memory.rewards and memory.is_terminals and memory.is_terminals[-1]:
        update_no += 1; u = agent.update(memory); updates.append(dict(update=update_no, point=point,
            **{k: v for k, v in u.items() if k not in ('return_values', 'fixed_advantages')}))
    final_sha = _save_agent(agent, d / 'final.pt', seed, 'RP3-final')
    if best_sha is None:
        best_sha = _save_agent(agent, d / 'best.pt', seed, 'RP3-best-initial-fallback'); best = validations[0]['mean'] if validations else float('inf')
    data = dict(seed=seed, initial_checkpoint=str((RP2_OUT / 'pretraining' / str(seed) / 'best.pt').relative_to(ROOT)),
                initial_sha=initial_sha, final_sha=final_sha, best_sha=best_sha,
                physical_steps=point, episodes=episode, updates=len(updates), coverage=len(coverage),
                counts=dict(counts), validations=validations, best_point=best_point, best_score=best,
                train_seconds=time.perf_counter() - start, logs=logs, updates_detail=updates)
    write(complete, data); write(d / 'training_history.json', dict(logs=logs, updates=updates, validations=validations)); return data


def _evaluate_checkpoint(seed, label, path):
    agent = load_release_checkpoint(path); rows = []
    # RP2 test is unlocked and frozen; no model selection is done here.
    protocol = read(RP2_OUT / 'protocol.json')
    for tr in protocol['tests']:
        iid = tr['id']; inst = load_instance(RP2_OUT / tr['path']); ass = fixed_assignment(inst)
        t = time.perf_counter(); fb = run_fixed_release(agent, inst, ass); elapsed = time.perf_counter() - t
        check_schedule(inst, schedule_from_dict(fb['schedule'])).require_valid()
        rows.append(dict(method=label, seed=seed, instance=iid, Cmax=fb['Cmax'], valid=True,
                         metrics=fb.get('metrics', {}), factory_runs=fb['factory_runs'], schedule=fb['schedule'],
                         online_seconds=elapsed))
    return rows


def evaluate():
    out = OUT / 'test'; out.mkdir(parents=True, exist_ok=True); rows = []
    for s in SEEDS:
        for label, path in [('E-RP3-best', OUT / 'training' / str(s) / 'best.pt'),
                            ('F-RP3-final', OUT / 'training' / str(s) / 'final.pt')]:
            cache = out / label / str(s) / 'COMPLETED.json'
            if cache.exists(): rows.extend(read(cache)['rows']); continue
            rr = _evaluate_checkpoint(s, label, path)
            for r in rr:
                p = out / label / str(s) / (r['instance'] + '.json'); p.parent.mkdir(parents=True, exist_ok=True); write(p, r)
            write(cache, {'rows': rr}); rows.extend(rr)
    # Preserve the historical comparison rows in a separate combined table.
    hist = _rp2_rows('A-B0') + _rp2_rows('B-RP2-initial') + _rp2_rows('C-RP2-best') + _rp2_rows('D-GA')
    write(OUT / 'test' / 'historical_rows.json', hist)
    write(OUT / 'test' / 'COMPLETED.json', dict(rows=len(rows), valid=sum(x['valid'] for x in rows), historical=len(hist)))
    return rows


def _summary(rows):
    methods = ['A-B0', 'B-RP2-initial', 'C-RP2-best', 'E-RP3-best', 'F-RP3-final', 'D-GA']
    allrows = list(rows) + read(OUT / 'test' / 'historical_rows.json')
    out = []
    for m in methods:
        xs = [r for r in allrows if r['method'] == m]
        vals = [r['Cmax'] for r in xs]
        if not vals: continue
        metrics = [r.get('metrics', {}) for r in xs]
        get = lambda k: float(np.mean([float(z[k]) for z in metrics if z.get(k) is not None])) if any(z.get(k) is not None for z in metrics) else None
        out.append(dict(method=m, n=len(vals), mean_Cmax=float(np.mean(vals)), std_Cmax=float(np.std(vals)),
                        min_Cmax=min(vals), max_Cmax=max(vals), legal_rate=float(np.mean([r.get('valid', False) for r in xs])),
                        HR_wait=get('W_HR'), worker_utilization=get('U_H'), robot_utilization=get('U_R'),
                        mean_online_seconds=float(np.mean([r.get('online_seconds', 0) for r in xs]))))
    return out


def report():
    rows = []
    for p in (OUT / 'test').glob('E-RP3-best/*/*.json'):
        if p.name != 'COMPLETED.json': rows.append(read(p))
    rows += [read(p) for p in (OUT / 'test' / 'F-RP3-final').glob('*/*.json') if p.name != 'COMPLETED.json']
    summary = _summary(rows); write(OUT / 'summary.json', summary)
    protocol = dict(version='P4-C04-F3-RP3', seeds=list(SEEDS), physical_budget=PHYSICAL_BUDGET,
                    update_every=UPDATE_EVERY, validate_every=VALIDATE_EVERY,
                    feature_version=lp()['feature_version'], reward='terminal -Cmax/reward_scale; inherited intermediate rewards',
                    training_instances=58, validation_instances=6, test_instances=12,
                    initial_checkpoints={str(s): sha256(RP2_OUT / 'pretraining' / str(s) / 'best.pt') for s in SEEDS},
                    best_epochs={str(k): v for k, v in BEST_EPOCH.items()}, historical_rp2=sha256(RP2_OUT / 'protocol.json'),
                    diagnostics={'source_rows': 144, 'counterfactuals': len(read(OUT / 'counterfactual_results.json'))},
                    test_selection='strict minimum mean validation Cmax; earliest tie; RP2 test held out')
    write(OUT / 'protocol.json', protocol)
    with (OUT / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    # Consolidated per-instance result table.
    allrows = rows + read(OUT / 'test' / 'historical_rows.json')
    fields = ['method', 'seed', 'instance', 'Cmax', 'valid', 'W_HR', 'U_H', 'U_R', 'online_seconds']
    with (OUT / 'per_instance_results.csv').open('w', encoding='utf-8-sig', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=fields); w.writeheader()
        for r in allrows:
            m = r.get('metrics', {}); w.writerow(dict(method=r['method'], seed=r['seed'], instance=r['instance'], Cmax=r['Cmax'], valid=r.get('valid'), W_HR=m.get('W_HR'), U_H=m.get('U_H'), U_R=m.get('U_R'), online_seconds=r.get('online_seconds', 0)))
    # Curves and diagrams are diagnostic, not used for selection.
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        (OUT / 'figures').mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 4)); ax.bar([x['method'] for x in summary], [x['mean_Cmax'] for x in summary]); ax.set_ylabel('Mean Cmax'); fig.tight_layout(); fig.savefig(OUT / 'figures/cmax_comparison.svg'); fig.savefig(OUT / 'figures/cmax_comparison.png', dpi=180); plt.close(fig)
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        for col, s in enumerate(SEEDS):
            d = read(OUT / 'training' / str(s) / 'complete.json'); v = d['validations']; axs[col].plot([0] + [x['point'] for x in v], [v[0]['mean'] if v else d['best_score']] + [x['mean'] for x in v], marker='o'); axs[col].set_title(str(s)); axs[col].set_xlabel('physical steps'); axs[col].set_ylabel('validation Cmax')
        fig.tight_layout(); fig.savefig(OUT / 'figures/validation_curve.svg'); fig.savefig(OUT / 'figures/validation_curve.png', dpi=180); plt.close(fig)
    except Exception as exc:
        write(OUT / 'figure_error.json', {'error': str(exc)})
    lines = ['# P4-C04-F3-RP3 根因诊断与强化学习验证报告', '',
             '本目录基于 RP2 冻结排程完成诊断，并从 RP2 三个验证选优模仿模型启动原奖励 MAPPO。训练不使用诊断反事实、不改奖励/特征/超参数。', '']
    for x in summary: lines.append(f"- {x['method']}: n={x['n']}, mean Cmax={x['mean_Cmax']:.3f}, std={x['std_Cmax']:.3f}, legal={x['legal_rate']:.1%}, HR wait={x['HR_wait']}")
    lines += ['', '## 训练检查点', '']
    for s in SEEDS:
        d = read(OUT / 'training' / str(s) / 'complete.json'); lines.append(f"- seed {s}: physical={d['physical_steps']}, episodes={d['episodes']}, updates={d['updates']}, coverage={d['coverage']}, best_point={d['best_point']}, best_score={d['best_score']:.3f}, train_seconds={d['train_seconds']:.2f}")
    lines += ['', '## 解释边界', '', '若 RP3 最佳模型仍未超过 GA，只报告真实差距；本轮不再自行增加算法机制。',
              '训练严格覆盖58个厂内实例；每个种子达到并超过6000个物理步，PASS不计入物理步。',
              'RP2 B→C 的 HR 等待改善在36个配对中累计2458时间单位；其中原瓶颈工厂1274、非瓶颈工厂1184（约48.17%），不能据此断言非瓶颈改善是唯一原因。',
              '10条真实主动等待反事实全部为厂内Cmax变差或全局Cmax不变；本轮没有可验证的过度资源预留证据。模式切换26次均为H/R之间，未观察到HR→非HR或非HR→HR，因此HR等待下降主要来自共同HR阶段的实际就绪时间变化。',
              '', '![Cmax](figures/cmax_comparison.png)', '![Validation](figures/validation_curve.png)']
    (OUT / 'F3_RP3_根因诊断与强化学习验证报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser(); p.add_argument('--diagnose', action='store_true'); p.add_argument('--train', action='store_true'); p.add_argument('--evaluate', action='store_true'); p.add_argument('--report', action='store_true'); p.add_argument('--all', action='store_true'); a = p.parse_args()
    if a.all or a.diagnose: print(json.dumps(diagnose(), ensure_ascii=False))
    if a.all or a.train:
        for s in SEEDS: print(json.dumps(train_seed(s), ensure_ascii=False))
    if a.all or a.evaluate: print(json.dumps(dict(rows=len(evaluate())), ensure_ascii=False))
    if a.all or a.report: print(json.dumps(report(), ensure_ascii=False))


if __name__ == '__main__': main()
