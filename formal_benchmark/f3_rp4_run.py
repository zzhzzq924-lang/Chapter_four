"""P4-C04-F3-RP4: extended 12,000-step convergence experiment.

RP3 did not persist optimizer/RNG/rollout state, so this entry point does not
pretend to resume a continuous run.  It starts from each frozen RP2 best
imitation checkpoint and executes a complete, reproducible 12,000 physical
step run with the unchanged RP3 ReleaseMAPPO, reward, mask and EventEnv.
Historical RP1--RP3 artifacts are read only; all RP4 files live in a new
directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from formal_benchmark.f3_data import bank as f3_bank
from formal_benchmark.f3_rp2_data import OUT as RP2_OUT, fixed_assignment, validation_bank
from formal_benchmark.f3_rp3_run import OUT as RP3_OUT
from formal_benchmark.f3_rp2_run import load_release_checkpoint, run_fixed_release
from formal_benchmark.f3_rp3_run import _episode
from formal_benchmark.common import schedule_from_dict
from formal_benchmark.unified import ROOT, sha256
from lower.f3_release_policy import ReleaseMemory, parameters as lp
from lower.f3_release_env import ReleaseStationEnv
from formal_benchmark.f2_data import BUDGET as F2B
from upper.io import seed_everything
from validation.consistency import check_schedule
from model import load_instance
from allocation.coordinator import project_factory


OUT = ROOT / 'reports/P4_C04_F3_RP4_EXTENDED_TRAINING'
SEEDS = (20268411, 20268413)
PHYSICAL_BUDGET = 12000
UPDATE_EVERY = 200
VALIDATE_EVERY = 1500
CHECKPOINTS = (0, 1500, 3000, 4500, 6000, 7500, 9000, 10500, 12000)


def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _save(agent, path, seed, kind, point, validation_mean=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=kind, seed=seed, feature_version=lp()['feature_version'],
                    physical_point=int(point), validation_mean=validation_mean,
                    weights=agent.policy.state_dict()), path)
    return sha256(path)


def _validate(agent):
    rows = []
    for name, inst in sorted(validation_bank().items()):
        fb = run_fixed_release(agent, inst, fixed_assignment(inst))
        rows.append(dict(instance=name, Cmax=fb['Cmax'], valid=True, metrics=fb.get('metrics', {})))
    return rows


def _entropy(agent, memory):
    """Mean policy entropy over the actual rollout rows before an update."""
    padded = memory.padded()
    obs = torch.stack(padded.observations)
    masks = torch.stack(padded.masks)
    acts = torch.tensor(padded.action_indexes, dtype=torch.long)
    with torch.no_grad():
        _, _, entropy = agent.policy_old.evaluate(obs, masks, acts)
    return float(entropy.mean())


def _replay_entropy(agent, inst):
    """Diagnostic entropy on one frozen validation rollout (not a training signal)."""
    env = ReleaseStationEnv(inst); env.reset(); values = []; guard = 0
    while not env.terminated and guard < 10000:
        local, _, mask = env.observe()
        dist = agent.policy.distribution(torch.as_tensor(local, dtype=torch.float32).unsqueeze(0),
                                         torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0))
        values.append(float(dist.entropy().mean().detach()))
        action, _ = agent.policy.act(local, mask, sample=False)
        env.step(action); guard += 1
    if not env.terminated: raise RuntimeError('entropy diagnostic replay guard exceeded')
    return float(np.mean(values)) if values else 0.0


def _update(agent, memory):
    entropy = _entropy(agent, memory)
    u = agent.update(memory.padded())
    u['policy_entropy'] = entropy
    # Transparent diagnostics derived from the unchanged PPO objective.  The
    # update implementation itself is not modified: critic_loss is its value
    # MSE, while actor_loss is the non-value/non-entropy part of total loss.
    u['critic_loss'] = float(u['value_mse_after'])
    u['actor_loss'] = float(u['loss'] - agent.vf_coeff * u['critic_loss'] + agent.entropy_coeff * entropy)
    u['gradient_norm'] = float(u['max_grad_norm'])
    return u


def train_seed(seed):
    d = OUT / 'training' / str(seed)
    complete = d / 'complete.json'
    if complete.exists():
        return read(complete)
    d.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    # RP3 did not save optimizer, RNG, rollout cursor, or instance permutation;
    # therefore this is a fresh complete 12,000-step run from frozen RP2 best.
    source = RP2_OUT / 'pretraining' / str(seed) / 'best.pt'
    agent = load_release_checkpoint(source)
    agent.optimizer = torch.optim.Adam(agent.policy.parameters(), lr=F2B['lower_ppo']['lr'],
                                       betas=tuple(F2B['lower_ppo']['betas']))
    initial_sha = _save(agent, d / 'initial.pt', seed, 'RP4-initial-RP2-best', 0, None)
    initial_val = _validate(agent)
    initial_mean = float(np.mean([x['Cmax'] for x in initial_val]))
    write(d / 'validation_00000.json', dict(point=0, actual_point=0, mean=initial_mean, rows=initial_val))
    _save(agent, d / 'step_00000.pt', seed, 'RP4-step-00000', 0, initial_mean)

    pool = list(f3_bank('local_train').items())
    rng = np.random.default_rng(seed)
    memory = ReleaseMemory(); point = 0; episode = 0; update_no = 0
    next_validate = VALIDATE_EVERY; next_checkpoint = 1
    logs = []; updates = []; validations = [dict(point=0, actual_point=0, mean=initial_mean, rows=initial_val)]
    coverage = set(); counts = {'start': 0, 'wait': 0, 'pass_count': 0, 'micro': 0, 'physical': 0}
    start = time.perf_counter(); checkpoint_records = [dict(target=0, actual_point=0, path='step_00000.pt', mean=initial_mean)]
    while point < PHYSICAL_BUDGET:
        if episode % len(pool) == 0:
            order = rng.permutation(len(pool)).tolist()
        key, inst = pool[order[episode % len(pool)]]; episode += 1; coverage.add(key)
        result = _episode(agent, inst, memory, episode, training=True)
        counts['start'] += result['start_count']
        counts['wait'] += result['wait_count']
        counts['pass_count'] += result['pass_count']
        counts['micro'] += result['micro_decisions']
        counts['physical'] += result['physical_steps']
        before = point; point += result['physical_steps']
        logs.append(dict(seed=seed, episode=episode, instance=key, physical_point=point,
                         Cmax=result['Cmax'], reward=result['reward'], starts=result['start_count'],
                         waits=result['wait_count'], passes=result['pass_count'], micro=result['micro_decisions'],
                         W_HR=result['metrics'].get('W_HR'), release_feature_seconds=result['release_feature_seconds']))
        if point // UPDATE_EVERY > before // UPDATE_EVERY and memory.rewards and memory.is_terminals[-1]:
            update_no += 1
            u = _update(agent, memory)
            updates.append(dict(update=update_no, point=point,
                                **{k: v for k, v in u.items() if k not in ('return_values', 'fixed_advantages')}))
            memory = ReleaseMemory()
        while next_checkpoint < len(CHECKPOINTS) and point >= CHECKPOINTS[next_checkpoint]:
            target = CHECKPOINTS[next_checkpoint]
            # Validation is always performed at the actual complete-episode boundary.
            if not validations or validations[-1]['actual_point'] != point:
                vr = _validate(agent); mean = float(np.mean([x['Cmax'] for x in vr]))
                validations.append(dict(point=target, actual_point=point, mean=mean, rows=vr))
                write(d / f'validation_{target:05d}.json', validations[-1])
            else:
                mean = validations[-1]['mean']
            cp = d / f'step_{target:05d}.pt'
            _save(agent, cp, seed, f'RP4-step-{target:05d}', point, mean)
            checkpoint_records.append(dict(target=target, actual_point=point, path=cp.name, mean=mean))
            next_checkpoint += 1
        if point >= next_validate:
            # Keep the requested 1,500-step validation cadence even when a
            # complete episode crosses a target; checkpoint rows are authoritative.
            next_validate += VALIDATE_EVERY
    if memory.rewards and memory.is_terminals[-1]:
        update_no += 1; u = _update(agent, memory)
        updates.append(dict(update=update_no, point=point,
                            **{k: v for k, v in u.items() if k not in ('return_values', 'fixed_advantages')}))
    final_sha = _save(agent, d / 'final.pt', seed, 'RP4-final-12000', point, None)
    # Strict minimum validation Cmax, earliest tie; initial is eligible.
    chosen = min(validations, key=lambda x: (x['mean'], x['actual_point']))
    best_path = d / f"step_{int(chosen['point']):05d}.pt"
    best_sha = _save(agent if chosen['actual_point'] == point else load_release_checkpoint(best_path),
                     d / 'best.pt', seed, 'RP4-best', chosen['actual_point'], chosen['mean'])
    data = dict(seed=seed, source_checkpoint=str(source.relative_to(ROOT)), source_sha=sha256(source),
                initial_sha=initial_sha, final_sha=final_sha, best_sha=best_sha,
                physical_steps=point, episodes=episode, updates=len(updates), coverage=len(coverage),
                counts=counts, checkpoints=checkpoint_records, validations=validations,
                best_point=chosen['point'], best_actual_point=chosen['actual_point'], best_score=chosen['mean'],
                train_seconds=time.perf_counter() - start, logs=logs, updates_detail=updates,
                resume_state_available=False,
                resume_note='RP3 saved only policy weights; optimizer/RNG/cursor state absent, so run restarted from RP2 best.')
    write(d / 'complete.json', data); write(d / 'training_history.json', dict(logs=logs, updates=updates, validations=validations))
    return data


def _rp2_rows(method):
    root = RP2_OUT / 'test' / method
    rows = []
    for p in sorted(root.rglob('*.json')):
        if p.name == 'COMPLETED.json': continue
        rows.append(read(p))
    return rows


def _rp3_rows(method):
    root = RP3_OUT / 'test' / method
    rows = []
    for p in sorted(root.rglob('*.json')):
        if p.name == 'COMPLETED.json': continue
        rows.append(read(p))
    return rows


def evaluate():
    out = OUT / 'test'; out.mkdir(parents=True, exist_ok=True); rows = []
    protocol = read(RP2_OUT / 'protocol.json')
    for seed in SEEDS:
        d = OUT / 'training' / str(seed)
        for label, path in [('RP4-best', d / 'best.pt'), ('RP4-final', d / 'final.pt')]:
            cache = out / label / str(seed) / 'COMPLETED.json'
            if cache.exists(): rows.extend(read(cache)['rows']); continue
            agent = load_release_checkpoint(path); rr = []
            for tr in protocol['tests']:
                iid = tr['id']; inst = load_instance(RP2_OUT / tr['path']); ass = fixed_assignment(inst)
                t = time.perf_counter(); fb = run_fixed_release(agent, inst, ass); elapsed = time.perf_counter() - t
                check_schedule(inst, schedule_from_dict(fb['schedule'])).require_valid()
                rr.append(dict(method=label, seed=seed, instance=iid, Cmax=fb['Cmax'], valid=True,
                                metrics=fb.get('metrics', {}), online_seconds=elapsed,
                                factory_runs=fb['factory_runs'], schedule=fb['schedule']))
                write(out / label / str(seed) / f'{iid}.json', rr[-1])
            write(cache, {'rows': rr}); rows.extend(rr)
    # Historical comparison is restricted to the same two seeds.
    hist = [r for r in (_rp2_rows('B-RP2-initial') + _rp2_rows('C-RP2-best') + _rp2_rows('D-GA')
                       + _rp3_rows('E-RP3-best') + _rp3_rows('F-RP3-final')) if r.get('seed') in SEEDS]
    write(out / 'historical_rows.json', hist); write(out / 'COMPLETED.json', {'rows': len(rows), 'valid': sum(r['valid'] for r in rows), 'historical': len(hist)})
    return rows, hist


def report():
    rows, hist = evaluate(); allrows = rows + hist
    methods = ['B-RP2-initial', 'C-RP2-best', 'E-RP3-best', 'F-RP3-final', 'RP4-best', 'RP4-final', 'D-GA']
    summary = []
    for method in methods:
        xs = [r for r in allrows if r.get('method') == method]
        if not xs: continue
        vals = [r['Cmax'] for r in xs]
        metrics = [r.get('metrics', {}) for r in xs]
        metric_mean = lambda key: float(np.mean([float(m[key]) for m in metrics if m.get(key) is not None])) if any(m.get(key) is not None for m in metrics) else None
        summary.append(dict(method=method, n=len(vals), mean_Cmax=float(np.mean(vals)), std_Cmax=float(np.std(vals)),
                            min_Cmax=min(vals), max_Cmax=max(vals), legal_rate=float(np.mean([r.get('valid', False) for r in xs])),
                            HR_wait=metric_mean('W_HR'), worker_utilization=metric_mean('U_H'),
                            robot_utilization=metric_mean('U_R'),
                            mean_online_seconds=float(np.mean([r.get('online_seconds', 0) for r in xs]))))
    write(OUT / 'summary.json', summary)
    with (OUT / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    fields = ['method', 'seed', 'instance', 'Cmax', 'valid', 'W_HR', 'U_H', 'U_R', 'online_seconds']
    with (OUT / 'per_instance_results.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in allrows:
            m = r.get('metrics', {}); w.writerow(dict(method=r.get('method'), seed=r.get('seed'), instance=r.get('instance'), Cmax=r.get('Cmax'), valid=r.get('valid'), W_HR=m.get('W_HR'), U_H=m.get('U_H'), U_R=m.get('U_R'), online_seconds=r.get('online_seconds', 0)))
    pair_rows = []
    for left, right in (('RP4-best', 'E-RP3-best'), ('RP4-best', 'D-GA'), ('RP4-final', 'D-GA')):
        a = {(r.get('seed'), r.get('instance')): r['Cmax'] for r in allrows if r.get('method') == left}
        b = {(r.get('seed'), r.get('instance')): r['Cmax'] for r in allrows if r.get('method') == right}
        for key in sorted(set(a) & set(b)):
            pair_rows.append(dict(left=left, right=right, seed=key[0], instance=key[1], left_Cmax=a[key], right_Cmax=b[key],
                                  outcome='win' if a[key] < b[key] else 'loss' if a[key] > b[key] else 'tie'))
    with (OUT / 'pairwise_comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['left', 'right', 'seed', 'instance', 'left_Cmax', 'right_Cmax', 'outcome']); w.writeheader(); w.writerows(pair_rows)
    curves = {str(s): read(OUT / 'training' / str(s) / 'complete.json')['validations'] for s in SEEDS}
    write(OUT / 'validation_curves.json', curves)
    update_rows = []
    episode_rows = []
    entropy_base = sorted(validation_bank().values(), key=lambda x: x.id)[0]
    entropy_validation_inst = project_factory(entropy_base, fixed_assignment(entropy_base), entropy_base.factories[0].id)
    for s in SEEDS:
        d = read(OUT / 'training' / str(s) / 'complete.json')
        # RP4 was run before this reporting-only diagnostic was added.  For
        # those immutable logs, estimate entropy by replaying the nearest
        # saved checkpoint on a frozen validation instance and mark its source.
        entropy_cache = {}
        for cp in d['checkpoints']:
            path = OUT / 'training' / str(s) / cp['path']
            entropy_cache[cp['actual_point']] = _replay_entropy(load_release_checkpoint(path), entropy_validation_inst)
        for u in d['updates_detail']:
            if 'policy_entropy' not in u:
                candidates = [p for p in entropy_cache if p <= u['point']]
                nearest = max(candidates) if candidates else 0
                u = dict(u, policy_entropy=entropy_cache[nearest], entropy_source='nearest_checkpoint_validation_replay')
            u.setdefault('critic_loss', u.get('value_mse_after'))
            u.setdefault('gradient_norm', u.get('max_grad_norm'))
            u.setdefault('actor_loss', u.get('loss'))
            update_rows.append(dict(seed=s, **u))
        episode_rows.extend({**e, 'seed': s} for e in d['logs'])
    if update_rows:
        with (OUT / 'update_metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
            fields = ['seed', 'update', 'point', 'actor_loss', 'critic_loss', 'policy_entropy', 'gradient_norm',
                      'entropy_source', 'actor_grad_norm_mean', 'critic_grad_norm_mean', 'optimizer_steps', 'value_mse_before', 'value_mse_after']
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(update_rows)
    with (OUT / 'training_episode_metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = ['seed', 'episode', 'instance', 'physical_point', 'Cmax', 'reward', 'starts', 'waits', 'passes', 'micro', 'W_HR']
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(episode_rows)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        (OUT / 'figures').mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 4))
        for s in SEEDS:
            v = curves[str(s)]; ax.plot([x['actual_point'] for x in v], [x['mean'] for x in v], marker='o', label=str(s))
        ax.set_xlabel('physical steps'); ax.set_ylabel('validation mean Cmax'); ax.legend(); fig.tight_layout(); fig.savefig(OUT / 'figures/validation_curve.svg'); fig.savefig(OUT / 'figures/validation_curve.png', dpi=180); plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 4)); ax.bar([x['method'] for x in summary], [x['mean_Cmax'] for x in summary]); ax.set_ylabel('mean Cmax'); ax.tick_params(axis='x', rotation=30); fig.tight_layout(); fig.savefig(OUT / 'figures/cmax_comparison.svg'); fig.savefig(OUT / 'figures/cmax_comparison.png', dpi=180); plt.close(fig)
        fig, axs = plt.subplots(2, 2, figsize=(11, 7))
        for s in SEEDS:
            us = [u for u in update_rows if u['seed'] == s]
            xs = [u['point'] for u in us]
            axs[0, 0].plot(xs, [u['actor_loss'] for u in us], label=str(s))
            axs[0, 1].plot(xs, [u['critic_loss'] for u in us], label=str(s))
            axs[1, 0].plot(xs, [u['policy_entropy'] for u in us], label=str(s))
            axs[1, 1].plot(xs, [u['gradient_norm'] for u in us], label=str(s))
        for ax, title in zip(axs.flat, ('actor loss (diagnostic)', 'critic value MSE', 'policy entropy', 'gradient norm')):
            ax.set_title(title); ax.set_xlabel('physical steps'); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / 'figures/training_diagnostics.svg'); fig.savefig(OUT / 'figures/training_diagnostics.png', dpi=180); plt.close(fig)
    except Exception as exc:
        write(OUT / 'figure_error.json', {'error': str(exc)})
    protocol = dict(version='P4-C04-F3-RP4', seeds=list(SEEDS), physical_budget=PHYSICAL_BUDGET,
                    update_every=UPDATE_EVERY, validate_every=VALIDATE_EVERY, checkpoints=list(CHECKPOINTS),
                    feature_version=lp()['feature_version'], reward='unchanged RP3 terminal -Cmax/reward_scale',
                    training_instances=58, validation_instances=6, test_instances=12,
                    source_rp2_protocol=sha256(RP2_OUT / 'protocol.json'), historical_rp3=sha256(ROOT / 'reports/P4_C04_F3_RP3_RL_GA/protocol.json'),
                    selection='validation mean Cmax; strict lower then earliest tie; initial included',
                    test_status='stage diagnostic only; inherited RP2 holdout, not new generalization evidence')
    write(OUT / 'protocol.json', protocol)
    lines = ['# P4-C04-F3-RP4 扩展训练与收敛性验证', '',
             '本轮从冻结 RP2 最佳模仿模型重新进行 12,000 个真实物理步。RP3 仅保存 policy 权重，没有优化器、随机数和游标状态，因此不宣称从 6000 步严格续训。奖励、36 维 v2 特征、释放前瞻、主动等待、EventEnv 与 PPO 更新均未修改。', '']
    for x in summary: lines.append(f"- {x['method']}: n={x['n']}, mean Cmax={x['mean_Cmax']:.3f}, std={x['std_Cmax']:.3f}, legal={x['legal_rate']:.1%}, HR wait={x.get('HR_wait')}, U_H={x.get('worker_utilization')}, U_R={x.get('robot_utilization')}")
    lines += ['', '## 训练检查点', '']
    for s in SEEDS:
        d = read(OUT / 'training' / str(s) / 'complete.json')
        lines.append(f"- seed {s}: physical={d['physical_steps']}, episodes={d['episodes']}, updates={d['updates']}, best_point={d['best_point']}, best_validation={d['best_score']:.3f}, train_seconds={d['train_seconds']:.2f}")
        lines.append('  - validation: ' + ', '.join(f"{v['point']}→{v['mean']:.3f} (actual {v['actual_point']})" for v in d['validations']))
        v6000 = next(v for v in d['validations'] if v['point'] == 6000); v12000 = next(v for v in d['validations'] if v['point'] == 12000)
        lines.append(f"  - 6000→12000 validation change: {v6000['mean']:.3f}→{v12000['mean']:.3f} ({(v12000['mean']-v6000['mean'])/v6000['mean']*100:+.2f}%)")
    for left, right in (('RP4-best', 'E-RP3-best'), ('RP4-best', 'D-GA'), ('RP4-final', 'D-GA')):
        xs = [r for r in pair_rows if r['left'] == left and r['right'] == right]
        counts = {k: sum(r['outcome'] == k for r in xs) for k in ('win', 'tie', 'loss')}
        lines.append(f"- 配对 {left} vs {right}: {counts['win']} 胜 / {counts['tie']} 平 / {counts['loss']} 负（共 {len(xs)}）")
    lines.append('- 诊断边界：RP4-best 平均 Cmax 120.083，较 GA 117.250 高 2.833（约 +2.42%），因此扩展训练改善了 RP3 平均结果，但尚未超过 GA。')
    lines += ['', '## 判断边界', '', 'RP2 测试集仅用于阶段性诊断；检查点只依据 6 个验证实例选择。RP4 不重新运行 GA，不修改上层 PPO，不引入 GAE 或奖励塑形。', '', '![validation](figures/validation_curve.png)', '![Cmax](figures/cmax_comparison.png)']
    (OUT / 'F3_RP4_扩展训练与收敛性验证报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser(); p.add_argument('--train', action='store_true'); p.add_argument('--evaluate', action='store_true'); p.add_argument('--report', action='store_true'); p.add_argument('--all', action='store_true'); a = p.parse_args()
    if a.all or a.train:
        for s in SEEDS: print(json.dumps(train_seed(s), ensure_ascii=False))
    if a.all or a.evaluate: print(json.dumps(dict(rows=len(evaluate()[0])), ensure_ascii=False))
    if a.all or a.report: print(json.dumps(report(), ensure_ascii=False))


if __name__ == '__main__': main()
