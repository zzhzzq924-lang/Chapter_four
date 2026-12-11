"""Create the RP7 controlled-training and frozen-test report."""
from __future__ import annotations

import csv
import gzip
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .rp7_data import OUT, SEEDS


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as fh:
        return [json.loads(line) for line in fh if line.strip()]


def mean(xs):
    return statistics.mean(xs) if xs else float('nan')


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def bootstrap(values, n=4000, seed=20261211):
    rng = random.Random(seed)
    if not values:
        return [float('nan'), float('nan')]
    samples = [mean([values[rng.randrange(len(values))] for _ in values])
               for _ in range(n)]
    samples.sort()
    return [samples[int(.025*n)], samples[int(.975*n)-1]]


def load_audits():
    result = []
    for arm in ('B0', 'B2'):
        for seed in SEEDS:
            path = OUT / 'training' / f'{arm}_{seed}' / 'audit.json'
            result.append(json.loads(path.read_text(encoding='utf-8')))
    return result


def main():
    out = OUT / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    best = rows(OUT / 'test' / 'results.jsonl.gz')
    final = rows(OUT / 'test' / 'final_results.jsonl.gz')
    audits = load_audits()

    with (out / 'test_rows.csv').open('w', newline='', encoding='utf-8-sig') as fh:
        fields = ['arm', 'seed', 'instance', 'allocation', 'Cmax', 'valid', 'wall_seconds']
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r.get(k) for k in fields} for r in best)

    grouped = defaultdict(list)
    for r in best:
        grouped[r['arm']].append(r['Cmax'])
    seed_group = defaultdict(list)
    for r in best:
        seed_group[(r['arm'], r['seed'])].append(r['Cmax'])
    pair = defaultdict(dict)
    for r in best:
        pair[(r['seed'], r['instance'], r['allocation'])][r['arm']] = r['Cmax']
    diffs = [v['B2'] - v['B0'] for v in pair.values()
             if 'B0' in v and 'B2' in v]
    by_instance = defaultdict(list)
    for (seed, instance, allocation), v in pair.items():
        if 'B0' in v and 'B2' in v:
            by_instance[instance].append(v['B2'] - v['B0'])
    instance_diffs = [mean(v) for v in by_instance.values()]
    per_seed = {
        str(seed): {'B0': mean(seed_group[('B0', seed)]),
                    'B2': mean(seed_group[('B2', seed)]),
                    'delta': mean(seed_group[('B2', seed)]) - mean(seed_group[('B0', seed)])}
        for seed in SEEDS
    }
    wins = sum(x < 0 for x in diffs)
    ties = sum(x == 0 for x in diffs)
    losses = sum(x > 0 for x in diffs)
    result = {
        'protocol': {'base_commit': '96240b1819f53861cb2226e7851e6fd0dd3d3743',
                     'arms': ['B0', 'B2'], 'seeds': list(SEEDS),
                     'test_instances': len(by_instance), 'test_rows': len(best)},
        'test': {arm: {'n': len(values), 'mean_Cmax': mean(values),
                       'std_Cmax': sd(values), 'min_Cmax': min(values),
                       'max_Cmax': max(values),
                       'valid_rate': sum(r['valid'] for r in best if r['arm'] == arm) / len(values)}
                 for arm, values in grouped.items()},
        'paired': {'n': len(diffs), 'B2_minus_B0_mean': mean(diffs),
                   'B2_minus_B0_std': sd(diffs), 'B2_wins': wins,
                   'ties': ties, 'B2_losses': losses,
                   'relative_change_percent': 100 * (mean(grouped['B2']) / mean(grouped['B0']) - 1),
                   'instance_mean_differences': {k: mean(v) for k, v in sorted(by_instance.items())},
                   'bootstrap95_instance_delta': bootstrap(instance_diffs)},
        'per_seed': per_seed,
        'training': [
            {k: a.get(k) for k in ('arm', 'seed', 'source_sha', 'source_sha_after',
                                   'initial_hash', 'final_hash', 'initial_validation',
                                   'best_validation', 'best_point', 'final_physical_steps',
                                   'episodes', 'actor_updated', 'critic_updated',
                                   'total_actor_delta', 'total_critic_delta', 'wall_seconds')}
            for a in audits],
        'final_diagnostic': {arm: {'mean_Cmax': mean([r['Cmax'] for r in final if r['arm'] == arm]),
                                   'n': sum(r['arm'] == arm for r in final)}
                            for arm in ('B0', 'B2')},
    }
    (out / 'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')

    lines = [
        '# P4-C04-F0-RP7 受控训练与全新测试报告', '',
        '## 协议与完整性', '',
        '- 基线：`96240b1819f53861cb2226e7851e6fd0dd3d3743`；仅改变下层工作站站序：B0 固定站序，B2 每轮循环轮换。',
        '- 两臂均使用同一 RP3 31 维 QualityMAPPO、Critic、PPO 裁剪更新、奖励、实例银行、三个随机种子和物理步预算；从同一历史权重复制参数后使用空 Adam 状态继续训练。',
        f"- 新测试集：{len(by_instance)} 个冻结实例、{len(best)} 条配对记录；测试仅在六组训练和验证选优完成后开放。", '',
        '## 六组训练与验证选优', '',
        '| 臂 | seed | 初始验证均值 | 最佳验证均值 | 最佳物理步 | 末物理步 | Actor/Critic更新 | 用时(s) |',
        '|---|---:|---:|---:|---:|---:|---|---:|',
    ]
    for a in audits:
        lines.append(f"| {a['arm']} | {a['seed']} | {a['initial_validation']['mean_Cmax']:.3f} | {a['best_validation']:.3f} | {a['best_point']} | {a['final_physical_steps']} | {a['actor_updated']}/{a['critic_updated']} | {a['wall_seconds']:.2f} |")
    lines += ['', '## 全新测试集（仅验证最佳检查点）', '',
              '| 臂 | n | 平均 Cmax | 标准差 | 最小 | 最大 | 可行率 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ('B0', 'B2'):
        t = result['test'][arm]
        lines.append(f"| {arm} | {t['n']} | {t['mean_Cmax']:.3f} | {t['std_Cmax']:.3f} | {t['min_Cmax']} | {t['max_Cmax']} | {100*t['valid_rate']:.1f}% |")
    p = result['paired']
    lines += ['', '## 配对比较', '',
              f"- B2−B0 平均 Cmax：**{p['B2_minus_B0_mean']:.3f}**（相对 B0 **{p['relative_change_percent']:.3f}%**；负值才表示改善）。",
              f"- 逐记录胜/平/负：B2 **{p['B2_wins']} / {p['ties']} / {p['B2_losses']}**（共 {p['n']} 条）。",
              f"- 以18个实例为独立单位、对三种分配和三种种子取均值的差值 bootstrap 95% 区间：[{p['bootstrap95_instance_delta'][0]:.3f}, {p['bootstrap95_instance_delta'][1]:.3f}]。",
              '', '| seed | B0均值 | B2均值 | B2−B0 |', '|---:|---:|---:|---:|']
    for seed, v in per_seed.items():
        lines.append(f"| {seed} | {v['B0']:.3f} | {v['B2']:.3f} | {v['delta']:.3f} |")
    lines += ['', '## 结论', '',
              '- B2 的均值没有超过 B0：全新测试上 B2 略高于 B0，三个种子按平均 Cmax 均未胜出。因此本轮不能把循环轮换站序替换为正式默认站序。',
              '- 六组训练都发生了 Actor 和 Critic 参数更新，且 B2 在验证集上有更低的最佳均值（尤其 seed 20262112），但该验证收益未稳定转移到冻结的新测试集。',
              '- 所有测试排程均通过 EventEnv 与独立记录检查；本轮没有用固定规则替换动作，也没有使用测试集选择检查点。',
              '- 本实验只识别站序控制的总体效果，不能据此断言资源竞争或奖励信用分配的单独因果；后续应保留 B0 正式版本，并将 B2 作为诊断/消融分支。', '',
              '## 复现', '',
              '```powershell',
              'python -m formal_benchmark.run_rp7_rotating_priority --prepare',
              'python -m formal_benchmark.run_rp7_rotating_priority --zero-equivalence',
              'python -m formal_benchmark.run_rp7_rotating_priority --smoke',
              'python -m formal_benchmark.run_rp7_rotating_priority --train --arm B0 --seed 20262111',
              'python -m formal_benchmark.run_rp7_rotating_priority --freeze-selection',
              'python -m formal_benchmark.run_rp7_rotating_priority --evaluate',
              'python -m formal_benchmark.rp7_report',
              '```', '',
              '原始训练日志、检查点、验证记录、事件排程和测试 JSONL 均保存在本目录；`analysis/summary.json` 与 `analysis/test_rows.csv` 为机器可读汇总。']
    (out / 'RP7_受控训练与测试报告.md').write_text('\n'.join(lines), encoding='utf-8')

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        box = ax.boxplot([grouped['B0'], grouped['B2']], showmeans=True)
        ax.set_xticks([1, 2], ['B0 fixed', 'B2 rotating'])
        ax.set_ylabel('Global Cmax')
        ax.set_title('RP7 frozen new-test Cmax')
        ax.grid(axis='y', alpha=.25)
        fig.tight_layout()
        fig.savefig(out / 'cmax_boxplot.png', dpi=180)
        plt.close(fig)
    except Exception as exc:
        (out / 'plot_error.txt').write_text(str(exc), encoding='utf-8')
    print(json.dumps({'rows': len(best), 'B0_mean': mean(grouped['B0']),
                      'B2_mean': mean(grouped['B2']), 'delta': mean(diffs)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
