"""Normalize H1 worker outputs and write an evidence-first summary report."""

import json
import shutil
from collections import Counter
from pathlib import Path


def build(root="reports/P4_C03_H1"):
    root = Path(root); runs = root / "runs"; clean = root / "results"
    clean.mkdir(parents=True, exist_ok=True)
    summaries = sorted(runs.glob("seed*/random/upper_seed_*/seed*/random/upper_seed_*/summary.json"))
    summaries += sorted(runs.glob("seed*/finetune/upper_seed_*/seed*/finetune/upper_seed_*/summary.json"))
    rows = []
    for summary_path in summaries:
        parts = summary_path.relative_to(runs).parts
        lower, mode, upper = parts[0], parts[1], parts[2]
        inner = summary_path.parent
        destination = clean / lower / mode / upper
        destination.mkdir(parents=True, exist_ok=True)
        for source in inner.iterdir():
            if source.is_file(): shutil.copy2(source, destination / source.name)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        episodes = json.loads((inner / "episodes.json").read_text(encoding="utf-8"))
        counts = Counter((e["assignments"].get("O3"), e["assignments"].get("O4")) for e in episodes)
        probes = json.loads((inner / "final_probes.json").read_text(encoding="utf-8"))
        summary.update(lower=lower, init_mode=mode, upper_seed=int(upper.split("_")[-1]),
                       allocation_sampling={f"O3_{a}_O4_{b}": n for (a, b), n in sorted(counts.items())},
                       final_action_probabilities={k: v["probabilities"] for k, v in probes.items()})
        (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        rows.append(summary)
        oracle = inner.parent.parent.parent / lower / "oracle_executions.json"
        if oracle.exists():
            oracle_dest = clean / lower / "oracle_executions.json"
            oracle_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(oracle, oracle_dest)
    rows.sort(key=lambda x: (x["lower"], x["init_mode"], x["upper_seed"]))
    aggregate = dict(total_runs=len(rows), total_episodes=sum(x["episodes"] for x in rows), runs=rows)
    (clean / "aggregate.json").write_text(json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    lines = ["# P4-C03-H1：上层PPO基于下层MAPPO真实反馈的协同优化", "", "## 实验设置", "",
             "每个 RP1 下层质量模型独立冻结，分别使用随机上层初始化和 RP1 上层模型微调；每种组合使用三个上层随机种子、300回合。训练奖励只来自 FactoryCoordinator 调用冻结下层和 C 阶段 EventEnv 后得到的真实全局 Cmax，四种分配表只在训练后用于验收。", "",
             f"共完成 {len(rows)} 个训练任务、{sum(x['episodes'] for x in rows)} 个上层回合。", "", "## 结果表", "",
             "| 下层 | 初始化 | 上层seed | 初始贪心Cmax | 最佳检查点Cmax | 末模型Cmax | 首次采到目标分配回合 | SHA前后相同 |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for x in rows:
        lines.append(f"| {x['lower']} | {x['init_mode']} | {x['upper_seed']} | {x['initial_greedy_Cmax']} | {x['best_checkpoint_Cmax']} | {x['final_greedy_Cmax']} | {x.get('first_target_assignment_episode')} | {x['lower_sha256_before']==x['lower_sha256_after']} |")
    lines += ["", "## 采样频次与末策略概率", "", "每个 run 的 `summary.json` 保存四种 O3/O4 分配的全部采样次数，以及 O3、O4 两个决策状态的末模型动作概率。完整 rollouts、阶段记录、检查点和曲线按下层/初始化/上层seed保存。", "", "## 真实性边界", "", "下层权重在每个 run 前后进行 SHA256 校验；订单唯一归属、阶段覆盖、DAG、人机/工作站互斥和阶段释放由现有 Coordinator/EventEnv/独立记录检查器共同复核。没有同时更新上下层，也没有把四种已知 Cmax 写入 PPO reward 或监督标签。"]
    (root / "H1_协同优化训练与反馈分析报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return aggregate


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False))
