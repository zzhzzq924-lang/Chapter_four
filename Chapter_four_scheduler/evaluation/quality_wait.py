"""Autonomous WAIT-case inference for RP1 checkpoints (no scripted prefix)."""

import argparse
import json
from pathlib import Path

from engine.examples import wait_instance
from lower.quality import QualityStationEnv
from lower.quality_io import load_policy, sha256
from lower.train import run_episode


def evaluate(checkpoints, output, samples=5):
    instance = wait_instance()
    rows = []
    for checkpoint in checkpoints:
        checkpoint = Path(checkpoint)
        policy = load_policy(checkpoint, QualityStationEnv(instance))
        runs = [run_episode(QualityStationEnv(instance), policy, sample=False)]
        runs += [run_episode(QualityStationEnv(instance), policy, sample=True) for _ in range(samples)]
        rows.append({"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                     "greedy_Cmax": runs[0]["Cmax"], "sampled_Cmax": [r["Cmax"] for r in runs[1:]],
                     "greedy_valid": runs[0]["valid"], "greedy_complete": runs[0]["complete"],
                     "greedy_passes": sum(d["action_kind"] == "PASS" for d in runs[0]["decisions"]),
                     "greedy_global_waits": sum(d.get("global_advance", False) for d in runs[0]["decisions"]),
                     "sampled_valid_complete": [r["valid"] and r["complete"] for r in runs[1:]]})
    result = {"case": "C-stage WAIT14/16 instance", "scripted_paths": {"without_reservation": 16, "with_reservation": 14}, "runs": rows}
    path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--checkpoints", nargs="+", required=True); parser.add_argument("--output", required=True)
    args = parser.parse_args(); print(json.dumps(evaluate(args.checkpoints, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
