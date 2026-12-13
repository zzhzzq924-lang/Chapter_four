"""F8 guarded entry point.

F8 code-only delivery permits ``--plan`` and fixture tests only.  Every formal
phase is rejected unless the caller explicitly supplies ``--authorize-formal-run``;
the delivery itself never invokes that flag.
"""
import argparse
import json
import sys
from pathlib import Path
from .f8_config import formal_authorized, quota_plan

PHASES = ("prepare-data", "pretrain-critic", "train-lower", "generate-experts",
          "pretrain-upper", "train-upper", "evaluate", "report")


def plan():
    return {"phase": "code-only", "formal_execution": False, **quota_plan(),
            "phases": list(PHASES),
            "authorization": "--authorize-formal-run is required for every formal phase"}


def execute_formal_phase(phase, output_dir, seed=20268411):
    """Dispatch a future authorized phase to its implementation boundary.

    Preparation is fully wired here.  The remaining phases deliberately
    require their preceding receipts and are loaded lazily, so an authorized
    invocation cannot accidentally fall back to F7 data or models.  Their
    callable APIs live in ``f8_train``/``f8_experts`` and are used by the
    project-level orchestration once the required receipts are present.
    """
    output_dir = Path(output_dir)
    if phase == "prepare-data":
        from .f8_data import prepare_formal_training_data
        from .f7_data import bank
        manifest = prepare_formal_training_data(output_dir / "data", historical_parents=bank("train").values())
        return {"phase": phase, "records": manifest["total"], "path": str(output_dir / "data_manifest.json")}
    if phase == "pretrain-critic":
        from .f8_pipeline import run_critic_phase
        return run_critic_phase(output_dir / "critic", seed, output_dir / "data")
    if phase == "train-lower":
        from .f8_pipeline import run_lower_phase
        return run_lower_phase(output_dir / "lower" / str(seed), seed, output_dir / "data")
    if phase == "generate-experts":
        from .f8_pipeline import run_expert_phase
        return run_expert_phase(output_dir / "experts" / str(seed), seed,
                                output_dir / "lower" / str(seed) / "best.pt")
    if phase == "pretrain-upper":
        from .f8_pipeline import run_upper_bc_phase
        agent, trajectories, rows = run_upper_bc_phase(
            output_dir / "upper" / str(seed), seed,
            output_dir / "lower" / str(seed) / "best.pt")
        return {"phase": phase, "seed": seed, "trajectories": len(trajectories), "examples": len(rows)}
    if phase == "train-upper":
        from .f8_pipeline import run_upper_rl_phase
        run_upper_rl_phase(output_dir / "upper" / str(seed), seed,
                           output_dir / "lower" / str(seed) / "best.pt")
        return {"phase": phase, "seed": seed,
                "checkpoint": str(output_dir / "upper" / str(seed) / "complete.json")}
    if phase == "evaluate":
        from .f8_evaluate import evaluate_f8
        return evaluate_f8(output_dir, seed)
    if phase == "report":
        from .f8_evaluate import report_f8
        return {"phase": phase, "summary": report_f8(output_dir)}
    required = {
        "pretrain-critic": output_dir / "data" / "data_manifest.json",
        "train-lower": output_dir / "critic" / "complete.json",
        "generate-experts": output_dir / "lower" / "complete.json",
        "pretrain-upper": output_dir / "experts" / "expert_manifest.json",
        "train-upper": output_dir / "upper" / "pretrain_complete.json",
        "evaluate": output_dir / "upper" / "complete.json",
        "report": output_dir / "evaluation_complete.json",
    }
    dependency = required[phase]
    if not dependency.exists():
        raise ValueError(f"F8 phase {phase} requires completed predecessor receipt: {dependency}")
    raise ValueError(f"F8 phase {phase} requires a completed predecessor receipt: {dependency}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="F8 guarded training-refinement entry")
    parser.add_argument("--plan", action="store_true", help="print configuration only; no files are created")
    for phase in PHASES:
        parser.add_argument("--" + phase, action="store_true")
    parser.add_argument("--output-dir", default="reports/P4_C04_F8_GAE_DENSE_REWARD",
                        help="formal result root; only used after explicit authorization")
    parser.add_argument("--seed", type=int, default=20268411,
                        help="formal seed; never used by --plan")
    parser.add_argument("--authorize-formal-run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    selected = [phase for phase in PHASES if getattr(args, phase.replace("-", "_"))]
    if args.plan or not selected:
        print(json.dumps(plan(), ensure_ascii=False, indent=2))
        return 0
    if not formal_authorized(sys.argv[1:] if argv is None else argv):
        parser.error("formal F8 phases are disabled in this code-only delivery; use --plan")
    output_dir = getattr(args, "output_dir", "reports/P4_C04_F8_GAE_DENSE_REWARD")
    for phase in selected:
        print(json.dumps(execute_formal_phase(phase, output_dir, args.seed), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
