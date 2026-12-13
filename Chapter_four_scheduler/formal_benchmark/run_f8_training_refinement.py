"""Explicitly gated F8 entry. No formal work occurs during import or --plan."""
import argparse,json
from pathlib import Path
from .f8_config import SEEDS,quota_plan
PHASES=("prepare-data","pretrain-critic","train-lower","generate-experts",
        "pretrain-upper","train-upper","evaluate","report")

def plan():
    return dict(phase="code-only",formal_execution=False,**quota_plan(),phases=list(PHASES),
                authorization="--authorize-formal-run is required",
                lower_physical_budget=18000,critic_epochs=10,upper_bc_epochs=10,upper_episodes=600,
                lower_update=200,lower_validation=1500,upper_update=12,upper_validation=60)

def execute_formal_phase(phase,output_dir,seed=None):
    from . import f8_pipeline as pipeline
    root=Path(output_dir)
    if phase=="prepare-data":return pipeline.prepare_phase(root)
    if phase in ("evaluate","report"):
        if seed is not None:raise ValueError("Evaluation and reporting require both seeds")
        from .f8_evaluate import evaluate_f8,report_f8
        return (evaluate_f8 if phase=="evaluate" else report_f8)(root)
    dispatch={"pretrain-critic":pipeline.run_critic_phase,"train-lower":pipeline.run_lower_phase,
              "generate-experts":pipeline.run_expert_phase,"pretrain-upper":pipeline.run_upper_bc_phase,
              "train-upper":pipeline.run_upper_rl_phase}
    if phase not in dispatch:raise ValueError("Unknown F8 phase")
    if seed is not None and seed not in SEEDS:raise ValueError("Unknown F8 seed")
    return {str(s):dispatch[phase](root,s) for s in (SEEDS if seed is None else (seed,))}

def main(argv=None):
    parser=argparse.ArgumentParser(description="F8 guarded training-refinement entry")
    parser.add_argument("--plan",action="store_true")
    for phase in PHASES:parser.add_argument("--"+phase,action="store_true")
    parser.add_argument("--output-dir",default="reports/P4_C04_F8_GAE_DENSE_REWARD")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=None)
    parser.add_argument("--authorize-formal-run",action="store_true")
    args=parser.parse_args(argv)
    selected=[p for p in PHASES if getattr(args,p.replace("-","_"))]
    if args.plan or not selected:
        print(json.dumps(plan(),ensure_ascii=False,indent=2));return 0
    if not args.authorize_formal_run:
        parser.error("formal F8 phases are disabled in this code-only delivery; explicit authorization required")
    # A separate F8 result root is mandatory. Never write into F2-F7 reports.
    root=Path(args.output_dir).resolve()
    if not root.name.startswith("P4_C04_F8_"):
        parser.error("Output directory must be an independent P4_C04_F8_* directory")
    if args.seed is not None and any(p in ("evaluate","report") for p in selected):
        parser.error("Evaluation/report requires both seeds; omit --seed")
    for phase in selected:
        result=execute_formal_phase(phase,root,args.seed)
        # Large training receipts are already archived; don't flood stdout.
        print(json.dumps(dict(phase=phase,completed=True,output=str(root)),ensure_ascii=False))
    return 0

if __name__=="__main__":raise SystemExit(main())
