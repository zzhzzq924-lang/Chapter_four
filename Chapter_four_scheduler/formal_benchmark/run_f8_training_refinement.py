"""F8 guarded entry point.

F8 code-only delivery permits ``--plan`` and fixture tests only.  Every formal
phase is rejected unless the caller explicitly supplies ``--authorize-formal-run``;
the delivery itself never invokes that flag.
"""
import argparse
import json
import sys
from .f8_config import formal_authorized, quota_plan

PHASES = ("prepare-data", "pretrain-critic", "train-lower", "generate-experts",
          "pretrain-upper", "train-upper", "evaluate", "report")


def plan():
    return {"phase": "code-only", "formal_execution": False, **quota_plan(),
            "phases": list(PHASES),
            "authorization": "--authorize-formal-run is required for every formal phase"}


def main(argv=None):
    parser = argparse.ArgumentParser(description="F8 guarded training-refinement entry")
    parser.add_argument("--plan", action="store_true", help="print configuration only; no files are created")
    for phase in PHASES:
        parser.add_argument("--" + phase, action="store_true")
    parser.add_argument("--authorize-formal-run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    selected = [phase for phase in PHASES if getattr(args, phase.replace("-", "_"))]
    if args.plan or not selected:
        print(json.dumps(plan(), ensure_ascii=False, indent=2))
        return 0
    if not formal_authorized(sys.argv[1:] if argv is None else argv):
        parser.error("formal F8 phases are disabled in this code-only delivery; use --plan")
    raise RuntimeError("F8 formal phases are intentionally not executed in the code-only delivery")


if __name__ == "__main__":
    raise SystemExit(main())
