"""python -m case_benchmark --help (no default solve or training)."""
import argparse
import json
from pathlib import Path

from .protocol import ROOT, prepare, write


def main(argv=None):
    parser = argparse.ArgumentParser(description='BP01--BP20 isolated case interfaces')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='static validation only; never schedules or trains')
    p.add_argument('--output', type=Path, default=ROOT / 'reports/P4_C04_FLEXHRCA_PREPARATION.json')
    p.add_argument('--methods', nargs='+')
    p.add_argument('--cases', nargs='+', help='Frozen case IDs; default is the full bank')
    p = sub.add_parser('run', help='future real comparison; explicit execution required')
    p.add_argument('--execute', action='store_true', required=True)
    p.add_argument('--methods', nargs='+')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cases', nargs='+', help='Frozen case IDs; default is the full bank')
    p = sub.add_parser('report', help='validate and aggregate already completed records')
    p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        result = prepare(args.methods, args.cases)
        write(args.output, result)
        print(json.dumps({k: v for k, v in result.items() if k != 'identity'}, ensure_ascii=False, indent=2))
    elif args.command == 'run':
        from .runner import evaluate
        evaluate(args.out, args.methods, args.cases)
    else:
        from .runner import summarize
        summarize(args.out)


if __name__ == '__main__':
    main()
