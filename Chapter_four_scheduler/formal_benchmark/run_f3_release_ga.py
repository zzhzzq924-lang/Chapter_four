"""Reproducible command line entry point for P4-C04-F3.

The default protocol is the reduced engineering-validation budget recorded in
``reports/P4_C04_F3_RELEASE_GA/protocol.json``; the task's full budget remains
stored as ``required_*`` fields and is not silently substituted.
"""
import argparse, json
from .f3_data import prepare, OUT, SEEDS

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--diagnose',action='store_true')
    ap.add_argument('--build-teacher',action='store_true')
    ap.add_argument('--pretrain-lower',action='store_true')
    ap.add_argument('--train',action='store_true')
    ap.add_argument('--evaluate',action='store_true')
    ap.add_argument('--report',action='store_true')
    ap.add_argument('--all',action='store_true')
    ap.add_argument('--workers',type=int,default=1)
    args=ap.parse_args(argv)
    if args.all or args.prepare:
        print(json.dumps(prepare(),ensure_ascii=False)[:1000])
    if args.all or args.diagnose:
        from .f3_diagnose import run; print('diagnostics=',len(run()))
    if args.all or args.build_teacher:
        from .f3_pretrain import build_teacher; print('teacher=',len(build_teacher()))
    if args.all or args.pretrain_lower:
        from .f3_pretrain import lower_pretrain, load_lower
        for s in SEEDS: lower_pretrain(s)
    if args.all or args.train:
        from .f3_train import train_lower, train_upper
        for s in SEEDS:
            train_lower(s); train_upper(s)
    if args.all or args.evaluate:
        from .f3_evaluate import evaluate; print('evaluated=',len(evaluate(args.workers)))
    if args.all or args.report:
        from .f3_report import report; print('report=',report())

if __name__=='__main__': main()
