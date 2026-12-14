"""Independent RP3 formal training entry. Stop with full traceback on any failure."""
import argparse,time,traceback
from .f8_rp3_pipeline import OUT, freeze_protocol, adapter
from .f8_config import SEEDS
from .f7_data import write

STAGES={'critic':'run_critic_phase','lower':'run_lower_phase','experts':'run_expert_phase','bc':'run_upper_bc_phase','upper':'run_upper_rl_phase'}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('verify',*STAGES,'evaluate','report','all'),required=True)
    p.add_argument('--seed',type=int,choices=SEEDS)
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    stage=args.stage;start=time.perf_counter()
    try:
        if stage=='verify':freeze_protocol(OUT)
        elif stage in STAGES:
            a=adapter()
            for s in ((args.seed,) if args.seed else SEEDS):
                getattr(a,STAGES[stage])(OUT,s)
                print(f'COMPLETE {stage} {s}',flush=True)
        elif stage in ('evaluate','report'):
            if args.seed:p.error('Evaluation/report requires both trained seeds')
            from . import f8_rp3_evaluate as e
            getattr(e,stage)()
        else:
            freeze_protocol(OUT);a=adapter()
            for name,fn in STAGES.items():
                for s in SEEDS:
                    getattr(a,fn)(OUT,s);print(f'COMPLETE {name} {s}',flush=True)
            from . import f8_rp3_evaluate as e
            e.evaluate();e.report()
        write(OUT/'execution'/f'{stage}_{args.seed or "both"}.json',dict(stage=stage,seed=args.seed,seconds=time.perf_counter()-start,complete=True))
    except BaseException:
        write(OUT/'errors'/f'{stage}_{args.seed or "both"}.json',dict(stage=stage,seed=args.seed,seconds=time.perf_counter()-start,traceback=traceback.format_exc()))
        raise

if __name__=='__main__':main()
