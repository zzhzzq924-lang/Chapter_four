"""Independent H3 pair evaluation through the existing real hierarchy."""
import argparse
from evaluation.h3 import run_system, splits
from evaluation.h2_train import write
from upper.h2 import load

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--upper',required=True); p.add_argument('--lower',required=True)
    p.add_argument('--split',choices=['train','validation','test'],default='test'); p.add_argument('--output',required=True)
    a=p.parse_args(); write(a.output,run_system(load(a.upper),a.lower,splits()[a.split]))
