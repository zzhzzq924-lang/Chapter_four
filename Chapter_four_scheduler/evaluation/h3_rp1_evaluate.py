"""Evaluate an explicit frozen upper/lower pair on the preregistered split."""
import argparse
import json
from evaluation.h3_rp1 import ROOT,systems,append,instrument,COUNTS
from upper.h2 import load
from upper.io import seed_everything

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--upper',required=True);p.add_argument('--lower',required=True)
    p.add_argument('--split',choices=['train','validation','historical','test'],default='test');p.add_argument('--output',required=True)
    a=p.parse_args();seed_everything(0);instrument();protocol=json.loads((ROOT/'protocol.json').read_text())
    append(a.output,dict(upper=a.upper,lower=a.lower,split=a.split,runs=systems(load(a.upper),a.lower,protocol['splits'][a.split]),counts=COUNTS.copy()))
