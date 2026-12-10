"""Independent H2 frozen-checkpoint inference on saved instance splits."""
import argparse
import json
from evaluation.h2_train import ROOT, evaluate, write
from upper.h2 import load

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True); parser.add_argument('--output',required=True)
    parser.add_argument('--split',choices=['train','validation','test'],default='test')
    parser.add_argument('--lower',type=int,nargs='+',default=[51,52,53])
    args=parser.parse_args()
    splits=json.loads((ROOT/'splits.json').read_text())
    write(args.output,evaluate(load(args.checkpoint),splits[args.split],args.lower))
