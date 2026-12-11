"""Independent inference/search entry; errors propagate without policy repair."""
import argparse
import torch
from model import load_instance
from formal_benchmark.experiment import write


def main():
    p=argparse.ArgumentParser();p.add_argument('--instance',required=True);p.add_argument('--output',required=True)
    p.add_argument('--algorithm',choices=['d3qn','de'],required=True);p.add_argument('--upper');p.add_argument('--lower')
    p.add_argument('--seed',type=int,default=20261811);p.add_argument('--population',type=int,default=24)
    p.add_argument('--generations',type=int,default=20);a=p.parse_args();torch.set_num_threads(1)
    i=load_instance(a.instance)
    if a.algorithm=='d3qn':
        if not a.upper or not a.lower:p.error('D3QN requires both frozen checkpoint paths')
        from formal_benchmark.algorithms.d3qn import Agent,run_upper
        result=run_upper(i,Agent.load(a.upper),Agent.load(a.lower))
    else:
        from formal_benchmark.algorithms.de import search
        result=search(i,a.seed,population=a.population,generations=a.generations)
    write(a.output,result)


if __name__=='__main__':main()
