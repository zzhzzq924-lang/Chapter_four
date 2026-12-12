"""Run from Chapter_four_scheduler. No F1 checkpoint or score is consumed."""
import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
import torch
from upper.io import seed_everything
from .f2_data import (ROOT,OUT,SEEDS,ALGORITHMS,RL,M,I,S,prepare,read,write,sha256,bank,
                      content_digest,resolve)
from .f2_adapters import system, create, load, check_result
from .f2_train import train_all
from .f2_evaluate import freeze_selection, evaluate_all, search


def preflight():
    data = prepare()
    historical = set(data['history'].values())
    digests = [r['content'] for r in data['tests']]
    historical.update(r['content'] for r in data['inputs'])
    if len(set(digests))!=18 or historical.intersection(digests):
        raise ValueError('Historical test overlap')
    from model import load_instance
    for r in data['tests']:
        # Static identity only. Never instantiate a test environment here.
        if content_digest(load_instance(resolve(r)))!=r['content']:
            raise ValueError('Content mismatch')
    if [len(bank(k)) for k in ('train','validation','local_train')]!=[12,6,58]:
        raise ValueError('Unexpected splits')
    files = ['formal_benchmark/algorithms/'+name+'.py' for name in ('ga','de','ippo','dqn','d3qn')]
    files += ['formal_benchmark/decoders/random_key_decoder.py','formal_benchmark/decoders/d3qn_env.py',
              'upper/h2.py','upper/ppo.py','lower/quality.py','lower/env.py','engine/event_env.py',
              'formal_benchmark/common.py','formal_benchmark/unified.py','validation/consistency.py',
              'formal_benchmark/f2_data.py','formal_benchmark/f2_train.py','formal_benchmark/f2_adapters.py',
              'formal_benchmark/f2_sac.py','formal_benchmark/f2_evaluate.py']
    hashes = {f:sha256(ROOT/f) for f in files}
    p = OUT/'source_audit.json'
    if p.exists():
        if read(p)['files']!=hashes:
            raise ValueError('Source drift')
    else:
        write(p,dict(python=sys.version,system=platform.platform(),cpu=platform.processor(),
                     packages={k:version(k) for k in ('numpy','torch','scipy','gymnasium','matplotlib')},
                     files=hashes,history_files=len(data['history']),history_unique=len(historical)))
    return len(hashes)


def smoke():
    seed_everything(SEEDS[0])
    i = next(iter(bank('train').values()))
    rows = []
    for a in ALGORITHMS:
        if a in RL:
            model = load(a,'lower',prepare()['b0'][0]) if a==M else create(a,'lower')
            result = system(a,create(a,'upper'),model,i)
        else:
            result = search(a,i,SEEDS[0],6,1)
        rows.append(dict(algorithm=a,instance=i.id,Cmax=check_result(i,result),
                         assignments=result['schedule']['assignments']))
    write(OUT/'smoke.json',rows)
    return len(rows)


def main():
    from .f2_report import report
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=8)
    commands = [('prepare',lambda:len(prepare()['tests'])),('preflight',preflight),('smoke',smoke),
                ('train-all',lambda:train_all(args.workers)),
                ('freeze-selection',lambda:freeze_selection(args.workers)),
                ('evaluate-all',lambda:evaluate_all(args.workers)),('report',report)]
    for key,_ in commands:
        ap.add_argument('--'+key,action='store_true')
    args = ap.parse_args()
    for key,fn in commands:
        if getattr(args,key.replace('-','_')):
            print(key,fn(),flush=True)


if __name__=='__main__':
    main()
