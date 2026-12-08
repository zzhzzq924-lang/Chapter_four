"""Separate checkpoint reload/inference entry; independently check EVERY output."""

import argparse
from pathlib import Path
import json
from model import load_instance
from upper.io import seed_everything, write_json
from .env import StationEnv
from .io import load_policy
from .train import run_episode


def evaluate(instance_path, checkpoint, output, *, seed=20261221, samples=5):
    if type(samples) is not int or samples < 0:
        raise ValueError('Nonnegative sampled inference count required')
    seed_everything(seed)
    env=StationEnv(load_instance(instance_path))
    policy=load_policy(checkpoint,env)
    # The loader constructs fresh parameters before restoring; reset action RNG.
    seed_everything(seed)
    results=[run_episode(env,policy,sample=False)]
    results += [run_episode(env,policy,sample=True) for _ in range(samples)]
    data=dict(checkpoint=str(checkpoint),instance_digest=env.instance.digest,inference_seed=seed,
              greedy_Cmax=results[0]['Cmax'],sampled_Cmax=[r['Cmax'] for r in results[1:]],
              complete=all(r['complete'] for r in results),valid=all(r['valid'] for r in results),results=results)
    write_json(output,data)
    return data


def main():
    p=argparse.ArgumentParser();p.add_argument('--instance',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=20261221);p.add_argument('--samples',type=int,default=5)
    a=p.parse_args();r=evaluate(a.instance,a.checkpoint,a.output,seed=a.seed,samples=a.samples)
    print(json.dumps({k:v for k,v in r.items() if k!='results'},ensure_ascii=False))


if __name__=='__main__':
    main()
