"""Create numerical learning checks and tables from complete, unfiltered L2 logs."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from model import load_instance
from upper.env import FEATURE_NAMES
from upper.io import load_policy
from lower.variable_io import write_json
from .hierarchical import decision_probes


def summarize(root):
    root=Path(root);lower=root/'lower';data=json.loads((lower/'summary.json').read_text())
    learning=[];scales=[]
    for seed_result in data['results']:
        folder=lower/f'seed_{seed_result["seed"]}'
        episodes=json.loads((folder/'episodes.json').read_text())
        sequences={}
        for phase in ('initial','final'):
            execution=json.loads((folder/f'{phase}_execution.json').read_text())
            sequences[phase]={name:[d['stage_id']+':'+d['alternative_id'] for d in r['decisions'] if d['action_kind']=='START'] for name,r in execution.items()}
        for name in data['training_instances']:
            rows=[e for e in episodes if e['instance']==name]
            learning.append(dict(seed=seed_result['seed'],instance=name,
                                 first10_mean_Cmax=float(np.mean([e['Cmax'] for e in rows[:10]])),
                                 last10_mean_Cmax=float(np.mean([e['Cmax'] for e in rows[-10:]])),
                                 first10_shortest_fraction=float(np.mean([e['shortest_candidate_fraction'] for e in rows[:10]])),
                                 last10_shortest_fraction=float(np.mean([e['shortest_candidate_fraction'] for e in rows[-10:]])),
                                 initial_start_sequence=sequences['initial'][name],final_start_sequence=sequences['final'][name]))
        for phase,evaluation in seed_result['evaluations'].items():
            for name,row in evaluation['instances'].items():scales.append(dict(seed=seed_result['seed'],checkpoint=phase,instance=name,**row))
    for filename,rows in [('scale_results.csv',scales),('learning_checks.csv',learning)]:
        with (root/filename).open('w',encoding='utf-8',newline='') as f:
            keys=list(rows[0]);w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    c=json.loads((root/'hierarchical/config.json').read_text());instance=load_instance(c['instance_path'])
    probes={phase:decision_probes(instance,load_policy(root/f'hierarchical/{phase}_upper.json',instance.digest,FEATURE_NAMES)) for phase in ('initial','final')}
    write_json(root/'hierarchical/upper_probes.json',probes)
    result=dict(learning=learning,upper_probes=probes)
    write_json(root/'learning_checks.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='reports/P4_C03_L2');a=p.parse_args();r=summarize(a.root)
    print(json.dumps(r))


if __name__=='__main__':main()
