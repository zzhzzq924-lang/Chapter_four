"""Reload all L1 snapshots, rerun inference, and readmit every saved schedule."""

import argparse
import json
from pathlib import Path
import numpy as np

from model import FactoryAssignment, load_instance
from model.records import Schedule, ScheduleRecord
from upper.io import write_json
from validation.consistency import check_schedule
from .env import StationEnv
from .evaluate import evaluate


def checked_json(instance, data):
    s=data['schedule']
    schedule=Schedule(s['instance_digest'],FactoryAssignment(tuple(tuple(p) for p in s['assignments']['order_to_factory'])),
                      tuple(ScheduleRecord(**r) for r in s['records']),s['complete'],s['observed_time'])
    checked=check_schedule(instance,schedule).require_valid()
    assert checked.Cmax==data['Cmax'] and data['valid'] and data['complete']
    return checked.Cmax


def audit(root):
    root=Path(root);instance=load_instance(root/'fixed_instance.json');env=StationEnv(instance)
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    counts=dict(training_schedules=0,buffer_samples=0,inference_schedules=0,checkpoints_reloaded=0,acceptance_schedules=0)
    inferences=[]
    for index,r in enumerate(summary['results']):
        folder=root/f'seed_{r["seed"]}'
        episodes={}
        for path in sorted((folder/'executions').glob('*.json')):
            data=json.loads(path.read_text(encoding='utf-8'));cmax=checked_json(instance,data)
            assert np.isclose(data['reward'],-cmax/env.reward_scale)
            assert sum(d['dt'] for d in data['decisions'])==cmax
            assert all(d['dt']>=0 and d['mask'][d['action']] for d in data['decisions'])
            assert sum(d['terminal'] for d in data['decisions'])==1
            assert all(d['reward']==0 for d in data['decisions'][:-1])
            episodes[int(path.stem.split('_')[1])]=data
            counts['training_schedules']+=1
        for path in sorted((folder/'buffers').glob('*.json')):
            b=json.loads(path.read_text(encoding='utf-8'))
            n=len(b['agent_ids']);assert all(len(v)==n for v in b.values())
            for i in range(n):
                ep=b['episode_ids'][i];assert b['masks'][i][b['actions'][i]]
                assert np.isclose(b['returns'][i],-episodes[ep]['Cmax']/env.reward_scale)
                assert b['next_times'][i]>=b['times'][i]
            assert sum(b['terminals'])==len(set(b['episode_ids']))
            counts['buffer_samples']+=n
        for name,expected in [('initial',r['initial_greedy_Cmax']),('final',r['final_greedy_Cmax']),('best',r['best_greedy_Cmax'])]:
            result=evaluate(root/'fixed_instance.json',folder/f'{name}_policy.json',folder/f'{name}_independent_inference.json',seed=20261221+index,samples=5)
            assert result['greedy_Cmax']==expected
            for execution in result['results']:
                checked_json(instance,execution);counts['inference_schedules']+=1
            inferences.append(dict(seed=r['seed'],checkpoint=name,greedy_Cmax=result['greedy_Cmax'],sampled_Cmax=result['sampled_Cmax'],valid=result['valid']))
            counts['checkpoints_reloaded']+=1
    acceptance=load_instance(root/'acceptance/wait_instance.json')
    for cmax in (14,16):
        data=json.loads((root/f'acceptance/wait_{cmax}.json').read_text(encoding='utf-8'))
        assert checked_json(acceptance,data)==cmax
        counts['acceptance_schedules']+=1
    result=dict(counts=counts,inferences=inferences,all_valid=True,
                scope='Existing independent final-record consistency + reward/buffer audit; not independent full trace verification or optimality proof')
    write_json(root/'audit.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='reports/P4_C03_L1/train');a=p.parse_args()
    r=audit(a.root);print(json.dumps(r,ensure_ascii=False))


if __name__=='__main__':
    main()
