"""Post-run record, reward, padding and checkpoint replay audit for L2."""

import argparse
import json
from pathlib import Path
import numpy as np
from engine.examples import wait_instance
from model import FactoryAssignment,load_instance
from model.records import Schedule,ScheduleRecord
from validation.consistency import check_schedule
from allocation.coordinator import project_factory
from .audit import checked_json
from .variable import VariableStationEnv
from .variable_io import load_policy,write_json,checkpoint_sha256
from .variable_train import execution


def check_feedback(instance,data):
    checked_json(instance,data|dict(valid=True,complete=True))
    raw=data['schedule']['assignments']['order_to_factory'];assignment=FactoryAssignment(tuple(tuple(p) for p in raw))
    for factory,run in data['factories'].items():
        projected=project_factory(instance,assignment,factory)
        if projected is None:
            assert run['idle'] and run['Cmax']==0
            continue
        schedule=Schedule(projected.digest,FactoryAssignment(tuple((o.id,factory) for o in projected.orders)),
                          tuple(ScheduleRecord(**r) for r in run['records']),True,run['Cmax'])
        assert check_schedule(projected,schedule).require_valid().Cmax==run['Cmax']
    assert data['Cmax']==max(r['Cmax'] for r in data['factories'].values())


def audit(root):
    root=Path(root);lower=root/'lower';summary=json.loads((lower/'summary.json').read_text())
    names=summary['training_instances']+summary['held_out_instances']
    suite={name:load_instance(lower/'instances'/(name+'.json')) for name in names}
    counts=dict(training=0,inference=0,wait_inference=0,buffer_samples=0,fresh_greedy_replays=0,upper_training=0,allocation_diagnostics=0)
    details=[]
    for seed_result in summary['results']:
        folder=lower/f'seed_{seed_result["seed"]}';episodes={}
        for path in sorted((folder/'executions').glob('*.jsonl')):
            for line in path.read_text(encoding='utf-8').splitlines():
                data=json.loads(line);instance=suite[data['instance_name']]
                checked_json(instance,data);scale=VariableStationEnv(instance).reward_scale
                assert np.isclose(data['reward'],-data['Cmax']/scale)
                assert sum(d['dt'] for d in data['decisions'])==data['Cmax']
                assert all(d['mask'][d['action']] and d['dt']>=0 for d in data['decisions'])
                assert sum(d['terminal'] for d in data['decisions'])==1
                episodes[data['episode']]=(data,scale);counts['training']+=1
        for path in (folder/'buffers').glob('*.json'):
            b=json.loads(path.read_text());n=len(b['actions'])
            for j in range(n):
                assert b['actions'][j] in b['legal_indexes'][j]
                assert max(b['legal_indexes'][j])<b['row_lengths'][j]<=b['batch_rows']
                data,scale=episodes[b['episode_ids'][j]]
                assert np.isclose(b['returns'][j],-data['Cmax']/scale)
                assert b['next_times'][j]>=b['times'][j]
            assert sum(b['terminals'])==len(set(b['episode_ids']))
            counts['buffer_samples']+=n
        for checkpoint in ('initial','final','best'):
            model=folder/f'{checkpoint}_policy.json';sha=checkpoint_sha256(model);replays={}
            for name,instance in suite.items():
                saved=json.loads((folder/'inference'/checkpoint/(name+'.json')).read_text())
                assert saved['checkpoint_sha256']==sha
                for run in saved['runs']:
                    checked_json(instance,run);counts['inference']+=1
                env=VariableStationEnv(instance);policy=load_policy(model,env)
                fresh=execution(env,policy);assert fresh['Cmax']==saved['runs'][0]['Cmax']
                replays[name]=fresh;counts['fresh_greedy_replays']+=1
            saved_wait=json.loads((folder/'inference'/checkpoint/'wait_fixed_prefix.json').read_text())
            for run in saved_wait:
                checked_json(wait_instance(),run)
                prefix=next(r for r in run['schedule']['records'] if r['stage_id']=='P')
                assert (prefix['start'],prefix['end'])==(0,4)
                counts['wait_inference']+=1
            write_json(folder/'reloaded'/(checkpoint+'.json'),replays)
        details.append(dict(seed=seed_result['seed'],training_episodes=len(episodes),
                            A_fast_before=seed_result['A_fast_probability_before'],A_fast_after=seed_result['A_fast_probability_after']))
    hierarchical=root/'hierarchical';c=json.loads((hierarchical/'config.json').read_text());instance=load_instance(c['instance_path'])
    for path in (hierarchical/'assignments').glob('*.json'):
        check_feedback(instance,json.loads(path.read_text()));counts['allocation_diagnostics']+=1
    for path in (hierarchical/'upper_executions').glob('*.json'):
        data=json.loads(path.read_text());check_feedback(instance,data)
        assert np.isclose(data['reward'],-data['Cmax']/instance.time_upper_bound)
        counts['upper_training']+=1
    for path in hierarchical.glob('*upper*execution.json'):check_feedback(instance,json.loads(path.read_text()))
    h=json.loads((hierarchical/'summary.json').read_text())
    assert h['lower_checkpoint_sha256_before']==h['lower_checkpoint_sha256_after']==checkpoint_sha256(c['lower_checkpoint'])
    result=dict(all_valid=True,counts=counts,learning_details=details,
                scope='Independent final-record, reward and padding audit plus model reload; not full independent trace proof or optimality claim')
    write_json(root/'audit.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='reports/P4_C03_L2');a=p.parse_args();print(json.dumps(audit(a.root)))


if __name__=='__main__':main()
