"""Read H3 trajectories, reproduce frozen allocations and count bottleneck coverage."""
import json
from pathlib import Path
from collections import Counter
import hashlib
import numpy as np
from model import FactoryAssignment,load_instance
from allocation.coordinator import FactoryCoordinator
from evaluation.h2_train import ROOT as H2,LOWERS,write
from evaluation.h3_rp1 import ROOT

def diagnosis():
    rows=[]
    for folder in sorted(Path('reports/P4_C03_H3').glob('seed_*')):
        initial=json.loads((folder/'evaluation/initial.json').read_text()); stages={}; coverage=[]; cache={}
        protocol=json.loads((folder/'protocol.json').read_text())
        for stage in ['A','B','C']:
            audit=json.loads((folder/stage/'audit.json').read_text()); updates=json.loads((folder/stage/'updates.json').read_text())
            baseline=initial if stage=='A' else json.loads((folder/'evaluation'/('upper_best.json' if stage=='B' else 'AB_best.json')).read_text())
            evidence=[]
            for u in updates:
                data=json.loads((folder/stage/f'validation_{u["episode"]}.json').read_text())
                evidence.append(dict(episode=u['episode'],validation_mean=u['validation_global_Cmax'],
                  per_instance={n:dict(Cmax=r['Cmax'],initial_Cmax=baseline[n]['Cmax'],
                    assignments_changed=r['assignments']!=baseline[n]['assignments'],assignments=r['assignments'],
                    factory_Cmax={f:d['Cmax'] for f,d in r['prefixes'][-1]['partial'].items()},
                    resource_occupations=r['prefixes'][-1]['partial'],initial_occupations=baseline[n]['prefixes'][-1]['partial']) for n,r in data.items()},
                  actor_delta=u['actor_delta'],critic_delta=u['critic_delta'],critic_mse_before=u['value_mse_before'],critic_mse_after=u['value_mse_after']))
            source=Path(protocol['upper_initial'] if stage=='A' else protocol['lower_initial']) if stage!='C' else folder/'A/best.json'
            paths=dict(source=source,best=folder/stage/'best.json',final=folder/stage/'final.json')
            states={k:json.loads(p.read_text())['state_dict'] for k,p in paths.items()}
            norm=lambda phase:float(np.sqrt(sum(np.square(np.asarray(v)-np.asarray(states['source'][k])).sum() for k,v in states[phase].items())))
            stages[stage]=dict(audit=audit,updates=evidence,checkpoint_evidence=dict(
              hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},
              selected_parameter_delta=norm('best'),final_parameter_delta=norm('final')))
        for line in (folder/'B/episodes.jsonl').read_text().splitlines():
            r=json.loads(line); key=(r['instance'],json.dumps(r['assignments'],sort_keys=True))
            if key not in cache:
                i=load_instance(H2/'instances'/(r['instance']+'.json'))
                full=FactoryCoordinator(i,lower_policy='mappo',lower_checkpoint=LOWERS[51]).execute(FactoryAssignment(tuple(r['assignments'].items())))
                cache[key]={f:v['Cmax'] for f,v in full.factory_runs.items() if not v['idle']}
            finish=cache[key]; fid=r['subinstance']['factories'][0]['id']; maximum=max(finish.values()); other=max((v for f,v in finish.items() if f!=fid),default=0)
            coverage.append(dict(episode=r['episode'],instance=r['instance'],chosen=fid,factory_Cmax=finish,
                initial_lower_bottleneck=finish[fid]==maximum,local_sampled_Cmax=r['Cmax'],
                fixed_assignment_counterfactual_global=max(other,r['Cmax']),initial_global=maximum,
                qualification='baseline lower51 replay at recorded assignment; not an exact pre-update snapshot for episodes13-24'))
        rows.append(dict(seed=folder.name,stages=stages,coverage=coverage,
                         baseline_bottleneck_samples=sum(c['initial_lower_bottleneck'] for c in coverage),total=len(coverage)))
    write(ROOT/'h3_diagnosis.json',rows)
    print([(r['seed'],r['baseline_bottleneck_samples'],r['total']) for r in rows])
    return rows

if __name__=='__main__': diagnosis()
