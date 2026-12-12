"""Zero-training F2 seen-data root-cause replay summary."""
import csv,json,statistics,gzip
from pathlib import Path
from .f3_data import OUT
from .f2_data import OUT as F2
def run():
    ids=['f2_holdout_00','f2_holdout_01','f2_holdout_06','f2_holdout_07','f2_holdout_10','f2_holdout_11']
    rows=[]
    for iid in ids:
        p=F2/'test'/'cases'/'PPO-MAPPO'/'20268411'/(iid+'.jsonl.gz')
        g=F2/'test'/'cases'/'GA'/'20268411'/(iid+'.jsonl.gz')
        d=F2/'test'/'cases'/'D3QN'/'20268411'/(iid+'.jsonl.gz')
        if not (p.exists() and g.exists() and d.exists()): continue
        pr=json.loads(gzip.open(p,'rt',encoding='utf8').read());gr=json.loads(gzip.open(g,'rt',encoding='utf8').read());dr=json.loads(gzip.open(d,'rt',encoding='utf8').read())
        rows.append(dict(instance=iid,seed=20268411,PPO_MAPPO=pr['Cmax'],D3QN=dr['Cmax'],GA=gr['Cmax'],
                         ppo_assignment=' '.join(f'{a}={f}' for a,f in pr['schedule']['assignments']['order_to_factory']),
                         d3qn_assignment=' '.join(f'{a}={f}' for a,f in dr['schedule']['assignments']['order_to_factory']),
                         ga_assignment=' '.join(f'{a}={f}' for a,f in gr['schedule']['assignments']['order_to_factory']),
                         bottleneck_ppo=max(pr['factory_runs'],key=lambda k:pr['factory_runs'][k]['Cmax']),
                         bottleneck_d3qn=max(dr['factory_runs'],key=lambda k:dr['factory_runs'][k]['Cmax']),
                         bottleneck_ga=max(gr['factory_runs'],key=lambda k:gr['factory_runs'][k]['Cmax'])))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'root_cause_diagnostics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows
