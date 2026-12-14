"""Structural audit only: scheduling scores are deliberately never read."""
from pathlib import Path
from collections import Counter
import json
from model import load_instance
from .f7_data import ROOT,write,semantic
from .unified import sha256

OUT=ROOT/'reports/P4_C04_F9_JOINT_ALTERNATING'

def audit():
    sources={}
    for label,folder in [('F4','P4_C04_F2_FINAL_SEVEN/instances'),('F8','P4_C04_F8_GAE_DENSE_REWARD/data/local_train'),('RP3','P4_C04_F8_RP3_FACTORIAL_DATA/local_train'),('F7_parent','P4_C04_F7_GAE_DENSE_REWARD/train'),('validation','P4_C04_F7_GAE_DENSE_REWARD/validation')]:
        directory=ROOT/'reports'/folder
        if not directory.exists():raise FileNotFoundError(directory)
        rows=[]
        for p in sorted(directory.rglob('*.json')):
            raw=json.loads(p.read_text(encoding='utf8'))
            if not isinstance(raw,dict) or not {'orders','stages','factories','alternatives'}<=raw.keys():continue
            instance=load_instance(p)
            modes=Counter(q.mode for q in instance.alternatives)
            rows.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha256(p),semantic=semantic(instance),
                id=instance.id,orders=len(instance.orders),stages=len(instance.stages),
                factories=len(instance.factories),workers=len(instance.workers),robots=len(instance.robots),
                stations=len(instance.stations),releases=[o.release_time for o in instance.orders],
                modes=dict(modes),duration_min=min(q.duration for q in instance.alternatives),
                duration_max=max(q.duration for q in instance.alternatives),
                factory_profiles=[dict(id=f.id,workers=len(f.worker_ids),robots=len(f.robot_ids),stations=len(f.station_ids)) for f in instance.factories],
                generation_config=raw.get('generation_config')))
        if not rows:raise ValueError('Empty structural source '+label)
        sources[label]=rows
    write(OUT/'structural_audit.json',dict(version='f9-structural-only-v1',sources=sources,
         scores_read=False,note='Historical instance structure only. No scheduling outputs or Cmax scores opened.'))
    print(json.dumps({k:len(v) for k,v in sources.items()}))

if __name__=='__main__':audit()
