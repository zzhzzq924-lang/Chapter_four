"""F2 immutable protocol. The pilot was opened prematurely and is excluded."""
from dataclasses import replace
from pathlib import Path
import json
import shutil
from model import generate_instance, save_instance, load_instance
from .aligned_data import ROOT, OUT as RP3, content_digest, freeze_data
from .unified import read, sha256
from .f1_data import _recipe, ALGORITHMS, SEEDS
from .run_f1_seven_algorithms import UPPER_CONFIG, LOWER_CONFIG, Q_CONFIG

OUT = ROOT / 'reports/P4_C04_F2_FINAL_SEVEN'
BASE = '97da07cb8565a65419b369340f0dcfdb12b1d9a8'
RL = ALGORITHMS[2:]
M, I, S = 'PPO-MAPPO', 'PPO-IPPO', 'Discrete SAC'
BUDGET = dict(physical=6000, validate_local=1500, update_local_ppo=200,
              episodes=240, validate_upper=60, update_upper_ppo=12,
              capacity=256, factories=3, population=24, generations=20,
              ga_mutation=.15, de='best1bin F=(.5,1) CR=.7', confirm=1,
              q=Q_CONFIG, lower_ppo=LOWER_CONFIG, upper_ppo=UPPER_CONFIG,
              q_epsilon='1 to .08 linear until 80%, then .08', q_interval=[4,1],
              sac=dict(hidden=64, lr=.0003, alpha=.2, tau=.01, batch=32,
                       entropy_ratio=.8, gamma=1, interval=1, replay=4096))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                   encoding='utf8', newline='\n')
    tmp.replace(path)


def ref(p):
    return dict(path=p.relative_to(OUT).as_posix(), sha256=sha256(p))


def resolve(row):
    p = (OUT/row['path']).resolve()
    if not p.is_relative_to(OUT.resolve()) or sha256(p) != row['sha256']:
        raise ValueError('F2 artifact digest mismatch: '+row['path'])
    return p


def historical():
    history = {}
    # RP2 replays RP1 and RP6 replays RP5. Include their source banks.
    for folder in sorted((ROOT/'reports').iterdir()):
        if not folder.name.startswith(('P4_C04_F0_', 'P4_C04_F1_', 'P4_C04_F2_REJECTED', 'P4_C03_')):
            continue
        for name in ('instances', 'local_train'):
            for p in sorted((folder/name).glob('*.json')):
                obj = read(p)
                if isinstance(obj,dict) and {'orders','stages','alternatives'} <= obj.keys():
                    history[p.relative_to(ROOT).as_posix()] = content_digest(load_instance(p))
    return history


def prepare():
    path = OUT/'protocol.json'
    if path.exists():
        d = read(path)
        if d['budget'] != BUDGET or d['base'] != BASE or d['seeds'] != list(SEEDS):
            raise ValueError('Protocol changed')
        for row in d['inputs']+d['b0']:
            resolve(row)
        return d
    source = freeze_data()
    history = historical()
    for tag in ('RP3','RP4','RP5','RP7','RP8','RP9','F1_SEVEN','REJECTED'):
        if not any(tag in key for key in history):
            raise ValueError('Missing prior bank '+tag)
    seen = set(history.values())
    inputs = []
    for r in source['instances']+source['local_train']:
        split = r.get('split','local_train')
        if split == 'test':
            continue
        p = OUT/split/(r['id']+'.json')
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(RP3/r['path'],p)
        if sha256(p) != r['sha256']:
            raise ValueError('Source instance changed')
        digest = content_digest(load_instance(p))
        inputs.append(dict(**ref(p), split=split, id=r['id'], content=digest))
        seen.add(digest)
    tests = []
    for k in range(18):
        cfg = _recipe(k+30)
        seed = 20268518+k
        while True:
            inst = generate_instance(cfg, seed)
            orders = tuple(replace(o,release_time=(k%4)*(i%3)) for i,o in enumerate(inst.orders))
            bound = max(o.release_time for o in orders)+sum(
                max(q.duration for q in inst.alternatives if q.stage_id == st.id) for st in inst.stages)
            inst = replace(inst,id=f'f2_holdout_{k:02d}',orders=orders,time_upper_bound=bound)
            digest = content_digest(inst)
            if digest not in seen:
                break
            seed += 18
        seen.add(digest)
        p = OUT/'instances'/(inst.id+'.json')
        save_instance(inst,p)
        tests.append(dict(**ref(p),id=inst.id,seed=seed,config=cfg,content=digest,
                          orders=len(orders),stages=len(inst.stages),factories=len(inst.factories),
                          size='small' if len(orders)<=5 else 'medium' if len(orders)==6 else 'large'))
    refs = []
    for seed in SEEDS:
        prev = seed-6300
        src = ROOT/f'reports/P4_C04_F0_RP7/training/B0_{prev}'
        if not src.exists():
            src = ROOT.parent/f'reports/P4_C04_F0_RP7/training/B0_{prev}'
        audit = read(src/'audit.json')
        p = OUT/'b0'/f'{prev}.json'
        p.parent.mkdir(exist_ok=True)
        shutil.copyfile(src/'best.json',p)
        if sha256(p) != read(src/'complete.json')['best_sha']:
            raise ValueError('B0 hash mismatch')
        refs.append(dict(**ref(p),seed=seed,rp7_seed=prev,history_seconds=audit['wall_seconds']))
    d = dict(base=BASE,seeds=list(SEEDS),algorithms=list(ALGORITHMS),budget=BUDGET,
             tests=tests,inputs=inputs,b0=refs,history=history,
             allocation='round_robin only for lower validation. Own learned upper for system validation and test',
             choice='initial + periodic + final. Strict minimum mean validation global Cmax, earliest tie',
             test='20268518+k, collision +18. release=(k%4)*(index%3). Pilot 20268500..517 excluded',
             training='cyclic RP3 order, finish last local episode. Fresh random seeds except frozen RP7 B0',
             bootstrap='paired per instance means, 10000 resamples seed 20268599')
    write(path,d)
    return d


def bank(split):
    if split not in ('train','validation','local_train'):
        raise PermissionError('Use sealed evaluation')
    return {r['id']:load_instance(resolve(r)) for r in read(OUT/'protocol.json')['inputs'] if r['split']==split}


def selection():
    seal = OUT/'selection.json'
    if not seal.exists():
        raise PermissionError('No verified checkpoint selection')
    d = read(seal)
    if d['protocol'] != sha256(OUT/'protocol.json') or d['budget'] != BUDGET:
        raise PermissionError('Mismatched seal')
    pairs = {(r['algorithm'],r['seed']):r for r in d['rows']}
    if len(d['rows']) != 15 or set(pairs) != {(a,s) for a in RL for s in SEEDS}:
        raise PermissionError('Incomplete selection')
    for r in pairs.values():
        receipt = read(resolve(r['receipt']))
        for layer in ('upper','lower'):
            if r[layer] != receipt[layer]['best']:
                raise PermissionError('Unselected model')
            resolve(r[layer])
    return pairs


def test_bank():
    selection()
    return {r['id']:load_instance(resolve(r)) for r in prepare()['tests']}
