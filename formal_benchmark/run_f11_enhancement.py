"""Inference only. One immutable, resumable bundle per instance and seed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from time import perf_counter
import torch

from formal_benchmark.f7_data import ROOT
from formal_benchmark.f11_adapters import load_frozen_pair, native, enhance
from formal_benchmark.f11_schedule_cache import pairs
from formal_benchmark.unified import check_result, sha256
from model import load_instance

OUT = ROOT/'reports/P4_C04_F11_LOOKAHEAD_FEEDBACK_CORRECTION'
CFG = ROOT/'configs/f11_enhancement.json'
SEVEN = ROOT/'reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT'
CDR = ROOT/'reports/P4_C04_FINAL_CDR_F9_HOLDOUT'
PROTOCOL = OUT/'protocol.json'


def read(path):
    return json.loads(path.read_bytes())


def publish(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Immutable artifact differs: {path}')
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_bytes(data)
    tmp.rename(path)


def dump(path, data):
    publish(path, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode())


def integrity():
    pins = {}
    def pin(path, expected=None):
        value = sha256(path)
        if expected and value != expected:
            raise ValueError(f'SHA mismatch: {path}')
        pins[path.relative_to(ROOT).as_posix()] = value
    for root, name, digest in [
        (SEVEN,'FORMAL_SEVEN_COMPLETED.json','920dd4b6bf25c914275f8e982a190c4e92230c3753b0a948717e471d71f98cac'),
        (CDR,'CDR_COMPLETED.json','33603f70fddaa7b037e360cc82dc35cc28db153e39a2d1d0bbb47c50413db791')]:
        pin(root/name, digest)
        seal = read(root/name)
        pin(root/'protocol.json', seal['protocol_sha'])
        for r in seal['files']:
            pin(root/r['path'],r['sha256'])
    p = read(SEVEN/'protocol.json')
    for r in p['tests']:
        pin(ROOT/p['test_root']/r['path'],r['sha256'])
    for r in p['f4models'] + p['reused']:
        pin(ROOT/r['path'],r['sha256'])
    for k,v in p['sources'].items():
        pin(ROOT/k,v)
    for k in ('upper/f11_lookahead.py','upper/f11_reallocation.py',
              'formal_benchmark/f11_adapters.py','formal_benchmark/f11_schedule_cache.py',
              'formal_benchmark/run_f11_enhancement.py','diagnostics/run_actor_coordination_diagnosis.py',
              'formal_benchmark/run_f10_diagnosis.py','configs/f11_enhancement.json'):
        pin(ROOT/k)
    return dict(config=read(CFG),sha256=pins,models=p['f4models'],tests=p['tests'])


def test_data(iid):
    p = read(SEVEN/'protocol.json')
    row = next(x for x in p['tests'] if x['id']==iid)
    return load_instance(ROOT/p['test_root']/row['path'])


def casepath(iid,seed):
    return OUT/'cases'/f'{iid}_{seed}.json.gz'


def restore(iid, seed):
    path = casepath(iid,seed)
    if sha256(path) != path.with_suffix('.sha256').read_text():
        raise ValueError(path)
    data = json.loads(gzip.decompress(path.read_bytes()))
    if (data['instance'],data['seed'],data['protocol']) != (iid,seed,sha256(PROTOCOL)):
        raise ValueError('Case identity')
    return data


@torch.inference_mode()
def solve(job):
    iid, seed = job
    torch.set_num_threads(1)
    path = casepath(iid,seed)
    if path.exists():
        restore(iid,seed)
        return 'Verified already completed '+path.name
    cfg = read(CFG)
    inst = test_data(iid)
    upper, lower, sha = load_frozen_pair(ROOT,seed)
    start = perf_counter()
    base, trials, native_stats = native(inst, upper, lower, sha)
    frozen = read(SEVEN/f'cases/PPO-MAPPO/{seed}/{iid}.json')
    hist = json.loads(gzip.decompress((ROOT/frozen['source_path']).read_bytes()))['result']
    if json.loads(json.dumps(base['schedule'])) != hist['schedule'] or base['Cmax'] != frozen['Cmax']:
        raise ValueError(f'F4 replay differs {iid} {seed}')
    base.pop('prefixes',None)
    results = {'F4':base}
    stages = {}
    for mode in ('A','B','AB'):
        source = results['F11-A'] if mode=='AB' else base
        if mode=='AB' and pairs(source)==pairs(base):
            results['F11-AB'] = results['F11-B']
            stages['AB'] = dict(reused='B')
            continue
        result, stats = enhance(inst,upper,lower,sha,source,trials,cfg,mode)
        results['F11-'+mode] = result
        stages[mode] = stats
    data = dict(instance=iid,seed=seed,protocol=sha256(PROTOCOL),results=results,
                native=native_stats, stages=stages, wall=perf_counter()-start)
    publish(path,gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),3,mtime=0))
    publish(path.with_suffix('.sha256'),sha256(path).encode())
    return (iid,seed,[r['Cmax'] for r in results.values()],round(data['wall'],2))


def main():
    parser=argparse.ArgumentParser()
    args=parser.add_mutually_exclusive_group(required=True)
    args.add_argument('--all',action='store_true')
    args.add_argument('--report',action='store_true')
    args.add_argument('--prepare',action='store_true')
    a=parser.parse_args()
    dump(PROTOCOL,integrity())
    cfg=read(CFG)
    if a.prepare:
        return
    if a.all and not (OUT/'F11_COMPLETED.json').exists():
        with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
            for group in (cfg['order'][:6],cfg['order'][6:]):
                jobs=[(f'f9_test_{i:02d}',s) for i in group for s in cfg['seeds']]
                for item in pool.map(solve,jobs):
                    print(item,flush=True)
    if integrity()!=read(PROTOCOL):
        raise ValueError('Inputs changed')
    from formal_benchmark.f11_report import finalize
    finalize()


if __name__=='__main__':
    main()
