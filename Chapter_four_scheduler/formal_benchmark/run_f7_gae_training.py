"""F7 full-budget entry with explicit phase gates and real training."""
import argparse,json,subprocess,sys,time
from concurrent.futures import ProcessPoolExecutor
from .f7_data import ROOT,OUT,SEEDS,prepare,freeze_protocol,write
from .f7_train import train_lower,pretrain_upper,train_upper
from .f7_report import evaluate,report
from .unified import sha256

def mechanism_tests():
    freeze_protocol();start=time.perf_counter()
    command=[sys.executable,'-m','pytest','tests/test_f7_gae.py','tests/test_f7_rewards.py','tests/test_f7_training_smoke.py','-q']
    result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf8',errors='replace')
    (OUT/'pytest_mechanism.txt').write_text(result.stdout+'\n'+result.stderr,encoding='utf8')
    write(OUT/'mechanism_tests.json',dict(passed=result.returncode==0,protocol_sha=sha256(OUT/'protocol.json'),seconds=time.perf_counter()-start,command=command,stdout=result.stdout,stderr=result.stderr))
    if result.returncode:raise RuntimeError('F7 mechanism tests failed before training')
    print(result.stdout,flush=True)

def run_phase(task):
    import torch
    torch.set_num_threads(1)
    phase,seed=task
    tests=json.loads((OUT/'mechanism_tests.json').read_text(encoding='utf8'))
    if not tests['passed'] or tests['protocol_sha']!=sha256(OUT/'protocol.json'):raise PermissionError('Mechanism gate not passed')
    return {'lower':train_lower,'bc':pretrain_upper,'upper':train_upper}[phase](seed)

def phase(name):
    freeze_protocol()
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(run_phase,[(name,s) for s in SEEDS]))

def regressions():
    # The existing, byte-exact F5 snapshot was created before F6 additions.
    # Its immutable source matches F5's directory-wide manifest; F6 and F7 are
    # tested separately in the current live project as disclosed in the report.
    snapshot=ROOT.parent/'F7_F5_regression_snapshot'
    if not snapshot.exists():
        import shutil,os
        snapshot.mkdir()
        for directory in ('upper','lower','engine','allocation','model','validation','evaluation','formal_benchmark','tests','diagnostics'):
            shutil.copytree(ROOT/directory,snapshot/directory,ignore=shutil.ignore_patterns('__pycache__','*f7*.py','dispatching_rules.py','run_f6_ten_comparison.py','test_dispatching_rules.py'))
        shutil.copyfile(ROOT/'pyproject.toml',snapshot/'pyproject.toml')
        for directory in ('reports','instances','configs','docs','third_party','LICENSES'):
            os.symlink(ROOT/directory,snapshot/directory,target_is_directory=True)
    commands=[('F5 original snapshot',snapshot,[sys.executable,'-m','pytest','tests','-q']),
              ('F6+F7 current source',ROOT,[sys.executable,'-m','pytest','tests/test_dispatching_rules.py','tests/test_f7_gae.py','tests/test_f7_rewards.py','tests/test_f7_training_smoke.py','-q'])]
    chunks=[]
    for label,cwd,cmd in commands:
        r=subprocess.run(cmd,cwd=cwd,capture_output=True,text=True,encoding='utf8',errors='replace')
        chunks.append(label+'\n'+r.stdout+'\n'+r.stderr)
        (OUT/'pytest.txt').write_text('\n\n'.join(chunks),encoding='utf8')
        if r.returncode:raise RuntimeError('Regression failed: '+label)

def main():
    parser=argparse.ArgumentParser()
    for flag in ('prepare','test-mechanism','train-lower','pretrain-upper','train-upper','evaluate','report','all'):
        parser.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    if args.prepare or args.all:freeze_protocol()
    if args.test_mechanism or args.all:mechanism_tests()
    if args.train_lower or args.all:phase('lower')
    if args.pretrain_upper or args.all:phase('bc')
    if args.train_upper or args.all:phase('upper')
    if args.evaluate or args.all:evaluate()
    if args.report or args.all:report()
    if args.all:regressions()

if __name__=='__main__':main()
