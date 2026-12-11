"""Run the exact downloaded SciPy differential_evolution implementation.

Pure-Python optimizer is loaded from the committed source snapshot. Its imports
use the installed SciPy compiled/support library; no mutation/crossover/selection
is reimplemented here. Explicit population size avoids dimension-scaled budgets.
"""
import importlib.util
from pathlib import Path
import time
import numpy as np
from formal_benchmark.decoders.random_key_decoder import RandomKeyDecoder

SOURCE=Path(__file__).resolve().parents[2]/'third_party/f0_sources/scipy_differentialevolution.py'
spec=importlib.util.spec_from_file_location('chapter_four_upstream_scipy_de',SOURCE)
upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
differential_evolution=upstream.differential_evolution


def search(instance,seed,*,population=24,generations=20,on_evaluation=None):
    if population<5 or generations<1: raise ValueError('DE requires population>=5 and generations>=1')
    decoder=RandomKeyDecoder(instance);rng=np.random.default_rng(seed)
    initial=rng.random((population,decoder.layout.dimension))
    history=[];generations_log=[];best=float('inf');start=time.perf_counter()
    def objective(x):
        nonlocal best
        result=decoder.decode(x);best=min(best,result['Cmax'])
        row=dict(evaluation=len(history)+1,Cmax=result['Cmax'],best_Cmax=best,elapsed=time.perf_counter()-start)
        history.append(row)
        if on_evaluation: on_evaluation(dict(**row,result=result))
        return result['Cmax']
    def callback(intermediate_result):
        generations_log.append(dict(generation=len(generations_log)+1,Cmax=float(intermediate_result.fun),elapsed=time.perf_counter()-start))
    result=differential_evolution(objective,[(0.,1.)]*decoder.layout.dimension,
                                  strategy='best1bin',mutation=(.5,1.),recombination=.7,
                                  init=initial,maxiter=generations,tol=0.,atol=-1.,polish=False,
                                  rng=rng,workers=1,updating='immediate',callback=callback)
    decoded=decoder.decode(result.x)
    if decoded['Cmax']!=result.fun: raise RuntimeError('DE objective not reproducible')
    return dict(result=decoded,history=history,generations=generations_log,nfev=result.nfev,
                nit=result.nit,optimizer_success=bool(result.success),message=str(result.message),
                elapsed=time.perf_counter()-start,source=str(SOURCE),seed=seed,
                initial_best=min(r['Cmax'] for r in history[:population]))
