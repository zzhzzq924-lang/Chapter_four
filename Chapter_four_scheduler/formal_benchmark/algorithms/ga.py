"""True random-key genetic search using the common deterministic EventEnv decoder."""
from __future__ import annotations
import time, numpy as np
from formal_benchmark.decoders.random_key_decoder import RandomKeyDecoder

def search(instance, seed, population=24, generations=20, mutation_rate=.15):
    if population < 4 or generations < 1: raise ValueError('invalid GA budget')
    rng=np.random.default_rng(seed); decoder=RandomKeyDecoder(instance); start=time.perf_counter()
    pop=rng.random((population,decoder.layout.dimension)); history=[]; best=None
    def evaluate(x):
        nonlocal best
        result=decoder.decode(np.asarray(x)); c=float(result['Cmax'])
        if best is None or c<best: best=c
        history.append(dict(evaluation=len(history)+1,Cmax=c,best_Cmax=best,elapsed=time.perf_counter()-start))
        return c,result
    scores=np.array([evaluate(x)[0] for x in pop])
    generations_log=[]
    for g in range(generations):
        elite=pop[np.argsort(scores)[:max(2,population//4)]]
        children=[]
        while len(children)<population:
            p1,p2=elite[rng.integers(len(elite))],elite[rng.integers(len(elite))]
            mask=rng.random(decoder.layout.dimension)<.5; child=np.where(mask,p1,p2).copy()
            mut=rng.random(decoder.layout.dimension)<mutation_rate
            child[mut]=rng.random(mut.sum()); children.append(child)
        cand=np.asarray(children); cs=np.array([evaluate(x)[0] for x in cand])
        merged=np.concatenate((pop,cand)); ms=np.concatenate((scores,cs)); keep=np.argsort(ms)[:population]
        pop,scores=merged[keep],ms[keep]; generations_log.append(dict(generation=g+1,Cmax=float(scores.min()),elapsed=time.perf_counter()-start))
    i=int(np.argmin(scores)); c,result=evaluate(pop[i]); return dict(result=result,history=history,generations=generations_log,nfev=len(history),nit=generations,elapsed=time.perf_counter()-start,source='formal_benchmark.algorithms.ga',seed=seed,operators='uniform_crossover+per-gene-mutation+elitism')
