"""Recompute publication tables and figures from independently checked schedules."""
from collections import defaultdict
import csv
import statistics
import numpy as np
from .f2_data import (OUT,ALGORITHMS,SEEDS,RL,M,I,S,prepare,selection,read,
                      write,resolve,sha256)
from .f2_evaluate import verified,TEST
from .unified import jsonl


def table(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(rows):
    result = []
    scale = []
    seed_rows = []
    for a in ALGORITHMS:
        sample = [r for r in rows if r['algorithm']==a]
        def stats(subset):
            x = [r['Cmax'] for r in subset]
            return dict(n=len(x),mean=statistics.mean(x),std=statistics.pstdev(x),
                        median=statistics.median(x),minimum=min(x),maximum=max(x),
                        legal=sum(r['valid'] for r in subset)/len(x))
        seeds = {}
        for seed in SEEDS:
            item = dict(algorithm=a,seed=seed,**stats([r for r in sample if r['seed']==seed]))
            seed_rows.append(item)
            seeds[str(seed)] = item['mean']
        for k in ('small','medium','large'):
            scale.append(dict(algorithm=a,size=k,**stats([r for r in sample if r['size']==k])))
        result.append(dict(algorithm=a,**stats(sample),**seeds))
    table('main_seven_comparison',result)
    table('per_seed',seed_rows)
    table('by_size',scale)
    return result,scale


def inference(rows,pairs):
    times = []
    detail = []
    checkpoints = []
    for a in ALGORITHMS:
        sample = [r for r in rows if r['algorithm']==a]
        cost = sum(r['seconds'] for r in sample)
        history = train = val = replay = 0.
        for seed in SEEDS:
            if a not in RL:
                continue
            pair = pairs[a,seed]
            r = read(resolve(pair['receipt']))
            replay += r['replay_seconds'] if 'replay_seconds' in r else pair['replay_seconds']
            for k in ('lower','upper'):
                layer = r[k]
                history += layer['best'].get('history_seconds',0.)
                train += layer['train_seconds']
                val += layer['validation_seconds']
                checkpoints.append(dict(algorithm=a,seed=seed,layer=k,
                         best_point=layer.get('best_point','RP7'),validation=layer.get('best_score','RP7'),
                         path=layer['best']['path'],sha256=layer['best']['sha256']))
                c = layer.get('counts',{})
                detail.append(dict(algorithm=a,seed=seed,layer=k,train_seconds=layer['train_seconds'],
                           validation_seconds=layer['validation_seconds'],historical=layer['best'].get('history_seconds',0),
                           episodes=layer.get('n_episodes',0),coverage=layer.get('coverage',0),
                           updates=layer.get('updates',0),optimizer_steps=layer.get('optimizer_steps',0),
                           **{x:c.get(x,0) for x in ('upper','physical','START','WAIT','micro','PASS','factory_executions')}))
        times.append(dict(algorithm=a,train_s=train,validation_s=val,replay_s=replay,historical_rp7_s=history,
                          online_s=cost if a in RL else 0,search_s=cost if a not in RL else 0,
                          mean_execution_s=cost/len(sample),
                          candidates=sum(r['candidates'] for r in sample),rechecks=sum(r['rechecks'] for r in sample)))
    table('best_sha256',checkpoints)
    table('timing',times)
    table('training_budget',detail)
    return times


def bootstrap(rows):
    panel = defaultdict(list)
    for row in rows:
        panel[row['algorithm'],row['instance']].append(row['Cmax'])
    ids = sorted({r['instance'] for r in rows})
    matrix = np.array([[np.mean(panel[a,i]) for i in ids] for a in ALGORITHMS])
    avg = matrix.mean(axis=1)
    indices = np.random.default_rng(20268599).integers(0,len(ids),(10000,len(ids)))
    table('per_instance_mean',[dict(instance=i,**{a:matrix[j,k] for j,a in enumerate(ALGORITHMS)})
                              for k,i in enumerate(ids)])
    results = []
    for j,a in enumerate(ALGORITHMS[:-1]):
        diff = matrix[-1]-matrix[j]
        lo,hi = np.percentile(diff[indices].mean(1),[2.5,97.5])
        results.append(dict(reference=a,proposed_minus_reference=float(diff.mean()),
                            low=float(lo),high=float(hi),relative_reduction_pct=100*(avg[j]-avg[-1])/avg[j],
                            wins=int((diff<0).sum()),ties=int((diff==0).sum()),losses=int((diff>0).sum())))
    table('paired_bootstrap',results)
    return results


def figures(rows,scale,pairs,search_curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.axisbelow':True,
                         'axes.grid':True,'grid.alpha':.18})
    dest = OUT/'figures'
    dest.mkdir(exist_ok=True)
    colors = ['#45596a','#8e7849','#6698b0','#166287','#ad5377','#dd8433','#007667']
    def save(fig,name):
        fig.tight_layout()
        for fmt in ('svg','png'):
            fig.savefig(dest/(name+'.'+fmt),dpi=210,bbox_inches='tight')
        plt.close(fig)
    fig,ax = plt.subplots(figsize=(9,4.6))
    grouped = [[r['Cmax'] for r in rows if r['algorithm']==a] for a in ALGORITHMS]
    boxes = ax.boxplot(grouped,patch_artist=True,showmeans=True,medianprops={'color':'black'},
                       meanprops={'marker':'D','markerfacecolor':'white','markeredgecolor':'black','markersize':4})
    for box,c in zip(boxes['boxes'],colors):
        box.set_facecolor(c)
        box.set_alpha(.72)
    ax.set_xticks(range(1,8),ALGORITHMS,rotation=13)
    ax.set_ylabel('Global makespan')
    ax.set_title('54 schedules per method   /   diamond = mean',loc='left')
    save(fig,'global_cmax')
    fig,ax = plt.subplots(figsize=(10,4.8))
    for j,a in enumerate(ALGORITHMS):
        vals = [r['mean'] for r in scale if r['algorithm']==a]
        ax.bar(np.arange(3)+(j-3)*.115,vals,.108,label=a,color=colors[j])
    ax.set_xticks(range(3),['4–5 orders','6 orders','7–8 orders'])
    ax.set_ylabel('Mean global makespan')
    ax.legend(loc='upper left',bbox_to_anchor=(1,.95),frameon=False)
    save(fig,'order_size')
    fig,axes = plt.subplots(1,2,figsize=(9,3.6),sharey=True)
    for ax,a,c in zip(axes,ALGORITHMS[:2],colors):
        x = np.array([curve for method,curve in search_curves if method==a])
        ax.plot(np.arange(1,505),x.mean(0),c=c,lw=2)
        ax.set_title(a+'   /   54 searches')
        ax.set_xlabel('Candidate evaluations')
    axes[0].set_ylabel('Mean best global makespan')
    save(fig,'search_convergence')
    curve_rows = []
    for layer in ('lower','upper'):
        methods = RL if layer=='upper' else RL[:-1]
        fig,axes = plt.subplots(2,len(methods),figsize=(3.1*len(methods),5.4),squeeze=False)
        for j,a in enumerate(methods):
            for s,c in zip(SEEDS,('#086788','#c55c26','#69589c')):
                data = read(resolve(pairs[a,s]['receipt']))[layer]
                log = list(jsonl(resolve(data['episodes'])))
                for b in range(0,len(log),12):
                    part = log[b:b+12]
                    curve_rows.append(dict(layer=layer,algorithm=a,seed=s,point=part[-1]['point'],
                                      training_block_Cmax=np.mean([r['Cmax'] for r in part])))
                cr = [r for r in curve_rows if (r['layer'],r['algorithm'],r['seed'])==(layer,a,s)]
                axes[0,j].plot([r['point'] for r in cr],[r['training_block_Cmax'] for r in cr],color=c,lw=1.3)
                v = data['validation']
                axes[1,j].plot([x['point'] for x in v],[x['mean'] for x in v],'.-',color=c,label=str(s))
                axes[1,j].scatter([data['best_point']],[data['best_score']],s=42,facecolor='white',edgecolor=c,zorder=5)
            axes[0,j].set_title(a)
            axes[1,j].set_xlabel('Allocation episodes' if layer=='upper' else 'START + WAIT')
        axes[0,0].set_ylabel('Training Cmax / 12 episodes')
        axes[1,0].set_ylabel('Validation global Cmax')
        axes[1,-1].legend(frameon=False,fontsize=8)
        save(fig,layer+'_training_validation')
    table('training_curves',curve_rows)


def report():
    pairs = selection()
    tests = {r['id']:r for r in prepare()['tests']}
    rows,search_curves = [],[]
    for r in verified():
        info = tests[r['instance']]
        a = r['algorithm']
        if a not in RL:
            search_curves.append((a,[x['best_Cmax'] for x in r['history']]))
        rows.append(dict(algorithm=a,seed=r['seed'],instance=r['instance'],size=info['size'],
              orders=info['orders'],stages=info['stages'],factories=info['factories'],
              Cmax=r['Cmax'],valid=r['valid'],seconds=r.get('inference_seconds',r.get('search_seconds')),
              candidates=r.get('search_evaluations',0),rechecks=r.get('confirmations',0),
              upper_sha=r.get('upper_sha',''),lower_sha=r.get('lower_sha',''),
              **{k:r['counts'].get(k,0) for k in ('START','WAIT','PASS','micro','physical','upper')},
              assignment=' '.join(o+'='+f for o,f in r['schedule']['assignments']['order_to_factory']),
              factory_Cmax=' '.join(k+'='+str(v['Cmax']) for k,v in r['factory_runs'].items())))
    if len(rows)!=378:
        raise ValueError('No partial report')
    table('per_instance_seed_results',rows)
    table('panel_54x7',[dict(seed=s,instance=i,**{r['algorithm']:r['Cmax'] for r in rows
                      if r['seed']==s and r['instance']==i}) for s in SEEDS for i in tests])
    main,scale = summary(rows)
    times = inference(rows,pairs)
    boot = bootstrap(rows)
    figures(rows,scale,pairs,search_curves)
    failures = [read(p) for p in sorted(OUT.rglob('attempt_error.json'))]
    failures += [read(p) for p in sorted((TEST/'failures').glob('*.json'))]
    write(OUT/'attempt_failures.json',failures)
    write(OUT/'summary.json',dict(main=main,scale=scale,times=times,bootstrap=boot))
    from .f2_writeup import write_report
    write_report(main,scale,times,boot,rows,failures)
    return main


def manifest():
    files = {p.relative_to(OUT).as_posix():sha256(p) for p in sorted(OUT.rglob('*'))
             if p.is_file() and p.name not in ('sha_manifest.json','progress.json') and p.suffix!='.part'}
    write(OUT/'sha_manifest.json',files)
    return len(files)
