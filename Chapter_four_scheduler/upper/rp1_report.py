"""Audit saved RP1 models and summarize measured probability/greedy learning."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model import load_instance
from .env import FEATURE_NAMES
from .io import load_policy, write_json
from .rp1 import decision_states, greedy_feedback, probe

ARMS = ('baseline', 'advantage_only', 'matched_baseline', 'revised')


def joint_61(probes):
    return probes['O3']['probabilities'][1] * probes['O4_after_F2']['probabilities'][0]


def summarize(root):
    root = Path(root)
    summaries = {a: json.loads((root/a/'summary.json').read_text(encoding='utf-8')) for a in ARMS}
    instance = load_instance(json.loads((root/'revised/config.json').read_text(encoding='utf-8'))['instance_path'])
    states = decision_states(instance)
    oracle = json.loads((root/'revised/oracle_executions.json').read_text(encoding='utf-8'))
    rows, audit, curves = [], [], []
    for arm, summary in summaries.items():
        for result in summary['results']:
            seed = result['seed']
            directory = root/arm/f'seed_{seed}'
            initial = json.loads((directory/'initial_diagnostics.json').read_text(encoding='utf-8'))
            checkpoints = json.loads((directory/'checkpoints.json').read_text(encoding='utf-8'))
            initial_bytes = (root/'baseline'/f'seed_{seed}'/'initial_policy.json').read_bytes()
            assert initial_bytes == (directory/'initial_policy.json').read_bytes()
            for filename, expected in [('best_policy',result['best_checkpoint_Cmax']), ('final_policy',result['final_greedy_Cmax'])]:
                policy = load_policy(directory/(filename+'.json'), instance.digest, FEATURE_NAMES)
                feedback = greedy_feedback(instance, policy)
                assert feedback.Cmax == expected and not feedback.consistency_issues
                probabilities = probe(policy, states, oracle)
                if filename == 'final_policy':
                    for name in probabilities:
                        assert np.allclose(probabilities[name]['probabilities'], result['final_probes'][name]['probabilities'], atol=1e-7)
                audit.append(dict(arm=arm,seed=seed,checkpoint=filename,Cmax=feedback.Cmax,
                                  assignments=dict(feedback.schedule.assignments.order_to_factory),
                                  schedule=feedback.schedule.to_dict(),consistency_issues=list(feedback.consistency_issues)))
                if arm=='revised' and filename=='final_policy':
                    write_json(directory/'audited_factory_execution.json',dict(factories=feedback.factory_runs,metrics=feedback.metrics))
            p=result['final_probes']
            rows.append(dict(arm=arm,seed=seed,initial_Cmax=result['initial_greedy_Cmax'],
                             final_Cmax=result['final_greedy_Cmax'],best_Cmax=result['best_checkpoint_Cmax'],
                             best_episode=result['best_checkpoint_episode'],first_update_61=result['first_update_hit_61'],
                             update_61_fraction=result['update_hit_61_fraction'],sample_61_fraction=result['sampled_hit_61_fraction'],
                             initial_joint_61=joint_61(initial['probes']),final_joint_61=joint_61(p),
                             expected_Cmax=-p['O3']['expected_return_under_policy']*instance.time_upper_bound,
                             O3_F2=p['O3']['probabilities'][1],O4_F1_after_F1=p['O4_after_F1']['probabilities'][0],
                             O4_F1_after_F2=p['O4_after_F2']['probabilities'][0],
                             critic_errors={n:p[n]['critic_error'] for n in p}))
            for c in checkpoints:
                curves.append(dict(arm=arm,seed=seed,episode=c['episode'],greedy_Cmax=c['greedy_Cmax'],
                                   joint_61_probability=joint_61(c['probes']),
                                   actor_grad=c['update']['actor_grad_norm_mean'],critic_grad=c['update']['critic_grad_norm_mean'],
                                   O3_F2=c['probes']['O3']['probabilities'][1],
                                   O4_F1_after_F1=c['probes']['O4_after_F1']['probabilities'][0],
                                   O4_F1_after_F2=c['probes']['O4_after_F2']['probabilities'][0]))
    # Common-prefix controls: instrumentation/evaluation did not consume action RNG.
    for seed in (20261208,20261209,20261210):
        short=json.loads((root/'baseline'/f'seed_{seed}'/'checkpoints.json').read_text(encoding='utf-8'))
        long=json.loads((root/'matched_baseline'/f'seed_{seed}'/'checkpoints.json').read_text(encoding='utf-8'))
        for a,b in zip(short[:-1],long):  # ep300's partial batch differs from ep304.
            assert a['episode']==b['episode'] and a['greedy_Cmax']==b['greedy_Cmax']
            for state in a['probes']:
                assert np.allclose(a['probes'][state]['probabilities'],b['probes'][state]['probabilities'],atol=1e-7)
    original=json.loads((root/'original_48_diagnostics.json').read_text(encoding='utf-8'))['policy']
    checkpoint48=next(c for c in json.loads((root/'baseline/seed_20261208/checkpoints.json').read_text(encoding='utf-8')) if c['episode']==48)
    assert checkpoint48['greedy_Cmax']==84
    for state in original:
        assert np.allclose(original[state]['probabilities'],checkpoint48['probes'][state]['probabilities'],atol=1e-7)
    write_json(root/'comparison.json',dict(rows=rows,checkpoint_audit=audit,
                 identical_initial_weights=True,legacy_common_prefix_identical=True,original_48_reproduced=True,
                 expected_Cmax_scope='Diagnostic exact probability mixture of four real coordinator returns; never a training target'))
    with (root/'learning_curves.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(curves[0]))
        writer.writeheader();writer.writerows(curves)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    seeds=(20261208,20261209,20261210)
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True)
    for col,seed in enumerate(seeds):
        for arm,label,color in [('matched_baseline','Original update, 480 eps','#777777'),('revised','RP1 revised, 480 eps','#1673b1')]:
            selected=[c for c in curves if c['arm']==arm and c['seed']==seed]
            axes[0,col].step([c['episode'] for c in selected],[c['greedy_Cmax'] for c in selected],where='post',label=label,color=color)
            axes[1,col].plot([c['episode'] for c in selected],[c['joint_61_probability'] for c in selected],label=label,color=color)
        axes[0,col].axhline(61,ls=':',color='#34814e',lw=0.8)
        axes[0,col].set_title(f'Seed {seed}')
        axes[1,col].set(xlabel='Training episodes',ylim=(0,1))
    axes[0,0].set_ylabel('Greedy actual Cmax')
    axes[1,0].set_ylabel('P(allocation with Cmax=61)')
    axes[0,0].legend(fontsize=8)
    fig.suptitle('RP1: same fixed instance and frozen local dispatch; evaluation after each update',fontsize=11)
    fig.tight_layout()
    fig.savefig(root/'learning_curves.svg',metadata={'Date':None})
    fig.savefig(root/'learning_curves.png',dpi=140)
    plt.close(fig)
    print(json.dumps(rows,ensure_ascii=False,indent=2))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='reports/P4_C03_U1_RP1')
    summarize(parser.parse_args().root)
