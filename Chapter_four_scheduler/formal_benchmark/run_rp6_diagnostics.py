"""RP6 frozen-model mechanism diagnostics; no training path or optimizer call."""
import argparse
import json
import torch
from diagnostics.rp6.protocol import freeze, verify
from diagnostics.rp6.action import audit, counterfactual
from diagnostics.rp6.coordination import order_probe, conflict_probe, d3qn_probe, d3qn_action_counterfactual
from diagnostics.rp6.reward import mc_critic, sampled_advantages, cf_advantages, reward_recalculation
from diagnostics.rp6.summarize import source_audit, summarize


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('prepare','audit','action','coordination','reward','summary'))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.stage=='prepare':
        result=freeze()
        print(json.dumps(dict(cases=len(result['cases']),protected=len(result['protected']),
                              checkpoints=len(result['checkpoints'])),ensure_ascii=False))
    elif args.stage=='audit':
        verify(freeze());print(source_audit())
    elif args.stage=='action':
        states=audit(smoke=args.smoke)
        print('selected_states',len(states),'counterfactual_rollouts',
              counterfactual(smoke=args.smoke))
    elif args.stage=='coordination':
        rows=order_probe(smoke=args.smoke)
        print('station_order_systems',len(rows),'conflict_pairs',
              len(conflict_probe(smoke=args.smoke)),'d3qn_compatible',
              d3qn_probe(smoke=args.smoke))
        print('d3qn_same_suffix',d3qn_action_counterfactual(smoke=args.smoke))
    elif args.stage=='reward':
        print('critic_MC_rollouts',mc_critic(smoke=args.smoke),
              'sampled_active_actions',sampled_advantages(smoke=args.smoke),
              'CF_advantages',cf_advantages(smoke=args.smoke))
        print('reward',reward_recalculation(smoke=args.smoke)['trajectories'])
    else:
        print(summarize(smoke=args.smoke))


if __name__=='__main__':
    main()
