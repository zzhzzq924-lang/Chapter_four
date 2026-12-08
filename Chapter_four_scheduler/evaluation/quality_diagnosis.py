"""Decompose U1 fixed/MAPPO regression into candidates, order and waiting."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from engine import EventEnv, StartAction
from allocation.coordinator import project_factory
from model import FactoryAssignment, load_instance
from validation.consistency import check_schedule
from lower.quality import QualityStationEnv
from lower.variable import VariableStationEnv
from lower.quality_io import load_policy as load_quality_policy
from lower.variable_io import load_policy as load_variable_policy, checkpoint_format
from lower.train import run_episode


def selected(data):
    result = {}
    for run in data['factories'].values():
        if run.get('idle'): continue
        result.update({r['stage_id']: r['chosen_alternative_id'] for r in run['records']})
    return result


def factory_selected(data, factory):
    run = data['factories'][factory]
    return {r['stage_id']: r['chosen_alternative_id'] for r in run.get('records', [])}


def replay(projected, choices, priority):
    env = EventEnv(projected)
    starts = 0; waits = 0; wait_time = 0
    order = list(priority)
    guard = 8 * max(1, len(projected.stages)) + 10
    for _ in range(guard):
        if env.terminated: break
        legal = {a.stage_id: a for a in env.get_legal_actions() if isinstance(a, StartAction)
                 and choices.get(a.stage_id) == a.alternative_id}
        if legal:
            pick = next((sid for sid in order if sid in legal), sorted(legal)[0])
            env.step(legal[pick]); starts += 1
        else:
            before = env.now; env.advance_to_next_event(); waits += 1; wait_time += env.now - before
    if not env.terminated: raise RuntimeError('Replay did not complete')
    checked = check_schedule(projected, env.get_schedule()).require_valid()
    return dict(Cmax=checked.Cmax, starts=starts, waits=waits, wait_time=wait_time,
                records=[r.__dict__ if hasattr(r, '__dict__') else {'stage_id': r.stage_id, 'chosen_alternative_id': r.chosen_alternative_id, 'start': r.start, 'end': r.end} for r in env.get_schedule().records])


def candidate_total(projected, choices):
    q = {x.id: x for x in projected.alternatives}
    return sum(q[a].duration for a in choices.values())


def candidate_by_order(projected, choices):
    """Return candidate-duration totals grouped by order for auditability."""
    alternatives = {x.id: x for x in projected.alternatives}
    stages = {x.id: x for x in projected.stages}
    totals = {}
    for stage_id, alternative_id in choices.items():
        alternative = alternatives[alternative_id]
        order_id = stages[stage_id].order_id
        totals[order_id] = totals.get(order_id, 0) + alternative.duration
    return totals


def diagnose(root, instance_path):
    root = Path(root); instance = load_instance(instance_path)
    output = []
    for suffix in ('fixed', 'mappo'):
        data = json.loads((root / f'02_{suffix}.json').read_text(encoding='utf-8'))
        for factory, run in data['factories'].items():
            if run.get('idle'): continue
            projected = project_factory(instance, FactoryAssignment(tuple(tuple(p) for p in data['schedule']['assignments']['order_to_factory'])), factory)
            choices = factory_selected(data, factory)
            priority = [r['stage_id'] for r in run['records']]
            output.append(dict(source=suffix, factory=factory, candidate_duration_sum=candidate_total(projected, choices),
                               candidate_duration_by_order=candidate_by_order(projected, choices),
                               observed_Cmax=run['Cmax'], observed_start_order=priority,
                               observed_passes=sum(d['action_kind'] == 'PASS' for d in run.get('decisions', [])),
                               observed_wait_time=sum(d['dt'] for d in run.get('decisions', []) if d.get('global_advance')),
                               replay_observed_order=replay(projected, choices, priority),
                               replay_fixed_order=replay(projected, choices, [r['stage_id'] for r in json.loads((root / '02_fixed.json').read_text())['factories'][factory].get('records', [])]),
                               choices=choices))
    # Crossed counterfactuals isolate choices versus order for F2.
    fixed = json.loads((root / '02_fixed.json').read_text()); mappo = json.loads((root / '02_mappo.json').read_text())
    for factory in ('F1', 'F2'):
        assignment = FactoryAssignment(tuple(tuple(p) for p in mappo['schedule']['assignments']['order_to_factory']))
        projected = project_factory(instance, assignment, factory)
        fc, mc = factory_selected(fixed, factory), factory_selected(mappo, factory)
        fo = [r['stage_id'] for r in fixed['factories'][factory]['records']]
        mo = [r['stage_id'] for r in mappo['factories'][factory]['records']]
        output.append(dict(source='crossed', factory=factory,
                           fixed_choices_fixed_order=replay(projected, fc, fo), fixed_choices_mappo_order=replay(projected, fc, mo),
                           mappo_choices_fixed_order=replay(projected, mc, fo), mappo_choices_mappo_order=replay(projected, mc, mo),
                           fixed_candidate_sum=candidate_total(projected, fc), mappo_candidate_sum=candidate_total(projected, mc)))
    (root / 'quality_decomposition.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    return output


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True); p.add_argument('--instance', required=True); args = p.parse_args()
    print(json.dumps(diagnose(args.root, args.instance), ensure_ascii=False))


if __name__ == '__main__': main()
