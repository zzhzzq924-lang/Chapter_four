"""Build the three versioned B-stage fixtures: python -m model.examples."""

from dataclasses import replace
import json
from pathlib import Path

from .resources import Factory, Worker, Robot, Station
from .instance import (
    Alternative, GENERATOR_VERSION, Instance, Order, Stage, Task,
    generate_instance, save_instance,
)
from .alternatives import compile_alternatives, feasible_factories_by_order


def example_hrc():
    metadata = dict(generator_version=GENERATOR_VERSION, seed=20261208,
                    recipe='explicit H4 -> HR3 -> R5; independent H/R task H2 or R6',
                    config=dict(time_unit='tick', topology='three-stage chain plus independent root'))
    return Instance(
        'example_hrc', (Factory('F1', ('H1',), ('R1',), ('K1', 'K2')),),
        (Worker('H1', 'F1', ('assembly',), ('K1', 'K2')),),
        (Robot('R1', 'F1', ('assembly',), ('K1', 'K2')),),
        (Station('K1', 'F1', ('assembly',)), Station('K2', 'F1', ('assembly',))),
        (Order('O1', ('T1', 'T2')),), (Task('T1', 'O1', ('A1', 'A2', 'A3')), Task('T2', 'O1', ('B1',))),
        (Stage('A1', 'O1', 'T1', (), ('H',), ('G_A',)),
         Stage('A2', 'O1', 'T1', ('A1',), ('HR',), ('G_A',)),
         Stage('A3', 'O1', 'T1', ('A2',), ('R',), ('G_A',)),
         Stage('B1', 'O1', 'T2', (), ('H', 'R'), ('G_B',))),
        (Alternative('Q1', 'A1', 'F1', 'K1', 'H', 'H1', None, 4),
         Alternative('Q2', 'A2', 'F1', 'K1', 'HR', 'H1', 'R1', 3),
         Alternative('Q3', 'A3', 'F1', 'K1', 'R', None, 'R1', 5),
         Alternative('Q4', 'B1', 'F1', 'K2', 'H', 'H1', None, 2),
         Alternative('Q5', 'B1', 'F1', 'K2', 'R', None, 'R1', 6)),
        ('G_A', 'G_B'), (('H1', 'R1'),), 20,
        generation_config_json=json.dumps(metadata, sort_keys=True))


def examples():
    return {
        'example_hrc.json': example_hrc(),
        'example_dag.json': generate_instance(dict(
            factories=[dict(workers=2, robots=2, stations=2)], orders=1,
            stages_per_order=6, conflict_probability=0, topology='fork_join'), 20261209),
        'example_distributed.json': generate_instance(dict(
            factories=[dict(workers=1, robots=1, stations=1, duration_multiplier=1),
                       dict(workers=2, robots=2, stations=2, duration_multiplier=3)],
            orders=2, stages_per_order=6), 20261210),
    }


def main():
    root = Path(__file__).resolve().parents[1] / 'instances'
    for name, instance in examples().items():
        instance = replace(instance, id=name.removesuffix('.json'))
        compiled = compile_alternatives(instance)
        save_instance(instance, root / name)
        print(json.dumps(dict(file=name, digest=instance.digest, stages=len(instance.stages),
                              alternatives=len(compiled.alternatives),
                              feasible_factories=feasible_factories_by_order(compiled)), ensure_ascii=False))


if __name__ == '__main__':
    main()
