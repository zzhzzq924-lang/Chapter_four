"""Frozen multi-order RP1 training and held-out recipes from the B generator."""

from model import generate_instance


def suites():
    train = {
        'M2_S12': generate_instance(dict(factories=[dict(workers=3, robots=2, stations=3)], orders=2,
                                         stages_per_order=6, topology='fork_join', conflict_probability=.45,
                                         qualification_probability=.8, duration_range=[1, 18]), 20261241),
        'M3_S18': generate_instance(dict(factories=[dict(workers=3, robots=2, stations=3)], orders=3,
                                         stages_per_order=6, topology='fork_join', conflict_probability=.4,
                                         qualification_probability=.8, duration_range=[1, 18]), 20261242),
        'M2_S16': generate_instance(dict(factories=[dict(workers=2, robots=2, stations=3)], orders=2,
                                         stages_per_order=8, topology='fork_join', conflict_probability=.35,
                                         qualification_probability=.85, duration_range=[1, 20]), 20261243),
    }
    test = {
        'H_M2_S14': generate_instance(dict(factories=[dict(workers=3, robots=2, stations=2)], orders=2,
                                           stages_per_order=7, topology='fork_join', conflict_probability=.5,
                                           qualification_probability=.8, duration_range=[1, 20]), 20261244),
        'H_M3_S15': generate_instance(dict(factories=[dict(workers=3, robots=3, stations=3)], orders=3,
                                           stages_per_order=5, topology='fork_join', conflict_probability=.45,
                                           qualification_probability=.8, duration_range=[1, 20]), 20261245),
    }
    return train, test
