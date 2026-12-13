import pytest

from formal_benchmark.f8_experts import (deduplicate_states, expert_manifest,
    generate_expert_trajectories, generate_real_expert_trajectory, suffix_target, teacher_action)


def test_teacher_and_suffix_use_only_real_prefix():
    assert teacher_action([(9, 8, "F2", 1), (9, 7, "F1", 0)]) == 0
    assert suffix_target(10, 4, 2) == -3


def test_random_prefix_is_not_used_as_expert_label():
    parents = [{"id": "P1"}, {"id": "P2"}]

    def rollout(parent, branch):
        return {"final_cmax": 10, "scale": 2, "steps": [
            {"current_order": "O1", "assigned_orders": (), "mask": [True, True],
             "teacher_candidates": [(8, 7, "F1", 0), (7, 8, "F2", 1)],
             "prefix_before": 0, "after_ecf": branch == 0},
            {"current_order": "O2", "assigned_orders": (("O1", "F1"),), "mask": [True, True],
             "teacher_candidates": [(10, 6, "F1", 0), (10, 5, "F2", 1)],
             "prefix_before": 4, "after_ecf": True},
        ]}

    trajectories = generate_expert_trajectories(parents, rollout)
    assert len(trajectories) == 8
    assert not any("teacher_action" in s for t in trajectories if t["trajectory"] != 0 for s in t["steps"][:1])
    rows = [s for t in trajectories for s in t["steps"] if "teacher_action" in s]
    unique, duplicates = deduplicate_states(rows)
    assert duplicates > 0
    assert expert_manifest(trajectories, unique, duplicates)["trajectories"] == 8


def test_contradictory_duplicate_state_is_error():
    row = {"parent": "P", "assigned_orders": (), "current_order": "O", "mask": [True],
           "teacher_action": 0, "target": -1}
    other = dict(row, teacher_action=1)
    with pytest.raises(ValueError, match="Contradictory"):
        deduplicate_states([row, other])


def test_real_upper_expert_uses_event_environment():
    from model import generate_instance
    from formal_benchmark.f7_runtime import make_agent
    config = dict(orders=2, stages_per_order=4, topology="fork_join", release_time=0,
                  qualification_probability=1.0, conflict_probability=1.0,
                  mode_weights={"H": 1, "R": 1, "H/R": 1, "H&R": 1},
                  factories=[dict(workers=2, robots=2, stations=1, duration_multiplier=1),
                             dict(workers=2, robots=2, stations=1, duration_multiplier=1)])
    instance = generate_instance(config, 88155)
    row = generate_real_expert_trajectory(instance, make_agent("lower"), "fixture-lower", branch=1, seed=3)
    assert row["final_cmax"] > 0
    assert any(step["random_prefix"] for step in row["steps"])
    assert all(step["lower_sha"] == "fixture-lower" for step in row["steps"])

