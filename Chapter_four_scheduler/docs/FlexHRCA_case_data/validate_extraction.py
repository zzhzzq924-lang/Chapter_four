"""Validation for the static case files; no FlexHRCA code is imported."""
from __future__ import annotations
import csv, json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main() -> None:
    case = json.loads((ROOT / "case_original.json").read_text(encoding="utf-8"))
    template = case["product_templates"][0]
    stages = template["stages"]
    ids = [s["stage_id"] for s in stages]
    assert len(ids) == len(set(ids)) == 11
    idset = set(ids)
    for stage in stages:
        assert all(p in idset and p < stage["stage_id"] for p in stage["direct_predecessors"])
    # Acyclicity follows from the strict predecessor numbering; this also checks every edge.
    for stage in stages:
        for p in stage["direct_predecessors"]:
            assert p != stage["stage_id"]
    resources = case["resources"]
    human_ids = {x["id"] for x in resources["humans"]}
    robot_ids = {x["id"] for x in resources["robots"]}
    configs = case["configurations"]
    assert len(configs) == 25
    assert {x["configuration_id"] for x in configs} == {f"H{h}R{r}" for h in range(1, 6) for r in range(1, 6)}
    modes = case["execution_modes"]
    assert len(modes) == 4125
    totals = Counter(x["mode"] for x in modes)
    statuses = Counter((x["mode"], x["status"]) for x in modes)
    assert totals == Counter({"H": 825, "R": 825, "H&R": 2475})
    assert statuses == Counter({
        ("H", "available"): 750, ("H", "unavailable"): 75,
        ("R", "available"): 450, ("R", "unavailable"): 375,
        ("H&R", "available"): 74, ("H&R", "unavailable"): 2401,
    })
    assert len({(x["configuration_id"], x["stage_id"], x["mode"], x["worker_id"], x["robot_id"])
                for x in modes}) == len(modes)
    config_by_id = {x["configuration_id"]: x for x in configs}
    for row in modes:
        assert row["worker_id"] is None or row["worker_id"] in human_ids
        assert row["robot_id"] is None or row["robot_id"] in robot_ids
        if row["status"] == "unavailable":
            assert row["duration"] is None
        else:
            assert row["status"] == "available" and isinstance(row["duration"], (int, float)) and row["duration"] > 0
    with (ROOT / "operations.csv").open(encoding="utf-8-sig", newline="") as f:
        csv_operations = list(csv.DictReader(f))
    assert len(csv_operations) == len(stages)
    for row, stage in zip(csv_operations, stages):
        for key, value in stage.items():
            actual = json.loads(row[key]) if key == 'direct_predecessors' else int(row[key]) if key == 'stage_id' else row[key]
            assert actual == value, (key, actual, value)
    with (ROOT / "execution_modes.csv").open(encoding="utf-8-sig", newline="") as f:
        csv_modes = list(csv.DictReader(f))
        assert len(csv_modes) == 4125
    assert len(csv_modes) == len(modes)
    for csv_row, item in zip(csv_modes, modes):
        assert csv_row["configuration_id"] == item["configuration_id"]
        assert int(csv_row["stage_id"]) == item["stage_id"]
        assert csv_row["operation_code"] == item["operation_code"]
        assert csv_row["mode"] == item["mode"]
        assert (csv_row["worker_id"] or None) == item["worker_id"]
        assert (csv_row["robot_id"] or None) == item["robot_id"]
        assert csv_row["status"] == item["status"]
        if item["duration"] is None:
            assert csv_row["duration"] in ("", "None")
        else:
            assert float(csv_row["duration"]) == float(item["duration"])
        raw_csv = json.loads(csv_row["raw_time"])
        assert raw_csv == item["raw_time"]
    for cfg_id, cfg in config_by_id.items():
        rows = [x for x in modes if x["configuration_id"] == cfg_id]
        assert len(rows) == 11 * (cfg["human_count"] + cfg["robot_count"] + cfg["human_count"] * cfg["robot_count"])
        for stage_id in ids:
            actual = {(x['mode'], x['worker_id'], x['robot_id']) for x in rows if x['stage_id'] == stage_id}
            expected = {('H', h, None) for h in cfg['human_ids']} | {('R', None, r) for r in cfg['robot_ids']} | {('H&R', h, r) for h in cfg['human_ids'] for r in cfg['robot_ids']}
            assert actual == expected
        assert all((x["worker_id"] is None or x["worker_id"] in cfg["human_ids"]) and
                   (x["robot_id"] is None or x["robot_id"] in cfg["robot_ids"]) for x in rows)
    with (ROOT / "configurations.csv").open(encoding="utf-8-sig", newline="") as f:
        csv_configs = list(csv.DictReader(f))
    assert len(csv_configs) == len(configs)
    for row, cfg in zip(csv_configs, configs):
        for key, value in cfg.items():
            actual = json.loads(row[key]) if isinstance(value, list) else int(row[key]) if type(value) is int else row[key]
            assert actual == value
    deterministic = json.loads((ROOT / 'case_deterministic.json').read_text(encoding='utf-8'))
    assert deterministic['product_templates'] == case['product_templates']
    assert deterministic['configurations'] == configs
    assert len(deterministic['execution_modes']) == len(modes)
    for original, derived in zip(modes, deterministic['execution_modes']):
        assert {k:v for k,v in original.items() if k != 'raw_time'} == {k:v for k,v in derived.items() if k != 'raw_time'}
        for key in ('status', 'type', 'parameters', 'raw_expression', 'deterministic_time'):
            assert original['raw_time'].get(key) == derived['raw_time'].get(key)
    print('Mode counts (computed):', {m: {'all': totals[m], 'available': statuses[(m, 'available')], 'unavailable': statuses[(m, 'unavailable')]} for m in totals})
    print("PASS: 11 unique stages, acyclic DAG, 25 configurations, 4125 mode rows, resources and durations consistent")

if __name__ == "__main__":
    main()
