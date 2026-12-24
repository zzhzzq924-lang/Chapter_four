"""Validation for the static case files; no FlexHRCA code is imported."""
from __future__ import annotations
import csv, json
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
    for row in modes:
        assert row["worker_id"] is None or row["worker_id"] in human_ids
        assert row["robot_id"] is None or row["robot_id"] in robot_ids
        if row["status"] == "unavailable":
            assert row["duration"] is None
        else:
            assert row["status"] == "available" and isinstance(row["duration"], (int, float)) and row["duration"] > 0
    with (ROOT / "operations.csv").open(encoding="utf-8-sig", newline="") as f:
        assert sum(1 for _ in csv.DictReader(f)) == 11
    with (ROOT / "execution_modes.csv").open(encoding="utf-8-sig", newline="") as f:
        csv_modes = list(csv.DictReader(f))
        assert len(csv_modes) == 4125
    for j in (0, len(modes) // 2, len(modes) - 1):
        assert csv_modes[j]["configuration_id"] == modes[j]["configuration_id"]
        assert int(csv_modes[j]["stage_id"]) == modes[j]["stage_id"]
        assert csv_modes[j]["mode"] == modes[j]["mode"]
        if modes[j]["duration"] is None:
            assert csv_modes[j]["duration"] in ("", "None")
        else:
            assert float(csv_modes[j]["duration"]) == float(modes[j]["duration"])
    with (ROOT / "configurations.csv").open(encoding="utf-8-sig", newline="") as f:
        assert sum(1 for _ in csv.DictReader(f)) == 25
    print("PASS: 11 unique stages, acyclic DAG, 25 configurations, 4125 mode rows, resources and durations consistent")

if __name__ == "__main__":
    main()
