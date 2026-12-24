"""Build the 20 deterministic distributed Battery-pack scenarios.

This is a data adapter only.  It reads the already extracted deterministic
case, copies only source-declared alternatives, and writes the existing
Chapter-four ``Instance`` JSON shape.  It never imports or calls EventEnv,
FlexHRCA, a solver, or a learning algorithm.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_CASE = ROOT / "case_deterministic.json"
OUT = ROOT / "adapted_cases"

def scenario_rows():
    rows = []
    number = 1
    for orders in (6, 9, 12, 15, 18):
        for factory_count in (2, 3):
            for profile in ("A", "B"):
                rows.append((f"BP{number:02d}", orders, factory_count, profile))
                number += 1
    return rows


def source_configuration(case, config_id):
    configs = {x["configuration_id"]: x for x in case["configurations"]}
    rows = [x for x in case["execution_modes"] if x["configuration_id"] == config_id]
    if config_id not in configs or len(rows) != 11 * (configs[config_id]["human_count"] + configs[config_id]["robot_count"] + configs[config_id]["human_count"] * configs[config_id]["robot_count"]):
        raise ValueError(f"source configuration is incomplete: {config_id}")
    return configs[config_id], rows


def resource_profile(case, config_id):
    cfg, rows = source_configuration(case, config_id)
    workers = [x for x in case["resources"]["humans"] if x["id"] in cfg["human_ids"]]
    robots = [x for x in case["resources"]["robots"] if x["id"] in cfg["robot_ids"]]
    return cfg, rows, workers, robots


def _component_for_stage(stage_index):
    return {
        0: "Battery1", 1: "Battery1", 2: "Battery1",
        3: "Battery2", 4: "Battery2", 5: "Battery2",
        6: "Controller1", 7: "Controller1",
        8: "Controller2", 9: "Controller2",
        10: "Battery1|Battery2|Controller1|Controller2",
    }[stage_index]


def build_case(case, case_id, order_count, factory_count, profile):
    if profile == "A":
        source_configs = ["H3R3"] * factory_count
    elif factory_count == 2:
        source_configs = ["H5R1", "H1R5"]
    else:
        source_configs = ["H5R1", "H3R3", "H1R5"]

    factories, workers, robots, stations, collaboration_pairs = [], [], [], [], []
    source_caps = {"humans": {}, "robots": {}}
    factory_source_map = {}
    for fi, source_cfg in enumerate(source_configs, 1):
        fid = f"F{fi}"
        cfg, rows, source_workers, source_robots = resource_profile(case, source_cfg)
        factory_source_map[fid] = {"source_configuration": source_cfg, "time_table": cfg["time_table"]}
        hs = tuple(f"{fid}.H{i + 1}" for i in range(len(source_workers)))
        rs = tuple(f"{fid}.R{i + 1}" for i in range(len(source_robots)))
        ks = tuple(f"{fid}.K{i + 1}" for i in range(3))
        factories.append({"id": fid, "worker_ids": list(hs), "robot_ids": list(rs), "station_ids": list(ks)})
        for i, source in enumerate(source_workers):
            wid = hs[i]
            workers.append({"id": wid, "factory_id": fid, "capability_tags": [], "eligible_station_ids": list(ks)})
            source_caps["humans"][wid] = {"source_id": source["id"], "source_capability": source["capability"], "source_configuration": source_cfg}
        for i, source in enumerate(source_robots):
            rid = rs[i]
            robots.append({"id": rid, "factory_id": fid, "capability_tags": [], "eligible_station_ids": list(ks)})
            source_caps["robots"][rid] = {"source_id": source["id"], "source_capability": source["capability"], "source_configuration": source_cfg}
        stations.extend({"id": k, "factory_id": fid, "capability_tags": ["assembly_station"], "capacity": 1} for k in ks)
        available_hr = {(x["worker_id"], x["robot_id"]) for x in rows if x["mode"] == "H&R" and x["status"] == "available"}
        for h, r in sorted(available_hr):
            collaboration_pairs.append((f"{fid}.H{h.removeprefix('human')}", f"{fid}.R{r.removeprefix('robot')}"))

    orders, tasks, stages, alternatives, object_ids = [], [], [], [], []
    source_rows_by_cfg = {}
    for source_cfg in set(source_configs):
        _, source_rows_by_cfg[source_cfg] = source_configuration(case, source_cfg)

    for oi in range(1, order_count + 1):
        oid = f"{case_id}.O{oi:02d}"
        tid = f"{oid}.T01"
        stage_ids = [f"{oid}.S{si + 1:02d}" for si in range(11)]
        orders.append({"id": oid, "task_ids": [tid], "release_time": 0})
        tasks.append({"id": tid, "order_id": oid, "stage_ids": stage_ids})
        component_groups = {name: f"{oid}.{name}" for name in ("Battery1", "Battery2", "Controller1", "Controller2")}
        object_ids.extend(component_groups.values())
        for si, sid in enumerate(stage_ids):
            template_preds = case["product_templates"][0]["stages"][si]["direct_predecessors"]
            preds = [stage_ids[p] for p in template_preds]
            component = _component_for_stage(si)
            groups = [component_groups[x] for x in component.split("|")]
            available_modes = set()
            for source_cfg in set(source_configs):
                for x in source_rows_by_cfg[source_cfg]:
                    if x["stage_id"] == si and x["status"] == "available":
                        available_modes.add({"H&R": "HR"}.get(x["mode"], x["mode"]))
            stages.append({
                "id": sid, "order_id": oid, "task_id": tid, "predecessors": preds,
                "allowed_modes": [m for m in ("H", "R", "HR") if m in available_modes],
                "object_ids": groups, "required_worker_tags": [], "required_robot_tags": [], "required_station_tags": [],
            })
            for fi, source_cfg in enumerate(source_configs, 1):
                fid = f"F{fi}"
                src_rows = source_rows_by_cfg[source_cfg]
                for x in src_rows:
                    if x["stage_id"] != si or x["status"] != "available":
                        continue
                    worker = None if x["worker_id"] is None else f"{fid}.H{x['worker_id'].removeprefix('human')}"
                    robot = None if x["robot_id"] is None else f"{fid}.R{x['robot_id'].removeprefix('robot')}"
                    mode = {"H&R": "HR"}.get(x["mode"], x["mode"])
                    for station_index in range(1, 4):
                        alternatives.append({
                            "id": f"{case_id}.Q{len(alternatives) + 1:06d}",
                            "stage_id": sid, "factory_id": fid, "station_id": f"{fid}.K{station_index}",
                            "mode": mode, "worker_id": worker, "robot_id": robot, "duration": x["duration"],
                        })

    total_bound = sum(max(x["duration"] for x in alternatives if x["stage_id"] == s["id"]) for s in stages)
    generation_config = {
        "adapter_version": "flexhrca-distributed-battery-pack-v1",
        "source_case": "Battery pack",
        "source_extraction": "case_deterministic.json",
        "source_extraction_sha256": hashlib.sha256(SOURCE_CASE.read_bytes()).hexdigest(),
        "source_stage_mapping": {f"S{i+1:02d}": {"source_stage_id": s["stage_id"], "operation_code": s["operation_code"], "source_component": s["component_code"]} for i, s in enumerate(case["product_templates"][0]["stages"])},
        "alternative_mapping_rule": "Alternative stage suffix Sxx maps through source_stage_mapping; Fh.Hn/Fh.Rm map to humann/robotm in the factory source matrix; K1/K2/K3 duplicate exactly the same feasible source row and mean duration",
        "source_configuration_by_factory": factory_source_map,
        "deterministic_time_rule": "source SVTNN.mean; 9999 omitted",
        "order_count": order_count, "stage_count": len(stages), "factory_count": factory_count,
        "resource_profile": profile, "orders_release_time": 0,
        "adaptation_assumptions": {
            "three_stations_per_factory_capacity_one": True,
            "resources_reachable_to_all_local_stations": True,
            "same_source_duration_on_each_local_station": True,
            "object_mutex_groups": "Battery1/Battery2/Controller1/Controller2 per order; final O51 references all four",
            "whole_order_single_factory": True,
            "no_cross_order_object_sharing": True,
            "no_publication_of_physical_time_unit": True,
        },
        "source_resource_capabilities": source_caps,
    }
    return {
        "id": case_id, "factories": factories, "workers": workers, "robots": robots, "stations": stations,
        "orders": orders, "tasks": tasks, "stages": stages, "alternatives": alternatives,
        "object_ids": object_ids, "collaboration_pairs": [list(x) for x in collaboration_pairs],
        "time_upper_bound": total_bound, "time_unit": "source_unit", "schema_version": "1.0",
        "generation_config": generation_config,
    }


def main():
    case = json.loads(SOURCE_CASE.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for case_id, orders, factories, profile in scenario_rows():
        result = build_case(case, case_id, orders, factories, profile)
        path = OUT / f"{case_id}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
        manifest.append({
            "case_id": case_id, "orders": orders, "stages": len(result["stages"]), "factories": factories,
            "profile": profile, "source_configurations": ";".join(v["source_configuration"] for v in result["generation_config"]["source_configuration_by_factory"].values()),
            "workers": len(result["workers"]), "robots": len(result["robots"]), "stations": len(result["stations"]),
            "alternatives": len(result["alternatives"]), "time_upper_bound": result["time_upper_bound"],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    with (ROOT / "adapted_cases_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)
    print(f"generated {len(manifest)} adapted cases")


if __name__ == "__main__":
    main()
