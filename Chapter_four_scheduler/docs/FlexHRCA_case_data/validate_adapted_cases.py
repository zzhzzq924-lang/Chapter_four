"""Static validation for BP01--BP20; no EventEnv or solver is imported."""
from __future__ import annotations

import csv
import hashlib
import json
import argparse
import sys
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ADAPTED = ROOT / "adapted_cases"


def topo_ok(stages):
    by_id = {s["id"]: s for s in stages}
    indegree = {s["id"]: 0 for s in stages}
    children = defaultdict(list)
    for s in stages:
        assert len(set(s["predecessors"])) == len(s["predecessors"])
        for p in s["predecessors"]:
            assert p in by_id and by_id[p]["order_id"] == s["order_id"]
            indegree[s["id"]] += 1; children[p].append(s["id"])
    queue = sorted(k for k, v in indegree.items() if v == 0)
    order = []
    while queue:
        node = queue.pop(0); order.append(node)
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0: queue.append(child); queue.sort()
    return len(order) == len(stages)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-root', type=Path, default=ROOT.parents[1], help='Existing Chapter_four_scheduler directory containing model/')
    args = parser.parse_args()
    if not (args.model_root / 'model' / 'instance.py').is_file():
        parser.error('Provide --model-root with the existing Chapter_four_scheduler static model path')
    sys.path.insert(0, str(args.model_root.resolve()))
    from model.instance import load_instance, validate_instance
    from build_adapted_cases import build_case, scenario_rows
    source = json.loads((ROOT / "case_deterministic.json").read_text(encoding="utf-8"))
    source_rows = {(x["configuration_id"], x["stage_id"], x["mode"], x["worker_id"], x["robot_id"]): x
                   for x in source["execution_modes"] if x["status"] == "available"}
    source_cfg = {x["configuration_id"]: x for x in source["configurations"]}
    expected = []
    for oi, orders in enumerate((6, 9, 12, 15, 18)):
        for fc in (2, 3):
            for profile in ("A", "B"):
                expected.append((f"BP{oi * 4 + (fc - 2) * 2 + (0 if profile == 'A' else 1) + 1:02d}", orders, fc, profile))
    files = sorted(ADAPTED.glob("BP*.json"))
    assert [p.stem for p in files] == [x[0] for x in expected]
    manifest = list(csv.DictReader((ROOT / "adapted_cases_manifest.csv").open(encoding="utf-8-sig", newline="")))
    assert [x["case_id"] for x in manifest] == [x[0] for x in expected]
    all_cases = {}
    for path, (case_id, order_count, factory_count, profile) in zip(files, expected):
        data = json.loads(path.read_text(encoding="utf-8")); all_cases[case_id] = data
        instance = load_instance(path)
        validate_instance(instance).raise_if_invalid()
        regenerated = build_case(source, case_id, order_count, factory_count, profile)
        assert data == regenerated
        assert path.read_bytes() == (json.dumps(regenerated, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')
        expected_profiles = ['H3R3'] * factory_count if profile == 'A' else ['H5R1', 'H1R5'] if factory_count == 2 else ['H5R1', 'H3R3', 'H1R5']
        assert [data['generation_config']['source_configuration_by_factory'][f'F{i+1}']['source_configuration'] for i in range(factory_count)] == expected_profiles
        assert data["id"] == case_id and len(data["orders"]) == order_count
        assert len(data["stages"]) == order_count * 11
        assert len(data["factories"]) == factory_count
        assert len(data["stations"]) == factory_count * 3
        assert all(s["capacity"] == 1 for s in data["stations"])
        assert data["generation_config"]["resource_profile"] == profile
        assert len(set(x["id"] for x in data["factories"] + data["workers"] + data["robots"] + data["stations"] + data["orders"] + data["tasks"] + data["stages"] + data["alternatives"] + [{"id": x} for x in data["object_ids"]])) == sum(len(data[k]) for k in ("factories", "workers", "robots", "stations", "orders", "tasks", "stages", "alternatives", "object_ids"))
        assert topo_ok(data["stages"])
        factories = {x["id"]: x for x in data["factories"]}
        workers = {x["id"]: x for x in data["workers"]}; robots = {x["id"]: x for x in data["robots"]}
        stations = {x["id"]: x for x in data["stations"]}; stages = {x["id"]: x for x in data["stages"]}
        assert len(data["collaboration_pairs"]) == len(set(tuple(x) for x in data["collaboration_pairs"]))
        for h, r in data["collaboration_pairs"]:
            assert h in workers and r in robots and workers[h]["factory_id"] == robots[r]["factory_id"]
        for f in data["factories"]:
            cfg = source_cfg[data['generation_config']['source_configuration_by_factory'][f['id']]['source_configuration']]
            assert len(f['worker_ids']) == cfg['human_count'] and len(f['robot_ids']) == cfg['robot_count']
            assert set(f["worker_ids"]) == {x["id"] for x in data["workers"] if x["factory_id"] == f["id"]}
            assert set(f["robot_ids"]) == {x["id"] for x in data["robots"] if x["factory_id"] == f["id"]}
            assert set(f["station_ids"]) == {x["id"] for x in data["stations"] if x["factory_id"] == f["id"]}
        for o in data["orders"]:
            ss = [s for s in data["stages"] if s["order_id"] == o["id"]]
            assert len(ss) == 11 and o["release_time"] == 0
            assert set(o["task_ids"]) == {t["id"] for t in data["tasks"] if t["order_id"] == o["id"]}
            groups = {g for s in ss for g in s["object_ids"]}
            assert len(groups) == 4 and all(g.startswith(o["id"] + ".") for g in groups)
            final = [s for s in ss if s["id"].endswith(".S11")][0]
            assert len(final["object_ids"]) == 4
            for si, s in enumerate(ss):
                assert s['predecessors'] == [f"{o['id']}.S{p+1:02d}" for p in source['product_templates'][0]['stages'][si]['direct_predecessors']]
                component = ('Battery1' if si < 3 else 'Battery2' if si < 6 else 'Controller1' if si < 8 else 'Controller2' if si < 10 else None)
                assert set(s['object_ids']) == ({f"{o['id']}.{component}"} if component else groups)
                assert s['allowed_modes'] == (['H'] if si in (0,3,6,8) else ['HR'] if si == 10 else ['H','R'])
        for resource in list(workers.values()) + list(robots.values()):
            assert set(resource['eligible_station_ids']) == set(factories[resource['factory_id']]['station_ids'])
            assert resource['capability_tags'] == []
        expected_alts = Counter()
        actual_alts = Counter()
        for s in data['stages']:
            si = int(s['id'].split('.S')[-1])-1
            for fid in factories:
                cfg = data['generation_config']['source_configuration_by_factory'][fid]['source_configuration']
                for (c, index, mode, h, r), source_row in source_rows.items():
                    if c == cfg and index == si:
                        for k in factories[fid]['station_ids']:
                            expected_alts[(s['id'],fid,k,'HR' if mode=='H&R' else mode,None if h is None else fid+'.H'+h.removeprefix('human'),None if r is None else fid+'.R'+r.removeprefix('robot'),source_row['duration'])] += 1
        for q in data['alternatives']:
            actual_alts[tuple(q[k] for k in ('stage_id','factory_id','station_id','mode','worker_id','robot_id','duration'))] += 1
        assert actual_alts == expected_alts and all(v == 1 for v in actual_alts.values())
        assert data['time_upper_bound'] == sum(max(q['duration'] for q in data['alternatives'] if q['stage_id'] == s['id']) for s in data['stages'])
        for q in data["alternatives"]:
            s = stages[q["stage_id"]]; assert q["factory_id"] in factories and q["station_id"] in stations
            assert stations[q["station_id"]]["factory_id"] == q["factory_id"]
            assert q["duration"] > 0 and q["mode"] in ("H", "R", "HR") and q["mode"] in s["allowed_modes"]
            if q["worker_id"]: assert q["worker_id"] in workers and workers[q["worker_id"]]["factory_id"] == q["factory_id"]
            if q["robot_id"]: assert q["robot_id"] in robots and robots[q["robot_id"]]["factory_id"] == q["factory_id"]
            if q["mode"] == "H": assert q["worker_id"] and not q["robot_id"]
            elif q["mode"] == "R": assert q["robot_id"] and not q["worker_id"]
            else: assert q["worker_id"] and q["robot_id"] and [q["worker_id"], q["robot_id"]] in data["collaboration_pairs"]
            fi = q["factory_id"]; cfg = data["generation_config"]["source_configuration_by_factory"][fi]["source_configuration"]
            stage_index = int(s["id"].split(".S")[-1]) - 1
            sw = None if q["worker_id"] is None else "human" + q["worker_id"].split(".H")[-1]
            sr = None if q["robot_id"] is None else "robot" + q["robot_id"].split(".R")[-1]
            smode = "H&R" if q["mode"] == "HR" else q["mode"]
            source_key = (cfg, stage_index, smode, sw, sr)
            assert source_key in source_rows and q["duration"] == source_rows[source_key]["duration"]
        # Every order has candidates in every factory (whole-order assignment remains legal).
        for o in data["orders"]:
            for fid in factories:
                assert all(any(q["stage_id"] == s["id"] and q["factory_id"] == fid for q in data["alternatives"])
                           for s in data["stages"] if s["order_id"] == o["id"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == next(x["sha256"] for x in manifest if x["case_id"] == case_id)
    # A/B has the same total resource and station counts for each factory-count row.
    for fc in (2, 3):
        groups = [x for x in all_cases.values() if len(x["factories"]) == fc]
        assert {(len(x["workers"]), len(x["robots"]), len(x["stations"])) for x in groups if x["generation_config"]["resource_profile"] == "A"} == {(len(x["workers"]), len(x["robots"]), len(x["stations"])) for x in groups if x["generation_config"]["resource_profile"] == "B"}
    checks = {
        'status': 'PASS', 'scope': 'static-only; no EventEnv or solver execution',
        'case_count': len(all_cases), 'orders_total': sum(len(x['orders']) for x in all_cases.values()),
        'stages_total': sum(len(x['stages']) for x in all_cases.values()),
        'alternatives_total': sum(len(x['alternatives']) for x in all_cases.values()),
        'existing_instance_validator_passed': len(all_cases),
        'complete_source_candidate_equality_passed': len(all_cases),
        'byte_reproducibility_passed': len(all_cases),
        'source_sha256': hashlib.sha256((ROOT/'case_deterministic.json').read_bytes()).hexdigest(),
        'static_model_files_sha256': {name: hashlib.sha256((args.model_root/'model'/name).read_bytes()).hexdigest() for name in ('instance.py','resources.py','alternatives.py','__init__.py')},
        'manifest_sha256': hashlib.sha256((ROOT/'adapted_cases_manifest.csv').read_bytes()).hexdigest(),
        'case_sha256': {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    (ROOT/'adapted_cases_validation.json').write_text(json.dumps(checks,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8',newline='\n')
    print("PASS: 20/20 existing Instance loads/validators; BP01-BP20 quotas, complete source-alternative equality, DAGs, HR pairs, object scopes, resources, SHA and byte reproducibility")


if __name__ == "__main__":
    main()
