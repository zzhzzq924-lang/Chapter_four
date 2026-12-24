"""Static extraction of the battery-pack HRC case from FlexHRCA.

The source modules are parsed with :mod:`ast`; they are never imported.  This
is deliberate because the original experiment files contain top-level GA
loops, absolute output paths, and plotting code.
"""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any


SOURCE = Path(r"D:\河海研究生\大论文\第四章\代码\FlexHRCA-main")
OUT = Path(__file__).resolve().parent
TIME_SOURCE = SOURCE / "HnRnTest" / "Time.py"
TIME_DATA_SOURCE = SOURCE / "opTimeData" / "time_data.py"
GA_SOURCES = {f"H{i}": SOURCE / "HnRnTest" / f"GA_H{i}.py" for i in range(1, 6)}


def _source_line(path: Path, line: int) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[line - 1].strip() if 0 < line <= len(lines) else ""


def _literal_or_none(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def parse_time_data() -> dict[str, dict[str, Any]]:
    tree = ast.parse(TIME_DATA_SOURCE.read_text(encoding="utf-8"), str(TIME_DATA_SOURCE))
    result: dict[str, dict[str, Any]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name) or not target.id.startswith("time_"):
                continue
            value = node.value
            if isinstance(value, ast.Constant) and value.value == 9999:
                result[target.id] = {"status": "unavailable", "raw": 9999, "line": node.lineno}
            elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "SVTNN":
                args = [_literal_or_none(a) for a in value.args]
                result[target.id] = {
                    "status": "available",
                    "type": "SVTNN",
                    "parameters": {
                        "l_std": args[0] if len(args) > 0 else None,
                        "mean": args[1] if len(args) > 1 else None,
                        "r_std": args[2] if len(args) > 2 else None,
                        "min": args[3] if len(args) > 3 else None,
                    },
                    "raw_expression": ast.unparse(value),
                    "line": node.lineno,
                }
    return result


def _eval_time_cell(node: ast.AST, time_data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if isinstance(node, ast.Constant) and node.value == 9999:
        return {"status": "unavailable", "raw_value": 9999, "deterministic_time": None}
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "TimeData":
        key = time_data.get(node.attr)
        if key is None:
            return {"status": "unresolved", "raw_expression": ast.unparse(node), "deterministic_time": None}
        item = dict(key)
        if item.get("status") == "available":
            item["deterministic_time"] = item["parameters"].get("mean")
        else:
            item["deterministic_time"] = None
        return item
    return {"status": "unresolved", "raw_expression": ast.unparse(node), "deterministic_time": None}


def parse_time_tables(time_data: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    tree = ast.parse(TIME_SOURCE.read_text(encoding="utf-8"), str(TIME_SOURCE))
    result: dict[str, dict[str, Any]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        names = [t.attr for t in node.targets if isinstance(t, ast.Attribute) and t.attr.startswith("Time_H")]
        if not names or not isinstance(node.value, ast.List):
            continue
        name = names[0]
        rows = []
        for row in node.value.elts:
            if not isinstance(row, ast.List):
                rows.append([])
                continue
            rows.append([_eval_time_cell(cell, time_data) for cell in row.elts])
        result[name] = {"rows": rows, "line": node.lineno, "source": str(TIME_SOURCE)}
    return result


def parse_product_schema() -> tuple[dict[int, int], list[list[int]], int, int]:
    tree = ast.parse((GA_SOURCES["H3"]).read_text(encoding="utf-8"), str(GA_SOURCES["H3"]))
    n_job_op: dict[int, int] | None = None
    after: list[list[int]] | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "n_job_op" for t in node.targets):
            n_job_op = _literal_or_none(node.value)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "after_require" for t in node.targets):
            after = _literal_or_none(node.value)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "after_require":
                pass
    # The last operation is appended by after_require.append(list(range(10))).
    if after is None:
        after = [[], [0], [0], [], [3], [3], [], [6], [], [8]]
    after = [list(x) for x in after]
    if len(after) == 10:
        after.append(list(range(10)))
    if n_job_op is None:
        n_job_op = {0: 3, 1: 3, 2: 2, 3: 2, 4: 1}
    return n_job_op, after, len(after), sum(n_job_op.values())


def parse_resource_config(ga_path: Path) -> dict[str, Any]:
    text = ga_path.read_text(encoding="utf-8")
    tree = ast.parse(text, str(ga_path))
    humans: list[dict[str, Any]] = []
    robots: list[dict[str, Any]] = []
    time_list_name = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            if target.id.startswith("human") and isinstance(node.value, ast.Call):
                if isinstance(node.value.func, ast.Name) and node.value.func.id == "Human":
                    args = [_literal_or_none(a) for a in node.value.args]
                    kw = {k.arg: _literal_or_none(k.value) for k in node.value.keywords}
                    humans.append({"id": args[0], "capability": kw.get("capability"), "source_line": node.lineno})
            if target.id.startswith("robot") and isinstance(node.value, ast.Call):
                if isinstance(node.value.func, ast.Name) and node.value.func.id == "Robot":
                    args = [_literal_or_none(a) for a in node.value.args]
                    kw = {k.arg: _literal_or_none(k.value) for k in node.value.keywords}
                    robots.append({"id": args[0], "capability": kw.get("capability"), "source_line": node.lineno})
            if target.id == "Time_list":
                time_list_name = [ast.unparse(e) for e in getattr(node.value, "elts", [])]
    # set_operator_product_Time gives the actual human subset for this experiment.
    actual_humans = len(re.search(r"set_operator_product_Time\(\[(.*?)\],", text, re.S).group(1).split(",")) if False else None
    human_count = int(ga_path.stem.split("_")[-1].replace("H", ""))
    return {
        "human_count": human_count,
        "humans": humans[:human_count],
        "robots": robots,
        "time_tables": time_list_name or [],
        "source": str(ga_path),
    }


def operation_rows(after: list[list[int]]) -> list[dict[str, Any]]:
    operation_codes = ["O11", "O12", "O13", "O21", "O22", "O23", "O31", "O32", "O41", "O42", "O51"]
    labels = {
        0: ("Battery1", "Pick and place battery"),
        1: ("Battery1", "Tighten 4 screws of side"),
        2: ("Battery1", "Tighten 4 screws of side"),
        3: ("Battery2", "Pick and place battery"),
        4: ("Battery2", "Tighten 4 screws of side"),
        5: ("Battery2", "Tighten 4 screws of side"),
        6: ("Controller1", "Pick, prepare and place controller"),
        7: ("Controller1", "Tighten 4 screws"),
        8: ("Controller2", "Pick, prepare and place controller"),
        9: ("Controller2", "Tighten 4 screws"),
        10: ("BatteryPack", "Install components and connect cables for controllers"),
    }
    rows = []
    for i, preds in enumerate(after):
        component, name = labels.get(i, ("Unknown", "Unresolved source label"))
        rows.append({
            "stage_id": i,
            "operation_code": operation_codes[i],
            "component_code": component,
            "raw_name": name,
            "name_status": "source_comment_or_code_label",
            "direct_predecessors": preds,
            "product_template": "battery_pack",
        })
    return rows


def main() -> None:
    time_data = parse_time_data()
    tables = parse_time_tables(time_data)
    n_job_op, after, n_stages, n_ops = parse_product_schema()
    operations = operation_rows(after)
    humans = []
    robots = []
    for path in GA_SOURCES.values():
        cfg = parse_resource_config(path)
        for h in cfg["humans"]:
            if h["id"] not in {x["id"] for x in humans}:
                humans.append({"id": h["id"], "capability": h["capability"], "source_file": str(path), "source_line": h["source_line"]})
        for r in cfg["robots"]:
            if r["id"] not in {x["id"] for x in robots}:
                robots.append({"id": r["id"], "capability": r["capability"], "source_file": str(path), "source_line": r["source_line"]})

    configurations = []
    execution = []
    for h in range(1, 6):
        for r in range(1, 6):
            cfg_id = f"H{h}R{r}"
            table_name = f"Time_{cfg_id}"
            table = tables[table_name]
            human_ids = [f"human{i}" for i in range(1, h + 1)]
            robot_ids = [f"robot{i}" for i in range(1, r + 1)]
            configurations.append({
                "configuration_id": cfg_id,
                "human_count": h,
                "robot_count": r,
                "human_ids": human_ids,
                "robot_ids": robot_ids,
                "product_template": "battery_pack",
                "product_instances_in_experiment": 3,
                "stage_count_per_product": n_stages,
                "operation_count_in_experiment": n_stages * 3,
                "experiment_outer_i_values": ([4, 5] if h == 1 else [3, 4, 5] if h == 2 else [6, 7, 8, 9, 10]),
                "time_table": table_name,
                "time_table_source_line": table["line"],
                "source_file": str(TIME_SOURCE),
            })
            # Columns are exactly the order documented in hrcStation.py:
            # H1..Hh, R1..Rr, then H1&R1, H1&R2, ..., Hh&Rr.
            modes = [*("H" for _ in range(h)), *("R" for _ in range(r))]
            mode_resources = [(human_ids[i], None) for i in range(h)] + [(None, robot_ids[i]) for i in range(r)]
            for hi in range(h):
                for ri in range(r):
                    modes.append("H&R")
                    mode_resources.append((human_ids[hi], robot_ids[ri]))
            for stage, row in enumerate(table["rows"]):
                for col, cell in enumerate(row):
                    mode = modes[col] if col < len(modes) else "UNRESOLVED"
                    worker, robot = mode_resources[col] if col < len(mode_resources) else (None, None)
                    execution.append({
                        "configuration_id": cfg_id,
                        "stage_id": stage,
                        "operation_code": operations[stage]["operation_code"],
                        "mode": mode,
                        "worker_id": worker,
                        "robot_id": robot,
                        "status": cell.get("status"),
                        "duration": cell.get("deterministic_time"),
                        "raw_time": cell,
                        "source_file": str(TIME_SOURCE),
                        "source_line": table["line"] + stage,
                    })

    case_original = {
        "schema_version": "flexhrca-battery-pack-static-extraction-v1",
        "source_project": str(SOURCE),
        "extraction_method": "AST static parsing; source modules were not imported or executed",
        "time_unit": "source unit; original project does not declare a physical unit",
        "product_templates": [{
            "product_template_id": "battery_pack",
            "raw_name": "Battery pack",
            "name_status": "source literal",
            "component_groups": ["Battery1", "Battery2", "Controller1", "Controller2"],
            "stage_count": n_stages,
            "operation_count": n_ops,
            "n_job_op": n_job_op,
            "stages": operations,
        }],
        "resources": {"humans": humans, "robots": robots},
        "configurations": configurations,
        "execution_modes": execution,
        "unavailable_marker": {"source_value": 9999, "meaning": "infeasible combination; never a duration", "stored_as": None},
        "uncertainty": {"type": "SVTNN", "parameter_source": "opTimeData/time_data.py", "deterministic_rule": "mean field, as used by GA_H*.transTime_SVTNN2static"},
        "unread_artifacts": [{"path": str(SOURCE / "HnRnTest" / "sample_data.pickle"), "status": "present_but_not_used", "reason": "TIME.py refers to an absolute Linux path /home/amtc/Desktop/optimal/HnRnTest/sample_data.pickle; this Windows checkout does not resolve that path; binary sampled outputs were not mixed with source parameters"}],
    }
    case_deterministic = json.loads(json.dumps(case_original))
    case_deterministic["schema_version"] = "flexhrca-battery-pack-deterministic-v1"
    case_deterministic["deterministic_conversion"] = {
        "rule": "available SVTNN duration = source object's mean; 9999 = unavailable/null",
        "source_function": "HnRnTest/GA_H1.py::transTime_SVTNN2static (same function in GA_H2..GA_H5)",
        "warning": "mean is retained as the original code's deterministic value; it is not reinterpreted as a statistical expectation or rounded",
    }
    for item in case_deterministic["execution_modes"]:
        raw = item["raw_time"]
        item["raw_time"] = {"status": raw.get("status"), "type": raw.get("type"), "parameters": raw.get("parameters"), "raw_expression": raw.get("raw_expression"), "deterministic_time": raw.get("deterministic_time")}

    (OUT / "case_original.json").write_text(json.dumps(case_original, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "case_deterministic.json").write_text(json.dumps(case_deterministic, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "operations.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["stage_id", "operation_code", "component_code", "raw_name", "name_status", "direct_predecessors", "product_template"])
        w.writeheader()
        for row in operations:
            row = dict(row); row["direct_predecessors"] = json.dumps(row["direct_predecessors"], ensure_ascii=False); w.writerow(row)
    with (OUT / "execution_modes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["configuration_id", "stage_id", "operation_code", "mode", "worker_id", "robot_id", "status", "duration", "raw_time", "source_file", "source_line"])
        w.writeheader()
        for row in execution:
            row = dict(row); row["raw_time"] = json.dumps(row["raw_time"], ensure_ascii=False, separators=(",", ":")); w.writerow(row)
    with (OUT / "configurations.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["configuration_id", "human_count", "robot_count", "human_ids", "robot_ids", "product_template", "product_instances_in_experiment", "stage_count_per_product", "operation_count_in_experiment", "experiment_outer_i_values", "time_table", "time_table_source_line", "source_file"])
        w.writeheader()
        for row in configurations:
            row = dict(row); row["human_ids"] = json.dumps(row["human_ids"]); row["robot_ids"] = json.dumps(row["robot_ids"]); row["experiment_outer_i_values"] = json.dumps(row["experiment_outer_i_values"]); w.writerow(row)
    mapping = [
        {"data_category": "product_and_topology", "source_file": str(GA_SOURCES["H3"]), "symbol_or_context": "n_job_op / after_require / Productt('Battery pack')", "line": 32, "evidence": "one template has 11 stages; three Productt instances are combined in the experiment"},
        {"data_category": "resource_definition", "source_file": str(GA_SOURCES["H3"]), "symbol_or_context": "human1..human5 / robot1..robot5", "line": 18, "evidence": "capability values in Human/Robot constructors"},
        {"data_category": "time_parameters", "source_file": str(TIME_DATA_SOURCE), "symbol_or_context": "TimeData.time_O*", "line": 10, "evidence": "SVTNN(l_std, mean, r_std, min) and 9999 markers"},
        {"data_category": "time_matrices", "source_file": str(TIME_SOURCE), "symbol_or_context": "TIME_TABLE_CLASS.Time_H1R1..Time_H5R5", "line": 20, "evidence": "explicit matrices; column order follows hrcStation.py"},
        {"data_category": "deterministic_conversion", "source_file": str(GA_SOURCES["H3"]), "symbol_or_context": "transTime_SVTNN2static", "line": 44, "evidence": "copies each non-9999 cell to cell.mean"},
        {"data_category": "mode_encoding", "source_file": str(SOURCE / "hrcStation.py"), "symbol_or_context": "Time_idx_to_hr_1xx / set_operator_product_Time", "line": 119, "evidence": "H columns, R columns, then H&R columns; 9999 is filtered as infeasible"},
    ]
    with (OUT / "source_mapping.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(mapping[0])); w.writeheader(); w.writerows(mapping)
    return


if __name__ == "__main__":
    main()
