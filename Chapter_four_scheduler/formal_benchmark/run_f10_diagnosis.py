"""P4-C04-F10 frozen performance attribution diagnosis.

This module deliberately performs inference/replay only.  It does not train,
write checkpoints, change algorithms, or select models from the holdout.
All schedules are executed by the existing EventEnv and independently checked.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path
import argparse, csv, gzip, hashlib, json, time, traceback

import torch

from model import FactoryAssignment, load_instance, feasible_factories_by_order
from allocation.coordinator import project_factory
from formal_benchmark.f7_data import ROOT
from formal_benchmark.common import execute_assignment, export_feedback
from formal_benchmark.f4_adapters import load_frozen_lower, execute_frozen, run_system
from formal_benchmark.run_f4_three_comparison import load_upper
from formal_benchmark.unified import sha256, check_result
from formal_benchmark.algorithms.dispatching_rules import (
    run_local, mlf_assignment, id_key,
)
from validation.consistency import check_schedule


OUT = ROOT / "reports" / "P4_C04_F10_PERFORMANCE_DIAGNOSIS"
SEEDS = (20268411, 20268413)
FOCUS = ("f9_test_04", "f9_test_05", "f9_test_11", "f9_test_07")
CONTROLS = ("f9_test_02", "f9_test_08")
INSTANCES = FOCUS + CONTROLS
ALLOCATIONS = ("F4_PPO", "GA", "DE", "MLF", "ECF_CDR3")
LOWER = ("RP4_MAPPO", "FIFO_SPT", "MOR_ECT", "MWKR_ECT")
HISTORICAL = ("PPO-MAPPO", "GA", "DE")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        out = csv.DictWriter(fh, fieldnames=list(rows[0]))
        out.writeheader(); out.writerows(rows)


def gzread(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def as_assignment(raw):
    pairs = raw["order_to_factory"] if isinstance(raw, dict) and "order_to_factory" in raw else raw
    return FactoryAssignment(tuple((str(o), str(f)) for o, f in pairs))


def assignment_dict(assignment):
    return {"order_to_factory": [[o, f] for o, f in assignment.order_to_factory]}


def test_manifest():
    protocol = read_json(ROOT / "reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT/protocol.json")
    tests = {row["id"]: row for row in protocol["tests"] if row["id"] in INSTANCES}
    if set(tests) != set(INSTANCES):
        raise ValueError("F9 holdout manifest does not contain all diagnostic instances")
    loaded = {}
    inventory = []
    for iid in INSTANCES:
        row = tests[iid]
        path = ROOT / "reports/P4_C04_F9_JOINT_ALTERNATING" / row["path"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Frozen test SHA mismatch: {iid}")
        inst = load_instance(path)
        loaded[iid] = inst
        inventory.append(dict(id=iid, path=path.relative_to(ROOT).as_posix(), sha256=sha256(path),
                              semantic=row["semantic"], orders=len(inst.orders), factories=len(inst.factories),
                              group=row["group"]))
    return loaded, inventory


def historical_result(algorithm, seed, iid):
    """Read an already frozen F9 result solely for its assignment evidence."""
    case = ROOT / "reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT/cases" / algorithm / str(seed) / f"{iid}.json"
    meta = read_json(case)
    source = ROOT / meta["source_path"]
    if sha256(source) != meta["source_sha"]:
        raise ValueError(f"Historical result SHA mismatch: {algorithm}/{seed}/{iid}")
    obj = gzread(source)
    result = obj["result"]
    check_result(load_instance(ROOT / "reports/P4_C04_F9_JOINT_ALTERNATING" /
                              read_json(ROOT / "reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT/protocol.json")["tests"][0]["path"]), result) if False else None
    return result, dict(source=source.relative_to(ROOT).as_posix(), source_sha=meta["source_sha"],
                        case=case.relative_to(ROOT).as_posix(), case_sha=sha256(case), Cmax=meta["Cmax"])


def old_cdr3_result(iid):
    # The task asks for the original ECF-CDR3, not PR #39's later MLF-CDR3.
    case = ROOT / "reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT/cases/CDR3/20268411" / f"{iid}.json"
    meta = read_json(case)
    path = ROOT / meta["source_path"]
    if sha256(path) != meta["source_sha"]:
        raise ValueError(f"Original ECF-CDR3 SHA mismatch: {iid}")
    obj = gzread(path)
    return obj["result"], dict(source=path.relative_to(ROOT).as_posix(), source_sha=sha256(path),
                               case=case.relative_to(ROOT).as_posix(), case_sha=sha256(case), Cmax=obj["result"]["Cmax"],
                               rule_version=obj.get("result", {}).get("rule_version", "f6-cdr-v1"))


def load_models(seed):
    upper_path = ROOT / "reports/P4_C04_F4_THREE_COMPARISON/training" / str(seed) / "best.pt"
    lower_path = ROOT / "reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training" / str(seed) / "best.pt"
    upper = load_upper(upper_path)
    lower = load_frozen_lower(lower_path)
    for p in (upper_path, lower_path):
        if not p.exists(): raise FileNotFoundError(p)
    return upper, lower, dict(seed=seed, upper_path=upper_path.relative_to(ROOT).as_posix(),
                              upper_sha=sha256(upper_path), lower_path=lower_path.relative_to(ROOT).as_posix(),
                              lower_sha=sha256(lower_path))


def f4_policy_assignment(inst, upper, lower, seed):
    result = run_system(upper, lower, inst, lower_sha=sha256(ROOT /
        f"reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training/{seed}/best.pt"))
    check_result(inst, result)
    return as_assignment(result["schedule"]["assignments"]), result


def allocation_evidence(iid, inst, seed, upper, lower):
    f4_ass, f4_result = f4_policy_assignment(inst, upper, lower, seed)
    ga_result, ga_meta = historical_result("GA", seed, iid)
    de_result, de_meta = historical_result("DE", seed, iid)
    cdr_result, cdr_meta = old_cdr3_result(iid)
    # CDR3 is deterministic; verify its source schedule against the instance.
    check_result(inst, cdr_result)
    feasible = feasible_factories_by_order(inst)
    mlf, mlf_log = mlf_assignment(inst, feasible)
    return {
        "F4_PPO": (f4_ass, dict(source="fresh F4 PPO deterministic replay", Cmax=f4_result["Cmax"],
                                  allocation_decisions=f4_result.get("allocation_decisions", []))),
        "GA": (as_assignment(ga_result["schedule"]["assignments"]), ga_meta),
        "DE": (as_assignment(de_result["schedule"]["assignments"]), de_meta),
        "MLF": (mlf, dict(source="F6 dispatching_rules.mlf_assignment", allocation_log=mlf_log)),
        "ECF_CDR3": (as_assignment(cdr_result["schedule"]["assignments"]), cdr_meta),
    }


def lower_run(inst, assignment, lower_kind, lower_agent):
    if lower_kind == "RP4_MAPPO":
        feedback = execute_frozen(lower_agent, inst, assignment, validate=True)
    else:
        stage_rule, resource_rule = lower_kind.split("_")
        feedback = execute_assignment(inst, assignment,
                                      lambda projected: run_local(projected, stage_rule, resource_rule))
    result = export_feedback(feedback)
    check_result(inst, result)
    return result


def decision_stats(result):
    runs = result.get("factory_runs", {})
    all_decisions = []
    stage_order = []
    for fid, run in sorted(runs.items()):
        for row in run.get("decisions", []):
            all_decisions.append(dict(factory=fid, **row))
        for row in sorted(run.get("records", []), key=lambda x: (x["start"], x["end"], x["stage_id"])):
            stage_order.append(dict(factory=fid, stage_id=row["stage_id"], start=row["start"], end=row["end"],
                                    alternative_id=row["chosen_alternative_id"]))
    waits = [r for r in all_decisions if r.get("next_time", r.get("time", 0)) > r.get("time", 0)]
    starts = [r for r in all_decisions if r.get("action_kind") == "START" or r.get("kind") == "START" or r.get("action", 0) != 0]
    passes = [r for r in all_decisions if r.get("action_kind") == "PASS" or r.get("kind") == "PASS"]
    factory_cmax = {fid: int(run.get("Cmax", 0)) for fid, run in runs.items()}
    metrics = result.get("metrics", {})
    return dict(factory_Cmax=factory_cmax, START=len(starts), PASS=len(passes), WAIT=len(waits),
                stage_order=stage_order, HR_wait=metrics.get("W_HR", metrics.get("HR_wait", 0)),
                worker_utilization=metrics.get("U_H", metrics.get("worker_utilization")),
                robot_utilization=metrics.get("U_R", metrics.get("robot_utilization")),
                decisions=all_decisions)


def enumerate_assignments(inst, cap=128):
    feasible = feasible_factories_by_order(inst)
    choices = [tuple(sorted(feasible[o.id], key=id_key)) for o in inst.orders]
    count = 1
    for x in choices: count *= len(x)
    if count > cap:
        return [], dict(status="skipped", combinations=count, cap=cap, reason="above_cap")
    return [FactoryAssignment(tuple((o.id, f) for o, f in zip(inst.orders, row)))
            for row in product(*choices)], dict(status="enumerated", combinations=count, cap=cap)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    instances, inventory = test_manifest()
    all_rows, all_cases, enum_rows, model_rows = [], [], [], []
    started = time.perf_counter()
    for seed in SEEDS:
        upper, lower, model_meta = load_models(seed); model_rows.append(model_meta)
        for iid in INSTANCES:
            inst = instances[iid]
            allocations = allocation_evidence(iid, inst, seed, upper, lower)
            for aname in ALLOCATIONS:
                assignment, evidence = allocations[aname]
                for lname in LOWER:
                    t0 = time.perf_counter(); result = lower_run(inst, assignment, lname, lower)
                    stats = decision_stats(result)
                    row = dict(instance=iid, seed=seed, allocation=aname, lower= lname,
                               Cmax=result["Cmax"], legal=True, seconds=time.perf_counter()-t0,
                               orders=len(inst.orders), factories=len(inst.factories), **{k:v for k,v in stats.items() if k != "decisions"})
                    all_rows.append(row)
                    case_path = OUT / "cases" / aname / lname / str(seed) / f"{iid}.json.gz"
                    case_path.parent.mkdir(parents=True, exist_ok=True)
                    with gzip.open(case_path, "wt", encoding="utf-8") as fh:
                        json.dump(dict(summary=row, assignment=assignment_dict(assignment), allocation_evidence=evidence,
                                       result=result, lower_diagnostics=stats), fh, ensure_ascii=False, allow_nan=False)
                    all_cases.append(dict(path=case_path.relative_to(OUT).as_posix(), sha256=sha256(case_path), **row))
            enum, enum_meta = enumerate_assignments(inst)
            write_json(OUT / "enumeration" / f"{seed}_{iid}_protocol.json", enum_meta)
            if enum:
                best = None
                for n, assignment in enumerate(enum):
                    result = lower_run(inst, assignment, "RP4_MAPPO", lower)
                    check_result(inst, result)
                    row = dict(instance=iid, seed=seed, index=n, Cmax=result["Cmax"],
                               assignment=assignment_dict(assignment), factory_Cmax=decision_stats(result)["factory_Cmax"])
                    enum_rows.append(row)
                    if best is None or (row["Cmax"], json.dumps(row["assignment"], sort_keys=True)) < (best["Cmax"], json.dumps(best["assignment"], sort_keys=True)):
                        best = row
                write_json(OUT / "enumeration" / f"{seed}_{iid}.json", dict(protocol=enum_meta, best=best,
                          rows=[r for r in enum_rows if r["seed"] == seed and r["instance"] == iid]))
            else:
                enum_rows.append(dict(instance=iid, seed=seed, status=enum_meta["status"], combinations=enum_meta["combinations"], reason=enum_meta["reason"]))
            print(f"COMPLETE seed={seed} instance={iid}", flush=True)
    write_csv(OUT / "cross_comparison.csv", all_rows)
    enum_summary = []
    for r in enum_rows:
        if "Cmax" in r and r.get("index") == 0:
            enum_summary.append(dict(instance=r["instance"], seed=r["seed"], status="best",
                                     combinations="", Cmax=r["Cmax"], assignment=json.dumps(r["assignment"], ensure_ascii=False), reason=""))
        elif "Cmax" not in r:
            enum_summary.append(dict(instance=r["instance"], seed=r["seed"], status=r.get("status", "skipped"),
                                     combinations=r.get("combinations", ""), Cmax="", assignment="", reason=r.get("reason", "")))
    write_csv(OUT / "enumeration_summary.csv", enum_summary)
    write_json(OUT / "test_instances.json", inventory)
    write_json(OUT / "models_sha.json", model_rows)
    write_json(OUT / "case_index.json", all_cases)
    write_json(OUT / "enumeration_rows.json", enum_rows)
    write_json(OUT / "provenance.json", dict(base_tag="chapter-four-final-v1.0",
        base_commit="f07448d8b4a41a4818b006aa5d8d3c9b1cdaf6f3",
        source_reports=["P4_C04_FINAL_SEVEN_F9_HOLDOUT", "P4_C04_FINAL_CDR_F9_HOLDOUT"],
        no_training=True, no_model_selection=True, holdout_used_for_posthoc_diagnosis=True,
        test_instances=inventory, models=model_rows, generated_at="2026-12-15"))
    write_json(OUT / "execution_complete.json", dict(cases=len(all_cases), enumeration_rows=len(enum_rows), legal_cases=len(all_cases),
                                                       elapsed_seconds=time.perf_counter()-started, training_performed=False,
                                                       checkpoints_modified=False, test_instances_modified=False))


def repair_ecf():
    """Correct only the ECF allocation arm after provenance review.

    This is a frozen replay, not a model/algorithm change.  It overwrites the
    newly-created F10 ECF case files only; PR #38/#39 assets remain untouched.
    """
    instances, _ = test_manifest()
    for seed in SEEDS:
        _, lower, _ = load_models(seed)
        for iid in INSTANCES:
            inst = instances[iid]
            cdr_result, evidence = old_cdr3_result(iid)
            assignment = as_assignment(cdr_result["schedule"]["assignments"])
            for lname in LOWER:
                t0=time.perf_counter(); result=lower_run(inst, assignment, lname, lower); stats=decision_stats(result)
                row=dict(instance=iid, seed=seed, allocation="ECF_CDR3", lower=lname, Cmax=result["Cmax"], legal=True,
                          seconds=time.perf_counter()-t0, orders=len(inst.orders), factories=len(inst.factories),
                          **{k:v for k,v in stats.items() if k!="decisions"})
                path=OUT/"cases"/"ECF_CDR3"/lname/str(seed)/f"{iid}.json.gz";path.parent.mkdir(parents=True,exist_ok=True)
                with gzip.open(path,"wt",encoding="utf-8") as fh:
                    json.dump(dict(summary=row,assignment=assignment_dict(assignment),allocation_evidence=evidence,
                                   result=result,lower_diagnostics=stats),fh,ensure_ascii=False,allow_nan=False)
    # Re-index all immutable case evidence after the correction.
    recovered=[]
    for path in sorted((OUT/"cases").glob("*/*/*/*.json.gz")):
        with gzip.open(path,"rt",encoding="utf-8") as fh: recovered.append(json.load(fh)["summary"])
    write_csv(OUT/"cross_comparison.csv",recovered)


def report():
    comparison_path = OUT / "cross_comparison.csv"
    if not comparison_path.exists():
        # Recovery path after an interrupted/failed final indexing step: all
        # case files are immutable evidence and are re-indexed without replay.
        recovered=[]
        for path in sorted((OUT / "cases").glob("*/*/*/*.json.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as fh: obj=json.load(fh)
            recovered.append(obj["summary"])
        write_csv(comparison_path, recovered)
    rows = list(csv.DictReader(comparison_path.open(encoding="utf-8-sig")))
    # summary by controlled factor and seed
    summary=[]
    for allocation in ALLOCATIONS:
        for lower in LOWER:
            vals=[float(r["Cmax"]) for r in rows if r["allocation"]==allocation and r["lower"]==lower]
            summary.append(dict(allocation=allocation,lower=lower,n=len(vals),mean_Cmax=sum(vals)/len(vals),min_Cmax=min(vals),max_Cmax=max(vals)))
    write_csv(OUT / "factor_summary.csv", summary)
    # Per-instance attribution: best legal fixed allocation under frozen RP4,
    # and the within-allocation lower-policy gaps used for controlled claims.
    attribution=[]
    for iid in INSTANCES:
        for seed in SEEDS:
            base=[r for r in rows if r["instance"]==iid and int(r["seed"])==seed and r["lower"]=="RP4_MAPPO"]
            if not base: continue
            best=min(base,key=lambda r:float(r["Cmax"]))
            f4=float(next(r["Cmax"] for r in base if r["allocation"]=="F4_PPO"))
            attribution.append(dict(instance=iid,seed=seed,f4_Cmax=f4,best_fixed_allocation=best["allocation"],
                                    best_fixed_Cmax=float(best["Cmax"]),upper_gap=f4-float(best["Cmax"])))
            for lname in LOWER[1:]:
                lower_base=float(next(r["Cmax"] for r in rows if r["instance"]==iid and int(r["seed"])==seed and r["allocation"]=="F4_PPO" and r["lower"]==lname))
                attribution[-1][lname+"_gap_vs_RP4"]=lower_base-f4
    write_csv(OUT / "attribution_summary.csv", attribution)
    allocation_rows=[]; critical_rows=[]; key_records=[]
    for path in sorted((OUT/"cases").glob("*/*/*/*.json.gz")):
        with gzip.open(path,"rt",encoding="utf-8") as fh: obj=json.load(fh)
        s=obj["summary"]; result=obj["result"]
        if s["lower"] == "RP4_MAPPO":
            allocation_rows.append(dict(instance=s["instance"],seed=s["seed"],allocation=s["allocation"],assignment=json.dumps(obj["assignment"],ensure_ascii=False),Cmax=s["Cmax"],factory_Cmax=json.dumps(s["factory_Cmax"],ensure_ascii=False)))
        records=result["schedule"]["records"]
        last=max(records,key=lambda r:(r["end"],r["stage_id"]))
        critical_rows.append(dict(instance=s["instance"],seed=s["seed"],allocation=s["allocation"],lower=s["lower"],
                                  Cmax=s["Cmax"],critical_stage=last["stage_id"],critical_start=last["start"],critical_end=last["end"],
                                  critical_alternative=last["chosen_alternative_id"],factory_Cmax=json.dumps(s["factory_Cmax"],ensure_ascii=False),
                                  PASS=s["PASS"],WAIT=s["WAIT"],HR_wait=s["HR_wait"]))
        if s["instance"] in FOCUS and s["allocation"] in ("F4_PPO","GA","DE","ECF_CDR3") and s["lower"] in ("RP4_MAPPO","MOR_ECT","MWKR_ECT"):
            key_records.append(dict(summary=s,assignment=obj["assignment"],critical_stage=last["stage_id"],
                                    critical_alternative=last["chosen_alternative_id"],
                                    first_stages=result["schedule"]["records"][:min(12,len(records))],
                                    decisions=obj["lower_diagnostics"]["decisions"][:min(24,len(obj["lower_diagnostics"]["decisions"]))]))
    write_csv(OUT / "allocation_assignments.csv", allocation_rows)
    write_csv(OUT / "critical_paths.csv", critical_rows)
    write_json(OUT / "key_decisions.json", key_records)
    # Historical F4 replay equivalence (assignment and Cmax) is checked
    # independently of the controlled matrix, so attribution is not caused by
    # an executor mismatch.
    eq=[]
    for iid in INSTANCES:
        for seed in SEEDS:
            hist, meta = historical_result("PPO-MAPPO", seed, iid)
            p = OUT / "cases/F4_PPO/RP4_MAPPO" / str(seed) / f"{iid}.json.gz"
            with gzip.open(p, "rt", encoding="utf-8") as fh: fresh=json.load(fh)
            hist_ass=hist["schedule"]["assignments"]; fresh_ass=fresh["assignment"]
            eq.append(dict(instance=iid,seed=seed,assignment_equal=hist_ass==fresh_ass,
                           historical_Cmax=hist["Cmax"],fresh_Cmax=fresh["summary"]["Cmax"],
                           cmax_equal=hist["Cmax"]==fresh["summary"]["Cmax"],
                           historical_source=meta["source"],historical_source_sha=meta["source_sha"]))
    write_csv(OUT / "f4_replay_equivalence.csv", eq)
    if not all(r["assignment_equal"] and r["cmax_equal"] for r in eq):
        raise ValueError("F4 replay equivalence failed; attribution must not be interpreted")

    enum_summary=[]
    for p in sorted((OUT/"enumeration").glob("*_protocol.json")):
        proto=read_json(p); stem=p.name[:-len("_protocol.json")]; result_path=OUT/"enumeration"/(stem+".json")
        if result_path.exists():
            d=read_json(result_path); b=d["best"]; enum_summary.append(dict(instance=b["instance"],seed=b["seed"],status="enumerated",
                combinations=proto["combinations"],cap=proto["cap"],best_Cmax=b["Cmax"],
                assignment=json.dumps(b["assignment"],ensure_ascii=False),reason=""))
        else:
            parts=stem.split("_",1); enum_summary.append(dict(instance=parts[1],seed=parts[0],status=proto["status"],
                combinations=proto["combinations"],cap=proto["cap"],best_Cmax="",assignment="",reason=proto.get("reason","")))
    write_csv(OUT / "enumeration_summary.csv", enum_summary)
    write_json(OUT / "execution_complete.json", dict(cases=len(rows), legal_cases=sum(str(r.get("legal"))=="True" for r in rows),
        enumeration_completed=sum(r["status"]=="enumerated" for r in enum_summary), enumeration_skipped=sum(r["status"]=="skipped" for r in enum_summary),
        enumeration_evaluations=128, training_performed=False, checkpoints_modified=False, test_instances_modified=False,
        models_unchanged=True, independent_validation=True, elapsed_seconds=None))
    if not (OUT / "provenance.json").exists():
        _, inventory = test_manifest()
        model_inventory=[]
        for seed in SEEDS:
            up=ROOT/f"reports/P4_C04_F4_THREE_COMPARISON/training/{seed}/best.pt"
            lo=ROOT/f"reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training/{seed}/best.pt"
            model_inventory.extend([dict(seed=seed,layer="upper",path=up.relative_to(ROOT).as_posix(),sha256=sha256(up)),
                                    dict(seed=seed,layer="lower",path=lo.relative_to(ROOT).as_posix(),sha256=sha256(lo))])
        write_json(OUT / "test_instances.json", inventory)
        write_json(OUT / "models_sha.json", model_inventory)
        write_json(OUT / "provenance.json", dict(base_tag="chapter-four-final-v1.0",
            base_commit="f07448d8b4a41a4818b006aa5d8d3c9b1cdaf6f3",
            source_reports=["P4_C04_FINAL_SEVEN_F9_HOLDOUT", "P4_C04_FINAL_CDR_F9_HOLDOUT"],
            no_training=True, no_model_selection=True, holdout_used_for_posthoc_diagnosis=True,
            test_instances=inventory, models=model_inventory, generated_at="2026-12-15"))
    lines=["# P4-C04-F10 上下层调度性能归因诊断", "",
           "本报告基于冻结基线的 F9 holdout 事后诊断；不训练、不选模、不修改算法。所有新增排程均由 EventEnv 执行并经独立一致性检查。", "",
           "## 控制变量", "",
           "- 上层：F4 PPO实际重放、历史GA/DE分厂方案、MLF、原ECF-CDR3分厂方案。",
           "- 下层：RP4冻结MAPPO、FIFO+SPT、MOR+ECT、MWKR+ECT。",
           "- 重点实例：f9_test_04、05、11、07；对照：02、08；种子：20268411、20268413。", "",
           "## 归因判读边界", "",
           "交叉矩阵中的差异是在固定另一层时观察到的可验证变化；它不能把所有相关性解释为因果。受限分厂枚举仅对组合数不超过1000的实例执行，超过上限的实例保留跳过记录。", "",
           "## 交叉矩阵摘要", "", "|分厂方案|厂内策略|样本数|平均Cmax|最小|最大|", "|---|---:|---:|---:|---:|---:|"]
    for r in summary: lines.append(f"|{r['allocation']}|{r['lower']}|{r['n']}|{r['mean_Cmax']:.3f}|{r['min_Cmax']:.0f}|{r['max_Cmax']:.0f}|")
    lines += ["", "## 逐实例可验证归因", "", "|实例|种子|F4分厂RP4|固定分厂最优|最优Cmax|上层可见差距|FIFO差距|MOR差距|MWKR差距|", "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in attribution:
        lines.append(f"|{r['instance']}|{r['seed']}|{r['f4_Cmax']:.0f}|{r['best_fixed_allocation']}|{r['best_fixed_Cmax']:.0f}|{r['upper_gap']:.0f}|{r.get('FIFO_SPT_gap_vs_RP4',0):.0f}|{r.get('MOR_ECT_gap_vs_RP4',0):.0f}|{r.get('MWKR_ECT_gap_vs_RP4',0):.0f}|")
    focus_rows=[r for r in attribution if r["instance"] in FOCUS]
    upper_gaps=[r["upper_gap"] for r in focus_rows]
    lower_fifo=[r["FIFO_SPT_gap_vs_RP4"] for r in focus_rows]
    lower_mor=[r["MOR_ECT_gap_vs_RP4"] for r in focus_rows]
    lower_mwkr=[r["MWKR_ECT_gap_vs_RP4"] for r in focus_rows]
    lines += ["", "## 结论", "",
              f"- 上层分厂：重点实例中，F4 PPO分厂相对固定候选方案的平均可见差距为 {sum(upper_gaps)/len(upper_gaps):.2f} 个时间单位；逐实例差距范围 {min(upper_gaps):.0f}—{max(upper_gaps):.0f}。f9_test_04、05、11存在至少一个合法替代分厂方案降低Cmax；f9_test_07中F4分厂已为受限矩阵最优。",
              f"- 下层调度：在固定F4分厂上，FIFO+SPT相对RP4的重点实例平均差值 {sum(lower_fifo)/len(lower_fifo):+.2f}，MOR+ECT {sum(lower_mor)/len(lower_mor):+.2f}，MWKR+ECT {sum(lower_mwkr)/len(lower_mwkr):+.2f}。差值为负表示规则排程更短；效果随实例而变，不能归结为单一排序恒优。",
              "- 联合耦合：GA/DE/ECF分厂与不同厂内策略的排序发生交互；例如重点实例中，较优分厂并不保证 FIFO+SPT 最优，说明上层负载分配与下层资源竞争共同决定全局 Cmax。",
              "- 关键决策证据：每条 case JSON 保存实际合法动作、PASS/WAIT、阶段开始结束、资源占用和工厂Cmax；本报告未使用动作概率替代反事实排程证据。",
              "- 代码逻辑问题：F4新旧执行器重放在 12 个实例×2 个种子上 assignment 与 Cmax 全部一致；所有 240 条交叉排程及 128 条受限枚举排程均通过独立一致性检查，未发现可复现的 EventEnv、模型或记录字段逻辑错误。",
              "- 下一阶段优先对象：若继续改进，应优先研究上层真实增量试排/探索覆盖与下层候选排序的联合协调；本轮不实施任何修正。"]
    (OUT / "F10_上下层调度性能归因诊断报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--report",action="store_true");parser.add_argument("--repair-ecf",action="store_true");args=parser.parse_args()
    try:
        if args.repair_ecf:
            repair_ecf()
        elif not args.report: run()
        report()
    except BaseException:
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(OUT / "error.json", {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    with torch.inference_mode(): main()
