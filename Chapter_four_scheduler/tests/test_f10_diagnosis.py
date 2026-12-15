import csv, gzip, json
from pathlib import Path

from formal_benchmark.f7_data import ROOT

OUT = ROOT / "reports/P4_C04_F10_PERFORMANCE_DIAGNOSIS"


def test_f10_case_bank_is_complete_and_legal():
    rows = list(csv.DictReader((OUT / "cross_comparison.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 240
    assert all(r["legal"] == "True" for r in rows)
    assert len(list((OUT / "cases").glob("*/*/*/*.json.gz"))) == 240


def test_f10_executor_equivalence_and_enumeration_protocol():
    eq = list(csv.DictReader((OUT / "f4_replay_equivalence.csv").open(encoding="utf-8-sig")))
    assert len(eq) == 12
    assert all(r["assignment_equal"] == "True" and r["cmax_equal"] == "True" for r in eq)
    enum = list(csv.DictReader((OUT / "enumeration_summary.csv").open(encoding="utf-8-sig")))
    assert len(enum) == 12
    assert sum(r["status"] == "enumerated" for r in enum) == 2
    assert sum(r["status"] == "skipped" for r in enum) == 10


def test_f10_is_diagnostic_only():
    complete = json.loads((OUT / "execution_complete.json").read_text(encoding="utf-8"))
    assert complete["training_performed"] is False
    assert complete["checkpoints_modified"] is False
    assert complete["test_instances_modified"] is False
    assert complete["legal_cases"] == 240
