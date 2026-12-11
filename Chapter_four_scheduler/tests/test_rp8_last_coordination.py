import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "P4_C04_F0_RP8"


def test_rp8_gate_is_recorded_and_fails_only_mean_threshold():
    gate = json.loads((OUT / "rp8_gate.json").read_text(encoding="utf-8"))
    assert gate["rows"] == 162
    assert gate["valid_rate"] == 1.0
    assert gate["seed_wins"] == 2
    assert gate["conditions"]["mean_reduction"] is False
    assert gate["passed"] is False


def test_rp8_all_paired_records_are_legal():
    completed = json.loads((OUT / "test" / "completed.json").read_text(encoding="utf-8"))
    assert completed["rows"] == 162
    assert completed["valid"] is True
