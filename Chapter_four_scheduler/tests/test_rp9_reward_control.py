import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "P4_C04_F0_RP9"


def test_telescoping_reward_identity_and_schedule_invariance():
    d = json.loads((OUT / "reward_telescoping_tests.json").read_text(encoding="utf-8"))
    assert d["passed"] is True
    assert len(d["rows"]) == 3
    assert all(r["schedules_equal"] and r["telescoping"] for r in d["rows"])


def test_rp9_complete_and_gate_requires_stop():
    completed = json.loads((OUT / "test" / "completed.json").read_text(encoding="utf-8"))
    gate = json.loads((OUT / "rp9_gate.json").read_text(encoding="utf-8"))
    assert completed["rows"] == 324
    assert completed["valid"] is True
    assert gate["valid_rate"] == 1.0
    assert gate["passed"] is False
    assert gate["seed_wins"] == 0
