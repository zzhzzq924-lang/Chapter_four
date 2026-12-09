"""H1 feedback-loop and frozen-lower invariants."""

import json
from pathlib import Path

import numpy as np

from evaluation.h1_train import MODEL_PARAS, probe_policy, rollout
from lower.quality_io import load_policy, sha256
from model import load_instance
from upper.io import seed_everything
from upper.policy import AllocationPolicy
from validation.consistency import check_schedule


ROOT = Path(__file__).resolve().parents[1]
INSTANCE = ROOT / "reports/P4_C03_U1/train/fixed_instance.json"
LOWER = ROOT / "reports/P4_C03_L2_RP1/quality/seed_20261251/final_policy.json"


def test_h1_rollout_uses_actual_lower_feedback_and_keeps_sha():
    seed_everything(20261271)
    instance = load_instance(INSTANCE)
    policy = AllocationPolicy(MODEL_PARAS)
    before = sha256(LOWER)
    feedback, record = rollout(instance, LOWER, policy, sample=False)
    assert feedback.Cmax == record["Cmax"] == max(r["end"] for r in record["schedule"]["records"])
    assert record["consistent"] and check_schedule(instance, feedback.schedule).valid
    assert sha256(LOWER) == before


def test_h1_probe_observes_both_legal_factory_actions():
    instance = load_instance(INSTANCE)
    policy = AllocationPolicy(MODEL_PARAS)
    probes = probe_policy(instance, LOWER, policy)
    assert set(probes) == {"O3", "O4_after_F1", "O4_after_F2"}
    for row in probes.values():
        assert np.isclose(sum(row["probabilities"]), 1.0)
        assert len(row["probabilities"]) == 2
        assert row["legal_factories"] == ["F1", "F2"]
