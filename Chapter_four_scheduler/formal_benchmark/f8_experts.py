"""F8 upper expert-trajectory diversification without touching F7 archives."""
from collections import defaultdict
import hashlib
import json


def teacher_action(candidates):
    """Choose ECF's documented lexicographic teacher action.

    Each candidate is ``(system_cmax, factory_cmax, factory_id, action)``.
    """
    if not candidates:
        raise ValueError("teacher requires at least one legal factory")
    return min(candidates, key=lambda row: (row[0], row[1], str(row[2])))[-1]


def suffix_target(final_cmax, prefix_before, scale):
    if scale <= 0 or final_cmax < 0 or prefix_before < 0:
        raise ValueError("invalid Cmax/scale")
    return -(float(final_cmax) - float(prefix_before)) / float(scale)


def trajectory_key(row):
    """Key used for exact state deduplication, excluding nominal trajectory ID."""
    return (row["parent"], tuple(tuple(x) for x in row.get("assigned_orders", ())),
            row["current_order"], tuple(row["mask"]), row.get("feature_version"),
            row.get("lower_sha"))


def deduplicate_states(rows):
    """Deduplicate equal states and fail on contradictory teacher/postfix data."""
    unique = {}
    duplicates = 0
    for row in rows:
        key = trajectory_key(row)
        if key in unique:
            duplicates += 1
            old = unique[key]
            if old.get("teacher_action") != row.get("teacher_action") or old.get("target") != row.get("target"):
                raise ValueError("Contradictory teacher action or suffix target for identical state")
            continue
        unique[key] = row
    return list(unique.values()), duplicates


def generate_expert_trajectories(parents, rollout):
    """Generate four trajectories per parent through a caller-supplied rollout.

    ``rollout(parent, branch_index)`` must return a dict with ``steps`` and
    ``final_cmax``.  Branch zero is ECF; branches 1--3 are fixed-seed legal
    prefixes followed by ECF.  This interface makes it impossible for the
    module to read future test results or a solver table.
    """
    result = []
    for parent in parents:
        for branch in range(4):
            row = rollout(parent, branch)
            if not isinstance(row, dict) or "steps" not in row or "final_cmax" not in row:
                raise ValueError("rollout must return steps and final_cmax")
            steps = []
            for step in row["steps"]:
                step = dict(step)
                if not step.get("legal", True):
                    raise ValueError("expert rollout contains an illegal transition")
                step["parent"] = parent["id"]
                step["trajectory"] = branch
                if step.get("after_ecf", branch == 0):
                    if "teacher_candidates" not in step:
                        raise ValueError("ECF-labeled state lacks teacher candidates")
                    step["teacher_action"] = teacher_action(step["teacher_candidates"])
                    step["target"] = suffix_target(row["final_cmax"], step.get("prefix_before", 0), row["scale"])
                steps.append(step)
            result.append(dict(parent=parent["id"], trajectory=branch,
                               steps=steps, final_cmax=row["final_cmax"], scale=row["scale"]))
    return result


def expert_manifest(trajectories, unique_rows, duplicates=0):
    return dict(parents=len({r["parent"] for r in trajectories}),
                trajectories=len(trajectories), expected_trajectories=240,
                raw_decisions=sum(len(r["steps"]) for r in trajectories),
                unique_decisions=len(unique_rows), duplicate_decisions=duplicates,
                lower_sha_values=sorted({r.get("lower_sha") for r in unique_rows if r.get("lower_sha")}))


def expert_digest(rows):
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
