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


def generate_real_expert_trajectory(instance, lower, lower_sha, *, branch=0, seed=0):
    """Run one real F7 upper environment with a legal diversified prefix.

    The lower policy is frozen by the caller.  Branches 1--3 choose a
    deterministic legal non-ECF action at the corresponding early ambiguous
    decision and use ECF afterward; branch zero is all ECF.
    """
    from formal_benchmark.f7_runtime import FactoryCache, make_upper_env
    from formal_benchmark.common import export_feedback
    from formal_benchmark.unified import check_result
    cache = FactoryCache(lower, lower_sha)
    env = make_upper_env(instance, cache)
    obs = env.observe(); steps = []; ambiguous_seen = 0
    while not env.terminated:
        legal_candidates = []
        for index, factory_id in enumerate(env.factory_ids):
            if not obs["mask"][index]:
                continue
            proposed = dict(env.assignments)
            proposed[env.orders[env.index].id] = factory_id
            feedback = env._trial_feedback(factory_id, proposed)
            legal_candidates.append((feedback.Cmax, feedback.factory_runs[factory_id]["Cmax"], factory_id, index))
        if not legal_candidates:
            raise RuntimeError("real expert state has no legal factory")
        teacher = teacher_action(legal_candidates)
        action = teacher
        after_ecf = branch == 0 or ambiguous_seen >= branch
        non_ecf = False
        if branch and ambiguous_seen < branch and len(legal_candidates) > 1:
            ordered = sorted(legal_candidates, key=lambda row: (row[3], str(row[2])))
            alternatives = [row for row in ordered if row[3] != action]
            if alternatives:
                action = alternatives[(seed + ambiguous_seen) % len(alternatives)][-1]
                non_ecf = True; ambiguous_seen += 1
        prefix_before = max((value["Cmax"] for value in env.partial.values()), default=0)
        steps.append(dict(parent=instance.id, current_order=env.orders[env.index].id,
                          assigned_orders=tuple(sorted(env.assignments.items())),
                          obs=obs["obs"].tolist(), mask=obs["mask"].tolist(),
                          teacher_candidates=legal_candidates, action=action,
                          random_prefix=non_ecf, after_ecf=after_ecf, teacher_choice=teacher,
                          prefix_before=prefix_before, lower_sha=lower_sha,
                          feature_version="f4-real-trial-feedback-v2"))
        obs, _, _, _ = env.step(action)
    result = export_feedback(env.feedback)
    check_result(instance, result)
    for row in steps:
        if row["after_ecf"]:
            row["teacher_action"] = teacher_action(row["teacher_candidates"])
            if row['random_prefix'] or row['action'] != row['teacher_action'] or not row['mask'][row['action']]:
                raise ValueError('Invalid ECF imitation label')
            row["target"] = suffix_target(result["Cmax"], row["prefix_before"], env.reward_scale)
    return dict(parent=instance.id, trajectory=branch, steps=steps,
                final_cmax=result["Cmax"], scale=env.reward_scale,
                lower_sha=lower_sha, random_prefix_decisions=ambiguous_seen,
                requested_prefix_decisions=branch, prefix_shortfall=max(0,branch-ambiguous_seen), result=result)


def generate_real_experts(parents, lower, lower_sha, seed, *, fixture=False):
    """Four real trajectories per parent, with validated ECF-only suffixes."""
    from .f7_runtime import tensor_hash
    if not fixture and len(parents)!=60:raise ValueError("Expected 60 training parents")
    before=tensor_hash(lower.policy)
    lower.policy.requires_grad_(False);lower.policy.eval()
    lower.policy_old.requires_grad_(False);lower.policy_old.eval()
    trajectories=[generate_real_expert_trajectory(parent,lower,lower_sha,branch=branch,seed=seed+index)
                  for index,parent in enumerate(parents) for branch in range(4)]
    rows=[]
    for trajectory in trajectories:
        steps=trajectory["steps"]
        for i,step in enumerate(steps):
            if step["after_ecf"]:
                if any(not x["after_ecf"] or x["random_prefix"] or x["action"]!=x["teacher_action"]
                       for x in steps[i:]):
                    raise ValueError("ECF label has a non-ECF suffix")
                rows.append(step)
    unique,duplicates=deduplicate_states(rows)
    effective=sum(sum(row["mask"])>1 for row in unique)
    if not fixture and effective<=364:
        raise ValueError("Diversified experts did not increase effective states over F7")
    if tensor_hash(lower.policy)!=before:raise ValueError("Frozen lower changed")
    manifest=expert_manifest(trajectories,unique,duplicates)
    manifest.update(effective_decisions=effective,raw_ecf_decisions=len(rows),
                    prefix_shortfalls=sum(t["prefix_shortfall"] for t in trajectories),
                    lower_tensor_sha=before,expert_rows_digest=expert_digest(unique))
    return trajectories,unique,manifest
