"""Authorized F8 phase wiring.

This module is never called by the code-only test command.  It provides the
explicit-instance orchestration used after a later formal authorization.
"""
from pathlib import Path
import gzip, json
import numpy as np
import torch
from model import load_instance, FactoryAssignment
from allocation.coordinator import project_factory
from .f7_data import bank as f7_bank, allocation as f7_allocation
from .f7_runtime import initialize, load_agent, local_rollout, upper_rollout, FactoryCache
from .f8_critic_pretrain import collect_critic_trajectories, pretrain_critic
from .f8_experts import generate_real_experts
from .f8_train import train_lower_f8, pretrain_upper_f8, train_upper_f8
from .unified import sha256


def _load_lower_data(root):
    root = Path(root); manifest = json.loads((root / "data_manifest.json").read_text(encoding="utf8"))
    return [load_instance(root / "local_train" / row["path"]) for row in manifest["records"]]


def _validation_local():
    result = []
    for parent in f7_bank("validation").values():
        assignment = f7_allocation(parent)
        feasible = sorted({factory for _, factory in assignment.order_to_factory})
        for factory in feasible[:1]:
            local = project_factory(parent, assignment, factory)
            if local is not None:
                result.append(local)
    return result


def _lower_validator(instances):
    def validate(agent):
        values = []
        for instance in instances:
            values.append(local_rollout(agent, instance, training=False)["_env"].now)
        return float(np.mean(values))
    return validate


def _upper_validator(parents):
    def validate(agent, lower, lower_sha):
        values = []
        for parent in parents:
            result = upper_rollout(agent, lower, parent, lower_sha,
                                   cache=FactoryCache(lower, lower_sha))
            values.append(result["Cmax"])
        return float(np.mean(values))
    return validate


def run_critic_phase(output_dir, seed, data_root):
    output_dir = Path(output_dir); data = _load_lower_data(data_root)
    validation = _validation_local()
    agent, _ = initialize("lower", seed)
    train_trajectories = collect_critic_trajectories(agent, data, seed)
    val_trajectories = collect_critic_trajectories(agent, validation, seed + 900000)[:12]
    torch.save(dict(train=train_trajectories, validation=val_trajectories), output_dir / "trajectories.pt")
    audit = pretrain_critic(agent, train_trajectories, val_trajectories,
                            checkpoint_dir=output_dir, protocol_sha=sha256(Path(data_root) / "data_manifest.json"))
    audit["actor_sha"] = audit["actor_sha_after"]
    (output_dir / "complete.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    return audit


def run_lower_phase(output_dir, seed, data_root):
    output_dir = Path(output_dir); data = _load_lower_data(data_root)
    saved = torch.load(output_dir.parent / "critic" / "trajectories.pt", weights_only=False)
    validation = saved["validation"]
    result = train_lower_f8(seed, data, validation, output_dir=output_dir,
                            validation_fn=_lower_validator(_validation_local()),
                            protocol_sha=sha256(Path(data_root) / "data_manifest.json"))
    return result


def run_expert_phase(output_dir, seed, lower_path):
    output_dir = Path(output_dir); lower = load_agent(lower_path, "lower"); lower_sha = sha256(lower_path)
    parents = list(f7_bank("train").values())
    trajectories, rows, manifest = generate_real_experts(parents, lower, lower_sha, seed)
    with gzip.open(output_dir / "expert.json.gz", "wt", encoding="utf8") as stream:
        json.dump(trajectories, stream, ensure_ascii=False, separators=(",", ":"))
    (output_dir / "expert_rows.json").write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf8")
    (output_dir / "expert_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    return manifest


def run_upper_bc_phase(output_dir, seed, lower_path):
    lower = load_agent(lower_path, "lower"); lower_sha = sha256(lower_path)
    return pretrain_upper_f8(seed, list(f7_bank("train").values()), lower, lower_sha,
                             output_dir=output_dir,
                             validation_fn=_upper_validator(list(f7_bank("validation").values())))


def run_upper_rl_phase(output_dir, seed, lower_path):
    lower = load_agent(lower_path, "lower"); lower_sha = sha256(lower_path)
    return train_upper_f8(seed, list(f7_bank("train").values()), lower, lower_sha,
                          output_dir=output_dir,
                          validation_fn=_upper_validator(list(f7_bank("validation").values())))
