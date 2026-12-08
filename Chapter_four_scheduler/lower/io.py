"""Digest-bound non-pickle model snapshots; inference needs only local Actor."""

import json
from pathlib import Path
import torch
from upper.io import write_json
from .env import LOCAL_FEATURES
from .policy import StationPolicy


def model_parameters(env, hidden_dim=32):
    return dict(local_dim=len(LOCAL_FEATURES), global_dim=len(env.global_observation()), hidden_dim=hidden_dim, device='cpu')


def schema(env):
    return dict(instance_digest=env.instance.digest, protocol=env.protocol, station_ids=list(env.station_ids),
                max_actions=env.max_actions, local_features=list(LOCAL_FEATURES),
                global_dim=len(env.global_observation()),
                candidate_ids={k: [q.id for q in env.candidates[k]] for k in env.station_ids})


def save_policy(path, policy, params, env):
    write_json(path, dict(format='l1-ctde-tensor-lists-v1', model_paras=params, schema=schema(env),
                         state_dict={k: v.detach().cpu().tolist() for k, v in policy.state_dict().items()}))


def load_policy(path, env):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data['format'] != 'l1-ctde-tensor-lists-v1' or data['schema'] != schema(env):
        raise ValueError('L1 checkpoint schema/instance/protocol mismatch')
    policy = StationPolicy(data['model_paras'])
    policy.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in data['state_dict'].items()}, strict=True)
    if not all(torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError('Nonfinite checkpoint')
    policy.eval()
    return policy
