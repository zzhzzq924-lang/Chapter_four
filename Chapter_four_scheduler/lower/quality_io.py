"""Quality checkpoint schema; old L1/L2 checkpoints are intentionally separate."""

import hashlib
import json
from pathlib import Path
import torch
from .env import StationEnv, LOCAL_FEATURES
from .quality import (QualityPolicy, QUALITY_FEATURE_VERSION, QUALITY_LOCAL_FEATURES,
                      QUALITY_PACKED_DIM, E, C)
from .variable import ENTITY_FEATURES, CONTEXT_FEATURES


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def structure(hidden):
    return dict(architecture='quality-local-mlp-masked-entity-pool-v2', feature_version=QUALITY_FEATURE_VERSION,
                local_features=list(QUALITY_LOCAL_FEATURES), entity_features=list(ENTITY_FEATURES),
                context_features=list(CONTEXT_FEATURES), protocol=StationEnv.protocol,
                hidden_dim=hidden, packed_dim=QUALITY_PACKED_DIM, mode_order=['H', 'R', 'HR'],
                action_mapping='PASS=0; station-local alternatives sorted by stable ID')


def parameters(hidden=32):
    return dict(feature_version=QUALITY_FEATURE_VERSION, hidden_dim=hidden, device='cpu')


def mapping(env):
    if getattr(env, 'feature_version', None) != QUALITY_FEATURE_VERSION:
        raise ValueError('Quality environment feature mismatch')
    result = {}
    for k in env.station_ids:
        expected = tuple(sorted((q for q in env.instance.alternatives if q.station_id == k), key=lambda q: q.id))
        if env.candidates[k] != expected:
            raise ValueError('Quality candidate mapping mismatch')
        result[k] = [q.id for q in expected]
    return result


def save_policy(path, policy, params, training_digests):
    write_json(path, dict(format='l2-rp1-quality-v2', model_paras=params,
                          structure=structure(params['hidden_dim']), training_digests=list(training_digests),
                          state_dict={k: v.detach().cpu().tolist() for k, v in policy.state_dict().items()}))


def load_policy(path, env):
    data = json.loads(Path(path).read_text(encoding='utf-8')); mapping(env)
    params = data['model_paras']
    if data.get('format') != 'l2-rp1-quality-v2' or data.get('structure') != structure(params['hidden_dim']) or params != parameters(params['hidden_dim']):
        raise ValueError('Quality checkpoint structure mismatch')
    with torch.random.fork_rng(devices=[]):
        policy = QualityPolicy(params)
    policy.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in data['state_dict'].items()}, strict=True)
    if not all(torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError('Nonfinite quality checkpoint')
    policy.eval(); return policy


def checkpoint_format(path):
    return json.loads(Path(path).read_text(encoding='utf-8')).get('format')


def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
