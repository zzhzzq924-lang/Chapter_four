"""Separate RP4 checkpoint semantics; no historical checkpoint overwrite."""
import json
from pathlib import Path
import torch
from .cross_warmstart import VERSION,FEATURES,RISK_FEATURES,COORD_FEATURES,PACKED_DIM,WarmPolicy
from .variable import ENTITY_FEATURES,CONTEXT_FEATURES
from .env import StationEnv
from .quality_io import write_json


def parameters(hidden=32):return dict(feature_version=VERSION,hidden_dim=hidden,device='cpu')


def structure(hidden):
    return dict(architecture='rp5-original-mlp-zero-expand-v1',feature_version=VERSION,
                features=list(FEATURES),risk_features=list(RISK_FEATURES),coord_features=list(COORD_FEATURES),
                entity_features=list(ENTITY_FEATURES),context_features=list(CONTEXT_FEATURES),
                packed_dim=PACKED_DIM,hidden_dim=hidden,protocol=StationEnv.protocol,
                action_mapping='PASS=0; station-local alternatives sorted by stable ID')


def mapping(env):
    if env.feature_version!=VERSION:raise ValueError('Cross environment version mismatch')
    for k in env.station_ids:
        expected=tuple(sorted((q for q in env.instance.alternatives if q.station_id==k),key=lambda q:q.id))
        if env.candidates[k]!=expected:raise ValueError('Cross candidate mapping mismatch')
    return {k:[q.id for q in env.candidates[k]] for k in env.station_ids}


def save_policy(path,policy,params,digests):
    write_json(path,dict(format=VERSION,structure=structure(params['hidden_dim']),model_paras=params,
                         training_digests=list(digests),state_dict={k:v.detach().cpu().tolist() for k,v in policy.state_dict().items()}))


def load_policy(path,env):
    data=json.loads(Path(path).read_text(encoding='utf-8'));mapping(env);params=data['model_paras']
    if data.get('format')!=VERSION or data.get('structure')!=structure(params['hidden_dim']) or params!=parameters(params['hidden_dim']):
        raise ValueError('Cross checkpoint structure mismatch')
    with torch.random.fork_rng(devices=[]):policy=WarmPolicy(params)
    policy.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in data['state_dict'].items()},strict=True)
    if not all(torch.isfinite(p).all() for p in policy.parameters()):raise ValueError('Nonfinite cross checkpoint')
    policy.eval();return policy
