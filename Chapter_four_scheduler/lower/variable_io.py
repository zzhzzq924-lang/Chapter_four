"""L2 structure/semantics-bound checkpoints, independent of instance identity."""

import hashlib
import json
from pathlib import Path
import torch
from .env import LOCAL_FEATURES, StationEnv
from .variable import VariablePolicy, FEATURE_VERSION, ENTITY_FEATURES, CONTEXT_FEATURES


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8',newline='\n')


def structure(hidden_dim=32):
    return dict(architecture='shared-MLP-masked-mean-max-v1',feature_version=FEATURE_VERSION,
                local_features=list(LOCAL_FEATURES),entity_features=list(ENTITY_FEATURES),
                context_features=list(CONTEXT_FEATURES),protocol=StationEnv.protocol,
                hidden_dim=hidden_dim,mode_order=['H','R','HR'],action_mapping='PASS=0; station-local alternatives sorted by stable ID',
                time_scale='max_release + sum_stage_max_duration; min1')


def validate_mapping(env):
    """Rebuild the mapping for THIS instance; never reuse a training slot table."""
    if getattr(env,'feature_version',None)!=FEATURE_VERSION or env.protocol!=StationEnv.protocol:
        raise ValueError('L2 feature/protocol mismatch')
    for k in env.station_ids:
        expected=tuple(sorted((q for q in env.instance.alternatives if q.station_id==k),key=lambda q:q.id))
        if env.candidates[k]!=expected:
            raise ValueError('L2 candidate mapping mismatch')
    return {k:[q.id for q in env.candidates[k]] for k in env.station_ids}


def parameters(hidden_dim=32):
    return dict(feature_version=FEATURE_VERSION,hidden_dim=hidden_dim,device='cpu')


def save_policy(path,policy,params,training_digests):
    write_json(path,dict(format='l2-variable-ctde-v1',model_paras=params,structure=structure(params['hidden_dim']),
                         training_digests=list(training_digests),
                         state_dict={k:v.detach().cpu().tolist() for k,v in policy.state_dict().items()}))


def load_policy(path,env):
    validate_mapping(env)
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    params=data['model_paras']
    if data.get('format')!='l2-variable-ctde-v1' or data.get('structure')!=structure(params['hidden_dim']) or params!=parameters(params['hidden_dim']):
        raise ValueError('L2 checkpoint structure/features mismatch')
    # Loading a frozen downstream model must not consume upper action RNG.
    with torch.random.fork_rng(devices=[]):
        policy=VariablePolicy(params)
    policy.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in data['state_dict'].items()},strict=True)
    if not all(torch.isfinite(p).all() for p in policy.parameters()):
        raise ValueError('Nonfinite L2 checkpoint')
    policy.eval()
    return policy


def checkpoint_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_format(path):
    return json.loads(Path(path).read_text(encoding='utf-8')).get('format')
