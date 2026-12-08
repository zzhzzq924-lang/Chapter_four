"""Safe text checkpoints and deterministic CPU setup for the U1 pilot."""

import json
from pathlib import Path
import random
import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def save_checkpoint(path, agent, model_paras, instance_digest, feature_names):
    write_json(path, dict(format='u1-tensor-lists-v1', model_paras=model_paras,
                         feature_names=list(feature_names), instance_digest=instance_digest,
                         torch_version=torch.__version__,
                         state_dict={k: v.detach().cpu().tolist() for k, v in agent.policy.state_dict().items()}))


def load_policy(path, expected_digest, expected_features):
    from .policy import AllocationPolicy
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if (data['format'] != 'u1-tensor-lists-v1' or data['instance_digest'] != expected_digest or
            data['feature_names'] != list(expected_features)):
        raise ValueError('Checkpoint/instance/features mismatch')
    policy = AllocationPolicy(data['model_paras'])
    policy.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in data['state_dict'].items()}, strict=True)
    policy.eval()
    return policy
