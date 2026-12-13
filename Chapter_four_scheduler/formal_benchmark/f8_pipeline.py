"""Seed-isolated F8 phases with frozen inputs, verified receipts and no F7 writes."""
from pathlib import Path
import gzip,json
import numpy as np
import torch
from model import load_instance,FactoryAssignment
from upper.io import seed_everything
from .f7_data import ROOT,OUT as F7_OUT,source_lower,source_upper,EXPECTED_LOWER,write,config as f7_config
from .f7_runtime import initialize,load_agent,local_rollout,upper_rollout,FactoryCache,tensor_hash
from .common import execute_assignment
from .f8_config import SEEDS,quota_plan
from .f8_data import prepare_formal_training_data,verify_bank,frozen_f7_manifest
from .f8_critic_pretrain import collect_critic_trajectories,pretrain_critic,atomic_save,actor_hash
from .f8_experts import generate_real_experts,expert_digest
from .f8_train import train_lower_f8,pretrain_upper_f8,train_upper_f8
from .unified import sha256

def _receipt(path,protocol_sha,**expected):
    record=json.loads(Path(path).read_text(encoding="utf8"))
    if record.get("protocol_sha")!=protocol_sha or any(record.get(k)!=v for k,v in expected.items()):
        raise ValueError("Invalid stage receipt: "+str(path))
    return record

def freeze_protocol(root):
    root=Path(root);data=verify_bank(root/"data")
    sources={}
    for directory in ("formal_benchmark","upper","lower","engine","allocation","model","validation","evaluation"):
        for p in sorted((ROOT/directory).rglob("*.py")):
            sources[p.relative_to(ROOT).as_posix()]=sha256(p)
    frozen7=json.loads((F7_OUT/'protocol.json').read_text(encoding='utf8'))
    expected={(r['seed'],r['layer']):r['sha256'] for r in frozen7['models']}
    models=[]
    for seed in SEEDS:
        for layer,path in (("lower",source_lower(seed)),("upper",source_upper(seed))):
            digest=sha256(path)
            if digest!=expected[(seed,layer)] or (layer=='lower' and digest!=EXPECTED_LOWER[seed]):
                raise ValueError('Wrong historical Actor source')
            models.append(dict(seed=seed,layer=layer,path=path.relative_to(ROOT).as_posix(),sha256=digest))
    protocol=dict(version="f8-rp2-v2",seeds=list(SEEDS),quota=quota_plan(),
                  data_sha=sha256(root/"data/data_manifest.json"),
                  historical_inventory_sha=sha256(root/"data/isolation_audit.json"),
                  f7_manifest_sha=sha256(F7_OUT/"data_manifest.json"),f7_protocol_sha=sha256(F7_OUT/'protocol.json'),
                  config_sha=sha256(ROOT/"configs/f8_training_refinement.json"),
                  lower=dict(f7_config("lower"),lr=.0002),upper=f7_config("upper"),
                  critic=dict(epochs=10,batch=128,lr=.0003,rollouts_per_instance=2),
                  lower_physical_budget=18000,lower_update=200,lower_validation=1500,
                  upper_episodes=600,upper_update=12,upper_validation=60,bc_epochs=10,
                  models=models,sources=sources)
    protocol=json.loads(json.dumps(protocol))
    path=root/"protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf8"))!=protocol:raise ValueError("F8 protocol changed")
    else:write(path,protocol)
    return sha256(path)

def prepare_phase(root):
    root=Path(root)
    manifest=prepare_formal_training_data(root/"data")
    return dict(total=manifest["total"],protocol_sha=freeze_protocol(root),
                path=str(root/"data/data_manifest.json"))

def _training(root):
    root=Path(root);manifest=verify_bank(root/"data")
    return [load_instance(root/"data/local_train"/r["path"]) for r in manifest["records"]]

def _parent_bank(split):
    manifest=frozen_f7_manifest()
    return [load_instance(F7_OUT/r["path"]) for r in manifest["parents"] if r["split"]==split]

def _validation_local():
    manifest=frozen_f7_manifest()
    return [load_instance(F7_OUT/r["path"]) for r in manifest["validation_local"]]

def _lower_validator():
    manifest=frozen_f7_manifest()
    parents=_parent_bank("validation")
    assignments={}
    for parent in parents:
        rows=[r for r in manifest["validation_local"] if r["parent"]==parent.id]
        if not rows or any(r["assignment"]!=rows[0]["assignment"] for r in rows):
            raise ValueError("Missing frozen validation assignment")
        assignments[parent.id]=FactoryAssignment(tuple(tuple(x) for x in rows[0]["assignment"]))
    def validate(agent):
        return float(np.mean([execute_assignment(p,assignments[p.id],lambda local:local_rollout(agent,local)).Cmax
                              for p in parents]))
    return validate

def _upper_validator():
    parents=_parent_bank("validation")
    def validate(agent,lower,lower_sha):
        cache=FactoryCache(lower,lower_sha)
        return float(np.mean([upper_rollout(agent,lower,p,lower_sha,cache=cache)["Cmax"] for p in parents]))
    return validate

def _require_seed(seed):
    if seed not in SEEDS:raise ValueError("Unknown F8 seed")

def _critic_receipt(root,seed,protocol_sha):
    d=Path(root)/"critic"/str(seed)
    audit=_receipt(d/"complete.json",protocol_sha,seed=seed,epochs=10,selected_best_loaded=True)
    if sha256(d/"critic_best.pt")!=audit["best_sha"] or sha256(d/"trajectories.pt")!=audit["trajectory_sha"]:
        raise ValueError("Calibration checkpoint/archive mismatch")
    return d,audit

def run_critic_phase(root,seed):
    _require_seed(seed);root=Path(root);protocol_sha=freeze_protocol(root);d=root/"critic"/str(seed)
    if (d/"complete.json").exists():return _critic_receipt(root,seed,protocol_sha)[1]
    d.mkdir(parents=True,exist_ok=True);seed_everything(seed)
    agent,init=initialize("lower",seed);actor=actor_hash(agent.policy)
    archive=d/"trajectories.pt"
    if archive.exists():
        payload=torch.load(archive,map_location="cpu",weights_only=False)
        if payload["protocol_sha"]!=protocol_sha or payload["actor_sha"]!=actor or payload["seed"]!=seed:
            raise ValueError("Critic trajectory archive mismatch")
    else:
        training=_training(root);validation=_validation_local()
        payload=dict(seed=seed,protocol_sha=protocol_sha,actor_sha=actor,
                     train=collect_critic_trajectories(agent,training,seed),
                     validation=collect_critic_trajectories(agent,validation,seed+900000))
        atomic_save(payload,archive)
    if len(payload["train"])!=360 or not payload["validation"]:
        raise ValueError("Incomplete Critic trajectories")
    audit=pretrain_critic(agent,payload["train"],payload["validation"],checkpoint_dir=d,
                          protocol_sha=protocol_sha,actor_sha_value=actor,trajectory_sha=sha256(archive))
    audit.update(seed=seed,protocol_sha=protocol_sha,initialization=init,
                 train_trajectories=len(payload["train"]),validation_trajectories=len(payload["validation"]),
                 best_sha=sha256(d/"critic_best.pt"))
    write(d/"complete.json",audit);return audit

def run_lower_phase(root,seed):
    _require_seed(seed);root=Path(root);protocol_sha=freeze_protocol(root)
    d,audit=_critic_receipt(root,seed,protocol_sha)
    return train_lower_f8(seed,_training(root),output_dir=root/"lower"/str(seed),
                          validation_fn=_lower_validator(),calibration_path=d/"critic_best.pt",
                          calibration_receipt=audit,protocol_sha=protocol_sha)

def selected_lower(root,seed,protocol_sha):
    d=Path(root)/"lower"/str(seed)
    audit=_receipt(d/"complete.json",protocol_sha,seed=seed,learning_rate=.0002)
    if audit["actual_physical"]<18000 or len(audit["coverage"])!=180 or sha256(d/"best.pt")!=audit["best_sha"]:
        raise ValueError("Lower selection incomplete")
    model=load_agent(d/"best.pt","lower")
    model.policy.requires_grad_(False);model.policy.eval()
    model.policy_old.requires_grad_(False);model.policy_old.eval()
    return model,audit["best_sha"]

def _expert_receipt(root,seed,protocol_sha,lower_sha):
    d=Path(root)/"experts"/str(seed)
    manifest=_receipt(d/"expert_manifest.json",protocol_sha,seed=seed,lower_sha=lower_sha,trajectories=240)
    if sha256(d/"expert.json.gz")!=manifest["archive_sha"] or sha256(d/"expert_rows.json")!=manifest["rows_sha"]:
        raise ValueError("Frozen expert archive changed")
    rows=json.loads((d/"expert_rows.json").read_text(encoding="utf8"))
    if expert_digest(rows)!=manifest["expert_rows_digest"] or len(rows)!=manifest["unique_decisions"] or manifest["effective_decisions"]<=364:
        raise ValueError("Expert state inventory incomplete")
    return rows,manifest

def run_expert_phase(root,seed):
    _require_seed(seed);root=Path(root);protocol_sha=freeze_protocol(root)
    lower,lower_sha=selected_lower(root,seed,protocol_sha)
    d=root/"experts"/str(seed)
    if (d/"expert_manifest.json").exists():return _expert_receipt(root,seed,protocol_sha,lower_sha)[1]
    d.mkdir(parents=True,exist_ok=True)
    trajectories,rows,manifest=generate_real_experts(_parent_bank("train"),lower,lower_sha,seed)
    temp=d/"expert.json.gz.part"
    with gzip.open(temp,"wt",encoding="utf8") as stream:
        json.dump(trajectories,stream,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    temp.replace(d/"expert.json.gz")
    write(d/"expert_rows.json",rows)
    manifest.update(seed=seed,protocol_sha=protocol_sha,lower_sha=lower_sha,
                    archive_sha=sha256(d/"expert.json.gz"),rows_sha=sha256(d/"expert_rows.json"))
    write(d/"expert_manifest.json",manifest);return manifest

def run_upper_bc_phase(root,seed):
    _require_seed(seed);root=Path(root);protocol_sha=freeze_protocol(root)
    lower,lower_sha=selected_lower(root,seed,protocol_sha)
    rows,manifest=_expert_receipt(root,seed,protocol_sha,lower_sha)
    return pretrain_upper_f8(seed,_parent_bank("train"),lower,lower_sha,output_dir=root/"upper"/str(seed)/"bc",
                            validation_fn=_upper_validator(),examples=rows,expert_sha=manifest["rows_sha"],
                            protocol_sha=protocol_sha)

def run_upper_rl_phase(root,seed):
    _require_seed(seed);root=Path(root);protocol_sha=freeze_protocol(root)
    lower,lower_sha=selected_lower(root,seed,protocol_sha)
    d=root/"upper"/str(seed)/"bc"
    audit=_receipt(d/"pretrain_complete.json",protocol_sha,seed=seed,epochs=10,lower_sha=lower_sha)
    _,manifest=_expert_receipt(root,seed,protocol_sha,lower_sha)
    if audit["expert_sha"]!=manifest["rows_sha"]:raise ValueError("BC expert source changed")
    return train_upper_f8(seed,_parent_bank("train"),lower,lower_sha,output_dir=root/"upper"/str(seed)/"rl",
                          validation_fn=_upper_validator(),bc_path=d/"pretrain_best.pt",
                          bc_receipt=audit,protocol_sha=protocol_sha)

def selected_system(root,seed,protocol_sha):
    lower,lower_sha=selected_lower(root,seed,protocol_sha)
    d=Path(root)/"upper"/str(seed)/"rl"
    audit=_receipt(d/"complete.json",protocol_sha,seed=seed,episodes=600,lower_sha=lower_sha)
    bc=Path(root)/'upper'/str(seed)/'bc'
    bc_audit=_receipt(bc/'pretrain_complete.json',protocol_sha,seed=seed,epochs=10,lower_sha=lower_sha)
    if sha256(bc/'pretrain_best.pt')!=bc_audit['best_sha'] or audit['bc_sha']!=bc_audit['best_sha']:
        raise ValueError('Upper BC selection changed')
    if len(audit["coverage"])!=60 or set(audit["coverage"].values())!={10} or sha256(d/"rl_best.pt")!=audit["best_sha"]:
        raise ValueError("Upper selection incomplete")
    return lower,load_agent(d/"rl_best.pt","upper"),lower_sha,audit["best_sha"]
