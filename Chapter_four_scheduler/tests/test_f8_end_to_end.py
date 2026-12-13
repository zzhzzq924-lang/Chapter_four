"""Small real-environment tests only; never import or run a formal data bank."""
import json
import pytest
import torch
from model import generate_instance,load_instance,FactoryAssignment
from allocation.coordinator import project_factory
from formal_benchmark.f7_runtime import make_agent,load_agent,local_rollout,upper_rollout,tensor_hash
from formal_benchmark.f7_data import write
from formal_benchmark.unified import sha256,check_result
from formal_benchmark.f8_data import (_build_bank_records,IsolationLedger,enumerate_forbidden_projections,
    semantic,generate_training_fixture,satisfies_multi_station_requirements)
from formal_benchmark.f8_critic_pretrain import collect_critic_trajectories,pretrain_critic,actor_hash
from formal_benchmark.f8_experts import generate_real_experts
from formal_benchmark.f8_train import train_lower_f8,pretrain_upper_f8,train_upper_f8
from formal_benchmark.run_f8_training_refinement import main

def small_parent(seed):
    return generate_instance(dict(orders=3,stages_per_order=4,topology="fork_join",release_time=0,
        qualification_probability=1.,conflict_probability=.5,
        mode_weights={"H":1,"R":1,"H/R":1,"H&R":1},
        factories=[dict(workers=2,robots=2,stations=1,duration_multiplier=1),
                   dict(workers=2,robots=2,stations=2,duration_multiplier=1)]),seed)

def test_real_small_quota_and_forbidden_subsets(tmp_path):
    forbidden=small_parent(99101)
    audit=enumerate_forbidden_projections([forbidden])
    factory=forbidden.factories[0].id
    assignment=FactoryAssignment(((forbidden.orders[-1].id,factory),))
    sub=project_factory(forbidden,assignment,factory)
    assert semantic(sub) in audit["semantics"]
    ledger=IsolationLedger(audit["semantics"])
    with pytest.raises(ValueError,match="Forbidden"):
        ledger.admit(sub)
    cells={(1,"1-2"):2,(1,"3-4"):0,(2,"1-2"):1,(3,"5-6"):0}
    records,counts,_,hr=_build_bank_records(tmp_path,[],ledger,cells,99110,min_async=2,min_hr=1)
    assert counts==cells and len(records)==3 and hr>=1
    assert sum(r["asynchronous"] for r in records)>=2
    assert {r["stations"] for r in records}=={1,2}
    for row in records:
        instance=load_instance(tmp_path/"local_train"/row["path"])
        assert sha256(tmp_path/"local_train"/row["path"])==row["sha256"]
        assert row["competition"]["feasible_replay"]
        assert satisfies_multi_station_requirements(instance,require_hr_cross=False)["valid"]

def test_real_calibration_lower_experts_bc_rl_and_resume(tmp_path,monkeypatch):
    torch.manual_seed(92)
    training=[generate_training_fixture(99121,orders=2,stations=1),
              generate_training_fixture(99122,orders=3,stations=2)]
    # The generator uses a generic ID; make independent training IDs explicit.
    from dataclasses import replace
    training=[replace(p,id=f"fixture_{i}") for i,p in enumerate(training)]
    val=generate_training_fixture(99123,orders=2,stations=2)
    agent=make_agent("lower");before=actor_hash(agent.policy)
    traj=collect_critic_trajectories(agent,training,92)
    vt=collect_critic_trajectories(agent,[val],93)
    cal_dir=tmp_path/"critic";protocol="fixture-not-formal"
    cal=pretrain_critic(agent,traj,vt,epochs=2,batch_size=16,fixture=True,
        checkpoint_dir=cal_dir,protocol_sha=protocol,trajectory_sha="fixture-data")
    cal["best_sha"]=sha256(cal_dir/"critic_best.pt")
    assert actor_hash(agent.policy)==before and cal["selected_best_loaded"]
    best_before=cal["best_sha"]
    cal_again=pretrain_critic(agent,traj,vt,epochs=2,batch_size=16,fixture=True,
        checkpoint_dir=cal_dir,protocol_sha=protocol,trajectory_sha="fixture-data")
    assert cal_again["best_epoch"]==cal["best_epoch"]
    assert sha256(cal_dir/'critic_best.pt')==best_before
    # Check tensor identity as well as file identity.
    raw=torch.load(cal_dir/"critic_best.pt",weights_only=True)
    assert all(torch.equal(v,agent.policy.state_dict()[k]) for k,v in raw["weights"].items())
    cal["best_sha"]=sha256(cal_dir/"critic_best.pt")
    lower_dir=tmp_path/"lower"
    def lower_val(a):return local_rollout(a,val)["_env"].now
    state=train_lower_f8(20268411,training,output_dir=lower_dir,validation_fn=lower_val,
        calibration_path=cal_dir/"critic_best.pt",calibration_receipt=cal,protocol_sha=protocol,
        budget=30,update_interval=10,validation_interval=15,fixture=True,agent=agent)
    assert state["actual_physical"]>=30 and state["learning_rate"]==.0002
    assert state["validation"][0]["point"]==0 and len(state["updates"])>=1
    assert state["best_score"]==min(x["mean"] for x in state["validation"])
    same=train_lower_f8(20268411,training,output_dir=lower_dir,validation_fn=lower_val,
        calibration_path=cal_dir/"critic_best.pt",calibration_receipt=cal,protocol_sha=protocol,
        budget=30,update_interval=10,validation_interval=15,fixture=True,agent=agent)
    assert same["best_sha"]==state["best_sha"]
    lower=load_agent(lower_dir/"best.pt","lower");lower_sha=sha256(lower_dir/"best.pt")
    parent=replace(small_parent(99124),id="fixture_parent")
    vparent=replace(small_parent(99125),id="fixture_validation_parent")
    trajectories,examples,manifest=generate_real_experts([parent],lower,lower_sha,92,fixture=True)
    assert len(trajectories)==4
    assert examples and all(x["action"]==x["teacher_action"] and not x["random_prefix"] for x in examples)
    assert all("teacher_action" not in x for t in trajectories for x in t["steps"] if x["random_prefix"])
    assert any(x["random_prefix"] for t in trajectories for x in t["steps"])
    before=tensor_hash(lower.policy)
    def upper_val(a,lo,sha):return upper_rollout(a,lo,vparent,sha)["Cmax"]
    bc_dir=tmp_path/"upper"/"bc"
    from formal_benchmark import f8_train
    original_save=f8_train._save_resume
    def interrupt_after_one(a,path,state,protocol_sha,stage):
        original_save(a,path,state,protocol_sha,stage)
        if stage=='bc' and state['epoch']==1:raise RuntimeError('fixture interruption')
    monkeypatch.setattr(f8_train,'_save_resume',interrupt_after_one)
    upper_fixture=make_agent('upper')
    kwargs=dict(output_dir=bc_dir,validation_fn=upper_val,examples=examples,
                expert_sha=manifest['expert_rows_digest'],protocol_sha=protocol,epochs=2,
                fixture=True,agent=upper_fixture)
    with pytest.raises(RuntimeError,match='fixture interruption'):
        pretrain_upper_f8(20268411,[parent],lower,lower_sha,**kwargs)
    initial_sha=sha256(bc_dir/'initial.pt');selected0=sha256(bc_dir/'selected_000000.pt')
    monkeypatch.setattr(f8_train,'_save_resume',original_save)
    bc=pretrain_upper_f8(20268411,[parent],lower,lower_sha,**kwargs)
    assert sha256(bc_dir/'initial.pt')==initial_sha and sha256(bc_dir/'selected_000000.pt')==selected0
    assert [r['epoch'] for r in bc['logs']]==[1,2]
    assert bc["best_score"]==min(x["mean"] for x in bc["validation"])
    rl_dir=tmp_path/"upper"/"rl"
    rl=train_upper_f8(20268411,[parent],lower,lower_sha,output_dir=rl_dir,
        validation_fn=upper_val,bc_path=bc_dir/"pretrain_best.pt",bc_receipt=bc,
        protocol_sha=protocol,episodes=2,update_interval=1,validation_interval=1,fixture=True)
    assert rl["episodes"]==2 and len(rl["updates"])==2
    assert rl["best_score"]==min(x["mean"] for x in rl["validation"])
    assert tensor_hash(lower.policy)==before
    selected=load_agent(rl_dir/"rl_best.pt","upper")
    result=upper_rollout(selected,lower,parent,lower_sha)
    check_result(parent,result)

def test_authorized_dispatch_uses_both_seeds_and_keeps_gate(tmp_path,monkeypatch):
    from formal_benchmark import f8_pipeline
    calls=[]
    def fake(root,seed):
        calls.append((root,seed));return {"ok":True}
    monkeypatch.setattr(f8_pipeline,"run_lower_phase",fake)
    root=tmp_path/"P4_C04_F8_FIXTURE"
    with pytest.raises(SystemExit):
        main(["--train-lower","--output-dir",str(root)])
    assert not calls and not root.exists()
    assert main(["--train-lower","--authorize-formal-run","--output-dir",str(root)])==0
    assert calls==[(root.resolve(),20268411),(root.resolve(),20268413)]
    assert not root.exists()
