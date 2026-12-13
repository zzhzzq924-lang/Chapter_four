"""Only parameter planning plus three small real scheduling fixtures."""
from collections import Counter
from dataclasses import replace
import json
import pytest

from formal_benchmark import f8_rp3_data as rp3
from formal_benchmark import f8_data as old
from model import save_instance


@pytest.fixture(scope="module")
def plan():
    return rp3.make_plan()


def test_exact_nine_cells_and_station_quota(plan):
    assert rp3.validate_plan(plan)
    assert Counter(r["stations"] for r in plan) == {1:45, 2:108, 3:27}
    assert Counter((r["stations"],r["band"]) for r in plan) == {
        (1,"1-2"):18, (1,"3-4"):27, (2,"1-2"):18,
        (2,"3-4"):63, (2,"5-6"):27, (3,"3-4"):18, (3,"5-6"):9}


def test_balanced_independent_core_factors(plan):
    c = rp3.coverage(plan)
    assert len(c["pairs"]) == 36
    for name in ("topology__qualification", "topology__conflict", "qualification__conflict"):
        assert not c["pairs"][name]["missing"]
    assert set(Counter(r["topology"] for r in plan).values()) == {60}
    for name in ("qualification", "conflict"):
        assert set(Counter(r[name] for r in plan).values()) == {45}
    for s in (1,2,3):
        for topo in ("chain", "fork_join", "random"):
            assert any(r["stations"]==s and r["topology"]==topo for r in plan)
    # Qualification/conflict cannot be recovered from topology or order alone.
    for orders in range(1,7):
        rows = [r for r in plan if r["orders"]==orders]
        assert len({r["qualification"] for r in rows}) > 1
        assert len({r["conflict"] for r in rows}) > 1


def test_release_strata_are_not_order_parity(plan):
    assert sum(r["asynchronous"] for r in plan) >= 90
    for s, n in {(r["stations"],r["orders"]) for r in plan if r["orders"]>1}:
        assert {r["asynchronous"] for r in plan if (r["stations"],r["orders"])==(s,n)} == {False,True}
    assert not any(r["asynchronous"] for r in plan if r["orders"]==1)


def test_resources_independent_marginals(plan):
    for s in (1,2,3):
        for name in ("workers", "robots"):
            c=Counter(r[name] for r in plan if r["stations"]==s)
            assert set(c)==set(range(1,s+2))
            assert max(c.values())-min(c.values()) <= 1
    assert any(r["workers"] != r["robots"] for r in plan)


def test_parameter_plan_reproducible_and_seed_sensitive(plan):
    assert plan == rp3.make_plan()
    assert plan != rp3.make_plan(1234)


@pytest.fixture(scope="module")
def real_samples():
    # Explicit small fixture parameters, not an invocation of the 180-row bank.
    result=[]
    for s, topo, asynchronous in ((1,"chain",False),(2,"fork_join",True),(3,"random",True)):
        row=dict(stations=s,orders=2,stages=4,topology=topo,asynchronous=asynchronous,
                 qualification=.80,conflict=.22,workers=1,robots=1,
                 id=f"rp3_fixture_{s}",seed=99100+s)
        instance,record=rp3.generate_slot(row,old.IsolationLedger(),attempt_limit=40)
        result.append((instance,record))
    return result


def test_real_event_feasibility_release_and_hr_competition(real_samples):
    for inst,record in real_samples:
        assert record["competition"]["feasible_replay"]
        assert record["competition"]["valid"]
        assert (len({o.release_time for o in inst.orders})>1)==record["factors"]["asynchronous"]
        if len(inst.stations)>1:
            assert old.resource_competition(inst)["has_competition"]
            assert old.hr_cross_station_competition(inst)
        assert record["config"]["qualification_probability"]==.80
        assert record["config"]["conflict_probability"]==.22


def test_generated_fixture_reproducible(real_samples):
    first,record=real_samples[1]
    second,other=rp3.generate_slot(record["factors"],old.IsolationLedger(),attempt_limit=40)
    assert first.to_dict()==second.to_dict()
    assert record==other


def test_historical_subset_and_renamed_duplicates_rejected(real_samples):
    inst,_=real_samples[1]
    ledger,audit=old.build_isolation_ledger([inst])
    assert len(audit["records"])==3  # every nonempty subset of two orders
    with pytest.raises(ValueError,match="Forbidden historical"):
        ledger.admit(replace(inst,id="renamed"))
    ledger=old.IsolationLedger()
    ledger.admit(inst)
    with pytest.raises(ValueError,match="Duplicate semantic"):
        ledger.admit(replace(inst,id="another_name"))


def test_serialization_sha_and_semantic_fail_closed(tmp_path,real_samples):
    inst,record=real_samples[0]
    path=tmp_path/'fixture.json'
    save_instance(inst,path)
    record=dict(record,sha256=rp3.sha256(path))
    assert rp3.verify_record(path,record,old.IsolationLedger()).id==inst.id
    with pytest.raises(ValueError,match="semantic mismatch"):
        rp3.verify_record(path,dict(record,semantic='wrong'),old.IsolationLedger())
    path.write_text(path.read_text(encoding='utf8')+'\n',encoding='utf8')
    with pytest.raises(ValueError,match="SHA mismatch"):
        rp3.verify_record(path,record,old.IsolationLedger())


def test_formal_generation_gate_before_historical_reads(tmp_path,monkeypatch):
    def forbidden():
        raise AssertionError("Historical bank must not be read")
    monkeypatch.setattr(old,'frozen_f7_manifest',forbidden)
    with pytest.raises(PermissionError,match="not authorized"):
        rp3.prepare_data(tmp_path/'P4_C04_F8_RP3_FACTORIAL_DATA')
    assert not (tmp_path/'P4_C04_F8_RP3_FACTORIAL_DATA').exists()


def test_rejection_does_not_change_slot_factors(real_samples):
    _,record=real_samples[1]
    with pytest.raises(RuntimeError,match="exhausted 0 attempts"):
        rp3.generate_slot(record['factors'],old.IsolationLedger(),attempt_limit=0)


def test_invalid_plan_fails_quota_and_release_checks(plan):
    broken=[dict(r) for r in plan]
    broken[0]['stations']=3
    with pytest.raises(ValueError,match="quota mismatch"):
        rp3.validate_plan(broken)
    broken=[dict(r,asynchronous=False) for r in plan]
    with pytest.raises(ValueError,match="Asynchronous quota"):
        rp3.validate_plan(broken)


def test_planning_preserves_global_rng(plan):
    import random
    before=random.getstate()
    rp3.make_plan()
    assert random.getstate()==before


def test_record_factor_and_seed_tampering_rejected(tmp_path,real_samples):
    inst,record=real_samples[0]
    path=tmp_path/'instance.json'
    save_instance(inst,path)
    record=dict(record,sha256=rp3.sha256(path))
    with pytest.raises(ValueError,match="planned factors mismatch"):
        rp3.verify_record(path,dict(record,factors=dict(record['factors'],qualification=.72)),old.IsolationLedger())
    with pytest.raises(ValueError,match="seed/release mismatch"):
        rp3.verify_record(path,dict(record,seed=record['seed']+1),old.IsolationLedger())
