import random
import json
from collections import Counter
import pytest
from evaluation.h3_rp1 import choose_factory,freeze,ROOT,dataset

def test_bottleneck_mixture_and_uniform_control():
    rng=random.Random(8); finish={'F1':10,'F2':5,'F3':10}
    counts=Counter(choose_factory(finish,rng)[0] for _ in range(10000))
    assert .57<(counts['F1']+counts['F3'])/10000<.63
    assert abs(counts['F1']-counts['F3'])<300
    rng=random.Random(8); uniform=Counter(choose_factory(finish,rng,None)[0] for _ in range(10000))
    assert all(.30<v/10000<.37 for v in uniform.values())

def test_all_tied_and_single_factory_sampling():
    rng=random.Random(4); samples=Counter(choose_factory({'A':4,'B':4},rng)[0] for _ in range(1000))
    assert all(400<n<600 for n in samples.values())
    assert choose_factory({'A':1},rng)==('A',['A'])
    with pytest.raises(ValueError): choose_factory({},rng)

def test_new_split_freezing_and_history_isolation():
    p=freeze(); assert len(p['splits']['train'])==7 and len(p['splits']['validation'])==6 and len(p['splits']['test'])==4
    all_names=sum(p['splits'].values(),[]); assert len(set(all_names))==len(all_names)
    digests=[dataset(n).digest for n in all_names]; assert len(set(digests))==len(digests)
    before=(ROOT/'protocol.json').read_bytes(); freeze(); assert before==(ROOT/'protocol.json').read_bytes()

def test_real_smoke_frozen_hash_and_update():
    for name in ['A','B']:
        audit=json.loads((ROOT/'smoke_7'/name/'audit.json').read_text())
        assert audit['frozen_before']==audit['frozen_after'] and audit['parameter_delta']>0
        assert audit['counts']['event_envs']>0 and audit['counts']['event_steps']>0

def test_actual_sample_is_classified_from_complete_factory_schedule():
    import gzip
    with gzip.open(ROOT/'smoke_7/B/episodes.jsonl.gz','rt') as stream:
        for line in stream:
            r=json.loads(line)['record']; full=r['full_before']
            assert r['global_Cmax']==full['Cmax']==max(r['factory_Cmax'].values())
            assert set(r['bottlenecks'])=={f for f,c in r['factory_Cmax'].items() if c==full['Cmax']}
            assert r['chosen_bottleneck']==(r['chosen_factory'] in r['bottlenecks'])
            assert r['local']['complete'] and r['local']['valid']

def test_smoke_never_uses_new_or_historical_tests():
    summary=json.loads((ROOT/'smoke_7/summary.json').read_text())
    assert all(set(scores)=={'train','validation'} for scores in summary['arms'].values())
