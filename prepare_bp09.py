"""Validate and reuse completed records under the user's BP01--BP09 protocol."""
from pathlib import Path
import sys, json, gzip, copy
BASE = Path(__file__).resolve().parent
ROOT = BASE / 'Chapter_four_scheduler'
sys.path.insert(0, str(ROOT))
from case_benchmark.protocol import prepare, read, write, digest, run_key, sha
from case_benchmark.runner import checked_record, load_record, check
from case_benchmark.runtime import bootstrap

def main():
    old = ROOT / 'reports/P4_C04_FLEXHRCA_NINE_V2_BP01_BP10'
    new = ROOT / 'reports/P4_C04_FLEXHRCA_NINE_V3_BP01_BP09'
    previous = read(old / 'protocol.json')
    report = prepare(case_ids=[f'BP{i:02d}' for i in range(1, 10)])
    assert report['ready'] and report['expected_records'] == 135
    identity = report['identity']
    for key in ('version','configuration_sha256','source_commit','models','dependencies','python','q_runtime_capacity','methods','interface_sources'):
        assert identity[key] == previous[key], key
    assert identity['cases'] == previous['cases'][:9]
    write(new / 'protocol.json', identity, immutable=True)
    write(new / 'preparation.json', report)
    bootstrap()
    reused = []
    for job in identity['jobs']:
        source = old / 'cases' / (run_key(job) + '.json.gz')
        if not source.exists():
            continue
        original_sha = sha(source)
        original = checked_record(load_record(source), job, previous, check)
        record = copy.deepcopy(original)
        record['protocol_sha256'] = digest(identity)
        record['reuse_provenance_bp09'] = dict(source=str(source), source_sha256=original_sha, source_protocol_sha256=digest(previous), reason='User restricted cases to BP01--BP09; all computation settings unchanged')
        checked_record(record, job, identity, check)
        target = new / 'cases' / (run_key(job) + '.json.gz')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert load_record(target) == record
        else:
            with target.open('xb') as stream:
                with gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as compressed:
                    compressed.write(json.dumps(record, ensure_ascii=False, allow_nan=False).encode('utf-8'))
        assert sha(source) == original_sha and record['result'] == original['result']
        reused.append(dict(job=job, source_sha256=original_sha, target_sha256=sha(target)))
    write(new / f'reuse_receipt_{len(reused):03d}.json', dict(records=len(reused), files=reused, protocol_sha256=digest(identity)), immutable=True)
    print(json.dumps(dict(ready=True, expected_records=135, reused=len(reused), protocol_sha256=digest(identity))))

if __name__ == '__main__':
    main()
