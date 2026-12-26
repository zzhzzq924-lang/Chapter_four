"""Verify and restore this archive to an independent directory; no experiment runs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / 'archive_manifest.json').read_text(encoding='utf-8'))
    data = bytearray()
    for part in manifest['parts']:
        block = (here / part['path']).read_bytes()
        assert len(block) == part['bytes'] and hashlib.sha256(block).hexdigest() == part['sha256'], part['path']
        data.extend(block)
    assert hashlib.sha256(data).hexdigest() == manifest['archive_sha256']
    destination = args.destination.resolve()
    import io
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as archive:
        members = archive.getmembers()
        assert len(members) == manifest['contained_files']
        for member in members:
            assert member.isfile(), member.name
            target = (destination / member.name).resolve()
            assert target.is_relative_to(destination), member.name
            raw = archive.extractfile(member).read()
            if target.exists():
                assert target.read_bytes() == raw, 'Refusing to overwrite differing file: ' + str(target)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(raw)
    report = destination / 'Chapter_four_scheduler/reports/P4_C04_FLEXHRCA_NINE_V3_BP01_BP09'
    completed = json.loads((report / 'COMPLETED.json').read_text(encoding='utf-8'))
    for record in completed['files']:
        assert hashlib.sha256((report / record['path']).read_bytes()).hexdigest() == record['sha256']
    print('PASS: archive restored; 135 schedules and 3 summaries match completion hashes')


if __name__ == '__main__':
    main()
